# Mooncake TCP verification for vLLM-Omni #10024

This probe uses two Linux processes, a native Mooncake Transfer Engine on each process, ZeroMQ for control traffic, and registered CPU memory for data. It publishes all seven payloads before the receiver pulls any of them, so a later serialization cannot silently overwrite an earlier publication. It checks returned types and values, hashes the in-flight wire payloads, and checks that both memory pools return to full capacity.

Run on Ubuntu 24.04 x86-64 with Python 3.12 and the non-CUDA Mooncake wheel. The harness substitutes pageable DRAM for the CUDA-pinned host allocation so PyTorch's CPU build can run it. The Mooncake memory registration, transfer, connector put/get, and buffer release are exercised directly. The harness isolates the connector from the full vLLM runtime and tests no model, GPU, or RDMA path.

```bash
sudo apt-get update
sudo apt-get install -y libcurl4t64 libibverbs1 ibverbs-providers librdmacm1 libnuma1 liburing2 python3-venv git
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install 'mooncake-transfer-engine-non-cuda==0.3.14' 'msgspec==0.19.0' 'numpy==2.2.6' 'Pillow==11.3.0' 'pyzmq==26.4.0'

git init --bare sources.git
base=03720b2dfc3af0b5f3f1dc4402a1dc3b9d9e7ec5
candidate=572cf1095fe2aa7b16d032c393da73e2617f7e41
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$base"
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$candidate"
mkdir base candidate
git --git-dir=sources.git archive "$base" vllm_omni/distributed/omni_connectors | tar -x -C base
git --git-dir=sources.git archive "$candidate" vllm_omni/distributed/omni_connectors | tar -x -C candidate

export MC_FORCE_TCP=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python tools/validation/mooncake_native_tcp.py base base.json
.venv/bin/python tools/validation/mooncake_native_tcp.py candidate candidate.json
diff -u base.json candidate.json
```

## Rolling upgrade across Mooncake connector revisions

Use the same native TCP environment to replay both directions between
unmodified upstream and the exact #10024 head. Each arm sends seven
payloads using the production connector, with alternating explicit metadata
and key lookup. It verifies exact decoded values, the fast-path flag, and
sender and receiver pool reclamation.

```bash
upstream=80a7d9286cf34b0973fe1fd525a0d1c0c63db23b
pr=0289a2097edb03a6ec54f73d9dff129d57265d80
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$upstream"
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$pr"
paths=(vllm_omni/distributed/omni_connectors vllm_omni/data_entry_keys.py)
mkdir -p rollout-main rollout-pr
git --git-dir=sources.git archive "$upstream" "${paths[@]}" | tar -x -C rollout-main
git --git-dir=sources.git archive "$pr" "${paths[@]}" | tar -x -C rollout-pr
runner=tools/validation/mooncake_native_tcp.py
.venv/bin/python "$runner" rollout-main main-pr.json --receiver-source rollout-pr
.venv/bin/python "$runner" rollout-pr pr-main.json --receiver-source rollout-main
diff -u main-pr.json pr-main.json
```

Both directions passed all seven transfers on Ubuntu 24.04 with Mooncake
non-CUDA 0.3.14. The two wire manifests were byte-identical with SHA-256
`7e54b917e928b4143e183d18dd5f6fc847a6fc98db12d7c441040c508aeb932f`.
Both 8 MiB pools were reclaimed. This replay uses registered CPU pages
over native TCP.

## Qwen2.5-Omni Thinker-to-Talker payload replay

Use the `rollout-main` and `rollout-pr` checkouts from the rolling-upgrade replay above.
The first argument supplies the shared upstream payload builder and send method.

```bash
git --git-dir=sources.git archive "$upstream" \
  vllm_omni/model_executor/stage_input_processors/qwen2_5_omni.py \
  vllm_omni/model_executor/stage_input_processors/tts_utils.py \
  vllm_omni/distributed/omni_connectors/model_runner/omni_connector_payload_transport.py \
  | tar -x -C rollout-main
probe=tools/validation/mooncake_native_qwen25.py
.venv/bin/python "$probe" rollout-main rollout-main qwen-main-pr.json --receiver-source rollout-pr
.venv/bin/python "$probe" rollout-main rollout-pr qwen-pr-main.json --receiver-source rollout-main
diff -u qwen-main-pr.json qwen-pr-main.json
```

The probe calls upstream `thinker2talker_full_payload` with synthetic hidden
states and token IDs, then loads upstream `_send_single_request` to call the
connector. Each sender publishes the 384+96-row payload and then the 32+16-row
payload before either receive starts. The receiver compares all tensor and
metadata values and the runner checks full reclamation of both 8 MiB native
TCP pools. The two directions compare the serialized sizes and SHA-256
digests. This is a CPU replay of the non-raw connector path with model
payload builders, with scheduling and model execution outside the harness.

Both directions passed on Ubuntu 24.04 with PyTorch 2.6.0+cpu and native
Mooncake non-CUDA 0.3.14. The two payloads were 6,882,536 and 688,404 bytes.
The bidirectional wire manifests matched exactly with SHA-256
`b78d6c6e203c3244e8be52f0c02655e5f311c5d98b8e0af278132eba14ada57f`,
and all registered pool space was reclaimed on both sides.

## Three-process Mooncake middle stage for #9479

Use the same native TCP environment and `rollout-main` from the rolling-upgrade
replay. Prepare the exact [#9479 head](https://github.com/vllm-project/vllm-omni/pull/9479)
and run the baseline and candidate with ports 26500 and 26601 available.

```bash
reviewed=a3dfbeda2c2dbbc6d8300022e745ccab6a50f8ad
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$reviewed"
mkdir -p middle-pr
git --git-dir=sources.git archive "$upstream" vllm_omni/engine/stage_init_utils.py | tar -x -C rollout-main
git --git-dir=sources.git archive "$reviewed" \
  vllm_omni/distributed/omni_connectors vllm_omni/engine/stage_init_utils.py vllm_omni/data_entry_keys.py \
  | tar -x -C middle-pr
probe=tools/validation/mooncake_native_middle.py
.venv/bin/python "$probe" rollout-main --baseline
.venv/bin/python "$probe" middle-pr
```

The replay resolves two TCP edges through each revision's
`get_stage_connector_spec` and `resolve_connector_spec`, then starts one native
engine per stage. The middle uses the same connector instance to receive,
transform, and publish each payload. Each edge exercises explicit transfer
metadata and configured endpoint lookup. The probe checks both resolved
endpoints, exact tensor contents at the middle and sink, and all three 8 MiB
pools. It exercises the connector path independently of scheduler and model
execution, using registered CPU memory.

On Ubuntu 24.04 with Mooncake non-CUDA 0.3.14, the middle stage on
`80a7d928` rejected its outgoing `put()`. On exact head `a3dfbeda`, the
source and middle input agreed on port 26500, and the middle output and
sink agreed on port 26601. Both keys passed on both edges, and all three
8 MiB pools were fully reclaimed.

### Legacy async-chunk scheduler adapter

Run the production `OmniChunkTransferAdapter` send and receive loops on the
integration commit. Keep the same native TCP environment and loopback ports.

```bash
integrated=f0e636201c150cd70ab929d180026b6f9278b275
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$integrated"
mkdir -p middle-integrated
git --git-dir=sources.git archive "$integrated" \
  vllm_omni/distributed/omni_connectors vllm_omni/engine/stage_init_utils.py \
  vllm_omni/data_entry_keys.py vllm_omni/core/sched/duplex_stage_work.py \
  | tar -x -C middle-integrated
.venv/bin/python tools/validation/mooncake_native_chunk_adapter.py middle-integrated
```

The harness supplies synthetic scheduler requests and codec tensors, then
calls the adapter's public `save_async` and `load_async` methods. Each receiving
stage checks the chunk order, tensor values, and request-terminal marker. The
first chunk uses the advertised sender endpoint and the second uses the
configured endpoint. The full scheduler and model workers are outside the
harness.

On Ubuntu 24.04 with native Mooncake non-CUDA 0.3.14, both chunks passed on
both edges. The middle and sink observed the terminal marker on the second
chunk, and all three 8 MiB pools were fully reclaimed. All adapter worker
threads exited after shutdown.

### Cancellation and recovery on the legacy adapter

Use the same environment and checkouts as above. Add the stage-core resource
release hook and adapter dependencies to the upstream checkout, and add the
stage-core hook to the integrated checkout:

```bash
git --git-dir=sources.git archive "$upstream" \
  vllm_omni/engine/stage_init_utils.py vllm_omni/engine/stage_engine_core_proc.py \
  vllm_omni/core/sched/duplex_stage_work.py | tar -x -C rollout-main
git --git-dir=sources.git archive "$integrated" vllm_omni/engine/stage_engine_core_proc.py \
  | tar -x -C middle-integrated
probe=tools/validation/mooncake_native_cancel.py
.venv/bin/python "$probe" rollout-main
.venv/bin/python "$probe" middle-integrated
```

Two native TCP peers run the legacy adapter with synthetic scheduler requests.
The sender queues one payload that the receiver leaves unconsumed. The probe
calls adapter cleanup and the stage-core release hook with that request ID,
then observes the listener's real TTL sweep. The sender uses a 2-second
test TTL and the connector's regular sweep cadence. After the original
allocation is reclaimed, a fresh terminal chunk must transfer exactly and
both 8 MiB pools must return to full capacity.

On Ubuntu 24.04 with Mooncake non-CUDA 0.3.14, both revisions retained the
unconsumed publication after request cleanup and the stage-core hook. The
listener reclaimed it about 9.7 seconds after publication on `80a7d928` and
10.0 seconds on `f0e63620`. Both follow-up terminal chunks arrived exactly,
and both pools were fully reclaimed in each run. The 2-second test TTL was
exercised with the normal 10-second sweep interval. The default TTL of 300
seconds was verified in the source.

## Receive pool exhaustion and retry

Run from the same directory and environment:

```bash
probe=tools/validation/mooncake_native_pool_pressure.py
.venv/bin/python "$probe" base base-receive-pressure.json --receive-pressure
.venv/bin/python "$probe" candidate candidate-receive-pressure.json --receive-pressure
diff -u base-receive-pressure.json candidate-receive-pressure.json
```

The receiver holds a 6 MiB raw `ManagedBuffer` in its 8 MiB pool while the
sender publishes a structured payload containing a 3 MiB tensor. The receive
attempt returns no result while the pool is exhausted, leaves the held buffer
intact, and leaves the original publication allocated on the sender. After the
caller releases the held buffer, the receiver looks up the same publication by
key and reads its exact contents. Both pools end with their full capacity.

## Concurrent publication

Run from the same directory and environment:

```bash
.venv/bin/python tools/validation/mooncake_native_threads.py base base-threads.json
.venv/bin/python tools/validation/mooncake_native_threads.py candidate candidate-threads.json
diff -u base-threads.json candidate-threads.json
sha256sum base-threads.json candidate-threads.json
```

In three waves, four sender threads publish four distinct tensor payloads each before a receiver begins pulling in reverse key order. Each revision transfers 48 payloads. All values, wire lengths, hashes, and fast-path flags match, and both 8 MiB pools are fully reclaimed after each wave. The JSON manifest SHA-256 is `a45c4a7556c002c58723746bcfc6d78c6bc66374b0fc07ae40da0044972642e3` on both revisions.

After those waves a separate receiver tests teardown after one successful transfer. On both revisions, the probe sees `close()` enter `Context.term()` and wait while a live idle worker still holds its cached REQ socket. Once the owning worker closes the socket, `close()` returns. This shutdown observation is independent of the concurrent publication result.

## Pool exhaustion and retry

Run with the same base and candidate source trees and environment:

```bash
.venv/bin/python tools/validation/mooncake_native_pool_pressure.py base base-pressure.json
.venv/bin/python tools/validation/mooncake_native_pool_pressure.py candidate candidate-pressure.json
diff -u base-pressure.json candidate-pressure.json
```

Two structured payloads with 3 MiB tensors fit in the sender's 8 MiB registered
pool. A third publication and an attempted replacement of a pending key both
return a failure while capacity is exhausted. The missing key remains
unavailable to the receiver, and the failed replacement leaves the original
publication intact. Receiving the first payload frees enough capacity to retry
the third. The probe verifies exact data for all three transfers, including the
original value of the pending key, and full reclamation of both pools.
Both revisions produced the same sizes and tensor hashes. The JSON manifest
SHA-256 was `bb871e444d509a53028c27ed898990451ec080d6be69c430ea0a58706ee645b5`.

## Producer-side put cost

Run on the same Linux host, with the base and candidate trees prepared above.
Use a CPU ID allowed by the host's affinity mask:

```bash
bench=tools/validation/mooncake_native_put_bench.py
cpu=0
taskset -c "$cpu" .venv/bin/python "$bench" base base-1-put.json
taskset -c "$cpu" .venv/bin/python "$bench" candidate candidate-1-put.json
taskset -c "$cpu" .venv/bin/python "$bench" candidate candidate-2-put.json
taskset -c "$cpu" .venv/bin/python "$bench" base base-2-put.json
```

Each process times only the public `put()` call. It publishes to a pool
registered with the native TCP engine and reclaims each publication with
`cleanup()` outside the measured interval. No receiver participates in this
benchmark. The input is a dict containing bytes or a BF16 tensor at 64 KiB and
1 MiB. Each of three rounds per process uses ten warmup puts and fifty samples
per input. The report contains the round medians in microseconds, hashes of
published wire bytes, and retained scratch capacity after a 4 MiB put, after a
small put, and after closing the connector.

On one Ubuntu 24.04 QEMU guest with CPU-only PyTorch 2.6.0 and native Mooncake
0.3.14, four processes ran in base, candidate, candidate, base order. Each
value below is the median of six round medians, followed by their range, in
microseconds. The base processes varied substantially. These measurements
describe the producer path in this VM.

| Payload inside dict | Base `03720b2d` | Candidate `572cf109` |
| --- | ---: | ---: |
| 64 KiB bytes | 438 [338–487] | 320 [295–358] |
| 64 KiB BF16 | 669 [543–914] | 592 [546–618] |
| 1 MiB bytes | 946 [790–1233] | 783 [748–936] |
| 1 MiB BF16 | 1272 [1034–1658] | 1004 [985–1141] |

All four wire lengths and hashes matched in every process. The candidate
retained 6,291,473 bytes of scratch capacity after the 4 MiB input and the small
input, and reported zero after close. The scratch capacity is separate from the
registered pool.

### Repetition on `0289a209`

Repeat the same base/head/head/base order with the `partial-fix` checkout
from [Oversized publication and scratch retention](#oversized-publication-and-scratch-retention)
as the candidate. These are the median and range of six round medians per
revision, in microseconds.

| Payload inside dict | Base `03720b2d` | Candidate `0289a209` |
| --- | ---: | ---: |
| 64 KiB bytes | 344.0 [322.5–400.0] | 294.4 [280.1–310.8] |
| 64 KiB BF16 | 582.9 [510.3–707.7] | 507.2 [491.2–516.9] |
| 1 MiB bytes | 760.9 [702.8–889.3] | 695.5 [684.2–717.5] |
| 1 MiB BF16 | 1016.3 [946.7–1083.7] | 889.1 [853.5–898.8] |

The 1 MiB BF16 median was 12.5% lower in this producer-only run. The
64 KiB BF16 and 1 MiB byte ranges overlap. All four wire sizes and SHA-256
digests matched, and the candidate reported zero scratch capacity after
close. [Per-run inputs and results](mooncake_put_0289a209.json)

The same candidate also passed all 48 publications in the concurrent replay.
Both pools were fully reclaimed after each wave. The wire manifest matched the
earlier base and candidate results, with SHA-256
`a45c4a7556c002c58723746bcfc6d78c6bc66374b0fc07ae40da0044972642e3`.

## Shutdown comparison for #9962

The same probe observed the wait on upstream main at `5dd51173`. At #9962 head `90d3adb1`, the connector finished closing before the idle worker was released. Both revisions first completed the successful transfer and reclaimed both pools.

```bash
main=5dd51173a66893a415bfe8c22c389967420f8fd8
review=90d3adb19b0371788f013115af16aa02234cab5b
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$main"
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$review"
mkdir main review
git --git-dir=sources.git archive "$main" vllm_omni/distributed/omni_connectors | tar -x -C main
git --git-dir=sources.git archive "$review" vllm_omni/distributed/omni_connectors | tar -x -C review

unset MC_TCP_PROTO OMNI_TEST_NATIVE_TCP_PROTO_VERSION
.venv/bin/python tools/validation/mooncake_native_threads.py main main-threads.json blocked
OMNI_TEST_NATIVE_TCP_PROTO_VERSION=2 .venv/bin/python tools/validation/mooncake_native_threads.py review review-threads.json returns
```

The comparison used Mooncake non-CUDA 0.3.14, whose [versioned SDK docs](https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/transfer-engine/index.md) describe the default acknowledged TCP transport. The #9962 run declares this capability on both endpoints. The shutdown check covers an idle cached socket after a completed transfer, with active transfers and RDMA outside its scope.

## Active source ownership and #9962 receive backpressure

Use the same native TCP environment, `rollout-main` from the rolling-upgrade
replay, and `review` from the #9962 shutdown comparison.

```bash
probe=tools/validation/mooncake_native_active_ownership.py
git --git-dir=sources.git archive "$review" vllm_omni/data_entry_keys.py | tar -x -C review
unset MC_TCP_PROTO OMNI_TEST_NATIVE_TCP_PROTO_VERSION
.venv/bin/python "$probe" rollout-main
OMNI_TEST_NATIVE_TCP_PROTO_VERSION=2 .venv/bin/python "$probe" review --deadline-aware
```

The probe pauses the sender's worker after the connector claims the source
publication and immediately before calling the native SDK. An observer waits
for the normal listener TTL sweep to finish with a 2-second test TTL. The
original holder, in-flight key, and occupied pool region must survive the
sweep. The probe then resumes the worker and verifies the real native TCP
transfer.

The #9962 arm sets `max_inflight_receives=1`. While the first receive owns the
slot, the second call must return `None`, increment
`receive_capacity_rejections` once, and leave the receiver pool unchanged.
Once the first transfer completes, the second publication must transfer
exactly. Both 8 MiB pools must end fully reclaimed.

On Ubuntu 24.04 with native Mooncake non-CUDA 0.3.14, both upstream `80a7d928`
and #9962 head `90d3adb1` preserved the source publication across an eligible
TTL sweep. Each revision completed two exact native TCP transfers and fully
reclaimed both pools. At `90d3adb1`, the extra receive returned `None` with
the sole slot occupied, incremented the rejection counter once, and left
the receiver pool unchanged before the successful retry.

## Mixed deployment with #10023

This replay puts #10024's production change on upstream `5dd51173` and
adds only #10023's two production files to the second peer. Both peers
publish and consume over native Mooncake TCP. The script checks a noncontiguous
tensor inside an `OmniPayloadStruct`, a NumPy array, a PIL image, and legacy
bytearray and memoryview inputs. Both default pipelines run without any custom
codec registrations. It compares wire lengths and digests, confirms that the
decoded values match, and checks registered pool reclamation on all connectors.

Run with the same Linux packages and environment as the first replay.

```bash
seed=5dd51173a66893a415bfe8c22c389967420f8fd8
buffer_base=03720b2dfc3af0b5f3f1dc4402a1dc3b9d9e7ec5
buffer_head=572cf1095fe2aa7b16d032c393da73e2617f7e41
codec_base=b6d3f8e72e51dd0fff0a8ef9f7cfb448b85ac6cc
codec_head=faaee98ae8c3afb891436c8ddf2bce1943df66fa
connector=vllm_omni/distributed/omni_connectors

git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$seed" "$buffer_base" "$codec_base"
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$buffer_head" "$codec_head"
scratch=$(mktemp -d)
mkdir buffer-overlay codec-overlay
(
    export GIT_INDEX_FILE="$scratch/index"
    git --git-dir=sources.git read-tree "$seed"
    git --git-dir=sources.git diff --binary "$buffer_base" "$buffer_head" -- \
        "$connector/connectors/mooncake_transfer_engine_connector.py" | git --git-dir=sources.git apply --cached --3way
    buffer=$(git --git-dir=sources.git write-tree)
    git --git-dir=sources.git diff --binary "$codec_base" "$codec_head" -- \
        "$connector/utils/codec_registry.py" "$connector/utils/serialization.py" | git --git-dir=sources.git apply --cached --3way
    both=$(git --git-dir=sources.git write-tree)
    git --git-dir=sources.git archive "$buffer" "$connector" vllm_omni/data_entry_keys.py | tar -x -C buffer-overlay
    git --git-dir=sources.git archive "$both" "$connector" vllm_omni/data_entry_keys.py | tar -x -C codec-overlay
)
.venv/bin/python tools/validation/mooncake_native_codec_mix.py buffer-overlay codec-overlay
```

The archived overlay trees are `bb471daab3c0cf3a832beaaa0a2d2f72702825d6`
and `6e4c78e5161f4a6399d4ae1c61e7b5d0ea832a07`.
On Ubuntu 24.04 with Mooncake non-CUDA 0.3.14, all eight transfers passed,
four in each direction. The structured payload was 448 bytes in both
directions. All payload wire digests matched and both sender and receiver
pools were reclaimed on each peer.

## Native Mooncake Store service

This smoke test starts the Mooncake wheel's `mooncake_master` and two independent
Store connector processes on loopback. It uses TCP with `P2PHANDSHAKE` and the
same Ubuntu, Python, and wheel versions as above.

```bash
main=5dd51173a66893a415bfe8c22c389967420f8fd8
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$main"
mkdir -p store-main
git --git-dir=sources.git archive "$main" vllm_omni/distributed/omni_connectors vllm_omni/data_entry_keys.py | tar -x -C store-main
.venv/bin/python tools/validation/mooncake_native_store_check.py store-main .venv/bin/mooncake_master
```

The native client reported the key absent before publication. Two calls to the
upstream connector's `get()` then returned identical 32,830-byte payloads and
exact tensor values. This run covers the pinned upstream main revision. The
cooperative deadline changes in #9616 remain outside this smoke test.

## Oversized publication and scratch retention

Run `mooncake_native_put_bench.py` with `--oversize` in the same native TCP
environment. For an 8 MiB registered pool, it publishes a structured value
containing 16 MiB of bytes, confirms the put is rejected with the pool fully
free, and verifies the next small publication. It records CPython bytearray
backing capacity immediately after rejection, after the next put, and after
close. The probe repeats the sequence with an unsupported field after the large
bytes field so that encoding fails after it has grown the scratch buffer.
These values measure the scratch buffer owned by the connector.

The previous PR head retained 25,165,841 bytes after rejection and after
the small put. The fixed revision reported 0 bytes after rejection and 20
bytes after the small put. Both revisions and the upstream baseline produced
the same 13-byte follow-up publication and SHA-256 digest.

For the partial encoding failure, `093d0f6c` retained 25,165,841 bytes
through the next successful put. On `0289a209` the corresponding values
were 0 bytes immediately after rejection and 20 bytes after the small put.
The follow-up publication again matched byte for byte. Both rejected inputs
left the registered pool fully available and created no pending publication.

```bash
fixed=093d0f6c7b79d2b798da0f4ea8b6149a2eebf94a
partial_fix=0289a2097edb03a6ec54f73d9dff129d57265d80
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$fixed" "$partial_fix"
mkdir -p fixed partial-fix
git --git-dir=sources.git archive "$fixed" vllm_omni/distributed/omni_connectors | tar -x -C fixed
git --git-dir=sources.git archive "$partial_fix" vllm_omni/distributed/omni_connectors | tar -x -C partial-fix
probe=tools/validation/mooncake_native_put_bench.py
.venv/bin/python "$probe" base base-oversize.json --oversize
.venv/bin/python "$probe" candidate candidate-oversize.json --oversize
.venv/bin/python "$probe" fixed fixed-oversize.json --oversize
.venv/bin/python "$probe" partial-fix partial-fix-oversize.json --oversize
```

## Shutdown while a put is encoding

This probe holds a successful `serialize_into` call after it fills the
connector's scratch buffer. It waits for `close()` to reach the put lock,
checks that the pool and scratch are still live, then releases the encoder.
The sender must reclaim its pending publication and scratch on close. A new
sender binds the same control port. A separate receiver checks that the old
key is absent, then verifies exact tensor values after the new sender reuses
the key and checks that both pools are fully reclaimed.

Use the native TCP environment and `partial-fix` source archive above.

```bash
.venv/bin/python tools/validation/mooncake_native_encode_close.py partial-fix
```

On `0289a209` with native Mooncake 0.3.14 over TCP, shutdown waited for
the encoder, released the scratch and all pending allocations, and rejected
a subsequent put on the closed connector. The replacement sender bound
the same control port. The receiver found no old publication, then received
the exact replacement tensor under the same key. Both pools were fully
reclaimed. The test exercised registered CPU pools in a Linux VM.

To replay the same case with upstream's newer serializer, apply the PR's
production connector diff to upstream `ec4b3cb5`. The resulting connector
blob is identical to `0289a209`. The serializer includes
[#10117](https://github.com/vllm-project/vllm-omni/pull/10117), which handles
a contiguous tensor whose size-one last axis has a non-unit stride.

```bash
shutdown_main=ec4b3cb5021a84a44b9f28757136262b78b43d4f
shutdown_base=03720b2dfc3af0b5f3f1dc4402a1dc3b9d9e7ec5
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$shutdown_main" "$shutdown_base"
mkdir shutdown-merge
git --git-dir=sources.git archive "$shutdown_main" vllm_omni/distributed/omni_connectors | tar -x -C shutdown-merge
connector=vllm_omni/distributed/omni_connectors/connectors/mooncake_transfer_engine_connector.py
git --git-dir=sources.git diff "$shutdown_base" "$partial_fix" -- "$connector" > shutdown-merge.patch
(cd shutdown-merge && git apply ../shutdown-merge.patch)
.venv/bin/python tools/validation/mooncake_native_encode_close.py shutdown-merge
```

The merged tree `0806bd341258aba9cb89629afd822a22553d91d6` passed the same
native TCP shutdown and restart checks. A separate CPU serializer check used
`torch.int32` input with shape `(4, 1)` and strides `(1, 4)`. The exact PR
head's serializer rejected that input when viewing bytes. The merged
serializer encoded it into 65 bytes and restored its shape, dtype, and
values exactly. This input was checked through `OmniSerde.serialize_into`;
the native shutdown replay uses its own contiguous payload.

## Integration with #9962 deadline receive

The connector blob at upstream `10554d6285e270ada19e17712db25cb0d8ac6fd8`
matches the connector blob at both PR merge bases. Using that blob for a
file-level three-way merge of `0289a2097edb03a6ec54f73d9dff129d57265d80`
and `90d3adb19b0371788f013115af16aa02234cab5b` reports four conflict hunks.
The overlapping changes cover admission to `put()`, serialization, input
buffer ownership, and shutdown.

The [reference resolution](mooncake_deadline_buffer_reference.patch) applies to
the exact #9962 head. It keeps #9962's active-put accounting and its copy of
caller-owned `ManagedBuffer` inputs. It adds the reusable serialization buffer
to the copy path and clears it under the existing state lock, after active
operations have drained. The resolved production file passed `git apply --check`,
Python compilation, and Ruff.

Run the late-ACK control on `review` from the #9962 shutdown comparison and
the combined production commit from the integration branch:

```bash
integrated=ff737dd0d8b0d6f32fef2cbf8b9de8b859f1f27b
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$integrated"
mkdir -p deadline-encode
git --git-dir=sources.git archive "$integrated" \
  vllm_omni/distributed/omni_connectors vllm_omni/data_entry_keys.py | tar -x -C deadline-encode
probe=tools/validation/mooncake_native_active_ownership.py
unset MC_TCP_PROTO
export OMNI_TEST_NATIVE_TCP_PROTO_VERSION=2
.venv/bin/python "$probe" review --deadline-aware --late-ack
.venv/bin/python "$probe" deadline-encode --deadline-aware --late-ack --verify-encode-buffer
.venv/bin/python "$probe" deadline-encode --deadline-aware --verify-encode-buffer
```

All three native TCP replays passed on Ubuntu 24.04 with Mooncake
non-CUDA 0.3.14. The late-ACK runs left the destination allocated when the
three-second receive deadline expired. The blocked second receive incremented
the capacity counter, and the first write's eventual ACK freed the slot.
The second publication transferred exactly, with both pools fully reclaimed.
The combined connector reused the encoding buffer for the second publication
while preserving the first publication's registered bytes. Its ordinary
completion replay delivered both tensors exactly.

The [integration branch](https://github.com/apex-mochen/vllm-omni/tree/review/mooncake-10024-9962-integration)
also includes #10024's constructor-free regression fixture adjusted for
#9962's lifecycle state, capability metadata, and close-before-put rejection
`(False, 0, None)`. An isolated CPU invocation of that fixture passed with
an SDK stub, including the rejected encodes and legacy bytes-like inputs.

## MRv2 snapshot admission pressure

This replay runs the merge base of [#10409](https://github.com/vllm-project/vllm-omni/pull/10409),
including the upstream chunk cohort, output worker, queue, and delivery
tickets. It injects a test admission limit at the point where the PR adds
connector snapshot preparation. The fixture holds the first 2,176-byte payload
until the worker tries the second. It uses only Python's standard library.

```bash
main=0ac1fd4f379a3d35cb17a45893466660ee8ad54c
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$main"
mkdir mrv2-base
git --git-dir=sources.git archive "$main" \
    vllm_omni/worker_v2/omni_data_plane.py vllm_omni/worker_v2/delivery.py \
    vllm_omni/distributed/omni_connectors/model_runner/omni_connector_payload_transport.py |
    tar -x -C mrv2-base
python tools/validation/mrv2_snapshot_pressure_check.py mrv2-base
```

An 8,192-byte budget delivers both payloads and the later batch. With 4,096
bytes, the second preparation raises before it enters the send queue. The
worker quarantines delivery and rejects a later batch after the first
allocation is released and the available capacity is fully restored.

The tested merge base and PR head `b5c340fd` have the same cohort and
output-error handling methods. The fixture supplies the admission exception
and completion events locally. Mooncake native transport, GPU execution, and
the PR branch itself are outside this replay.
