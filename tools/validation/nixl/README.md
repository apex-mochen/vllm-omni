# Native CPU NIXL replay for vLLM-Omni #10412

The replay runs three connector processes with native NIXL 1.5.2, UCX TCP, ZeroMQ, and PyTorch CPU tensors. Stage 1 verifies the incoming tensor before transforming it and forwarding it to stage 2. The replay checks payload equality, sink address selection, and sender ownership after acknowledgement. It exercises an advertised endpoint, a deliberately omitted request endpoint, and an explicit sender configuration. It does not load a model or use GPU memory.

Use Ubuntu 24.04 x86-64 and Python 3.12. The harness executes the upstream Stage connector configuration builder and the vLLM NIXL adapter with a minimal local package bootstrap. It does not replace the native agent.

```bash
sudo apt-get update
sudo apt-get install -y python3-venv ibverbs-providers libibverbs1 libnuma1 curl git
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install 'msgspec==0.19.0' 'numpy==2.2.6' 'Pillow==11.3.0' 'pyzmq==26.4.0'
.venv/bin/python -m pip install --no-deps 'nixl==1.5.2' 'nixl-cu12==1.5.2'

adapter=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$adapter/vllm/distributed/nixl_utils.py" \
  -o tools/validation/nixl/upstream-nixl_utils.py
echo '95ca34edd0006d2914e170cddadcc793b1c58eda462f20b76432cf9800fd2f86  tools/validation/nixl/upstream-nixl_utils.py' | sha256sum -c -

git init --bare sources.git
base=5dd51173a66893a415bfe8c22c389967420f8fd8
overlay=b0bcdf6ded258943789e6ac9029612c7cb81785f
pr_head=79664dfd32f6078bf66b619cd01ae27dc3febc70
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$base"
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$overlay" "$pr_head"
mkdir nixl-base nixl-overlay nixl-head
paths=(vllm_omni/distributed/omni_connectors vllm_omni/engine/stage_init_utils.py
       vllm_omni/engine/stage_engine_core_client.py vllm_omni/data_entry_keys.py)
git --git-dir=sources.git archive "$base" "${paths[@]}" | tar -x -C nixl-base
git --git-dir=sources.git archive "$overlay" "${paths[@]}" | tar -x -C nixl-overlay
git --git-dir=sources.git archive "$pr_head" "${paths[@]}" | tar -x -C nixl-head

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UCX_TLS=tcp,self UCX_RCACHE_MAX_UNRELEASED=1024
runner=tools/validation/nixl/nixl_native_relay.py
.venv/bin/python "$runner" nixl-base baseline
.venv/bin/python "$runner" nixl-overlay patched
.venv/bin/python "$runner" nixl-head patched
```

To verify the shared producer and receiver handling of automatic hosts on
`ec968e3d`, fetch and unpack that revision, then run the same three endpoint
cases with each spelling:

```bash
current=ec968e3d422faa92fcb40b1a376449f888dc75af
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$current"
mkdir nixl-current
git --git-dir=sources.git archive "$current" "${paths[@]}" | tar -x -C nixl-current
for host in auto null padded-auto; do
  NIXL_TEST_HOST="$host" .venv/bin/python "$runner" nixl-current patched
done
```

The stage client also derives both request-scoped addresses in this separate run.
The probe loads the stage client's address builder from the pinned source.
The padded host case uses the native listener's address as the contact
address. The automatic sender override case binds a concrete address and
supplies a different contact address. The replay uses the resulting metadata
for the advertised-endpoint case and also tries the no-metadata and
explicit-address controls.

```bash
stage_endpoint_head=5a3b14e897d871a04cceecf820beebf5d8a481f5
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$stage_endpoint_head"
mkdir nixl-stage-endpoint
git --git-dir=sources.git archive "$stage_endpoint_head" "${paths[@]}" \
  vllm_omni/engine/stage_engine_core_client.py | tar -x -C nixl-stage-endpoint
for host in padded-auto sender-auto; do
  NIXL_TEST_STAGE_ENDPOINTS=1 NIXL_TEST_HOST="$host" \
    .venv/bin/python "$runner" nixl-stage-endpoint patched
done
```

## Legacy automatic host in request metadata

The original stage client could forward a whitespace-padded automatic host.
The current sink recognizes that placeholder and uses its configured endpoint.
Concrete request metadata still takes precedence.

```bash
metadata_head=2f45ebf1dfbd140ec31556c0980db52519e721f4
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$metadata_head"
mkdir nixl-legacy-metadata
git --git-dir=sources.git archive "$metadata_head" "${paths[@]}" \
  vllm_omni/engine/stage_engine_core_client.py | tar -x -C nixl-legacy-metadata
for host in padded-auto sender-auto; do
  NIXL_TEST_STARTUP_TIMEOUT_S=210 NIXL_TEST_STAGE_ENDPOINTS=1 NIXL_TEST_STALE_METADATA=1 NIXL_TEST_HOST="$host" \
    .venv/bin/python "$runner" nixl-legacy-metadata patched
done
```

### Actual legacy sender and current receiver

This paired replay runs the upstream NIXL sender at `5dd51173` and the
receiver at `2f45ebf1` in separate processes. It derives the request endpoint
with the upstream stage client's address builder. The upstream sender binds
its concrete host and the older client advertises the configured `" AUTO "`.
The current receiver reads the tensor using this metadata, then repeats with
the concrete endpoint and with metadata omitted.

```bash
mkdir -p nixl-legacy-sender
git --git-dir=sources.git archive "$base" "${paths[@]}" \
  vllm_omni/engine/stage_engine_core_client.py | tar -x -C nixl-legacy-sender
.venv/bin/python tools/validation/nixl/nixl_native_mixed_advertisement.py \
  nixl-legacy-sender nixl-legacy-metadata
```

All three cases passed on Linux with NIXL 1.5.2 and UCX TCP. The
receiver read exact tensor values and the legacy producer reported
zero live registrations after each ACK.

## Endpoint fallback with #8744 claim ownership

The [reference patch](nixl_10412_8744_reference.patch) applies the #10412 diff
to exact #8744 head `6619523e`. The connector's import
conflict keeps the #8744 error handling and adds the host resolution helpers
from #10412. The native source below is `d409da60`.

```bash
ownership=6619523e76af2ea948e0f3deeef4033426ee8548
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$ownership"
git --git-dir=sources.git worktree add --detach combined "$ownership"
patch="$PWD/tools/validation/nixl/nixl_10412_8744_reference.patch"
git -C combined apply --check "$patch"
git -C combined apply "$patch"
probe=tools/validation/nixl
.venv/bin/python "$probe/nixl_native_mixed_advertisement.py" legacy combined
NIXL_TEST_STAGE_ENDPOINTS=1 NIXL_TEST_STALE_METADATA=1 NIXL_TEST_HOST=sender-auto \
  .venv/bin/python "$probe/nixl_native_relay.py" combined patched
.venv/bin/python "$probe/nixl_native_claim_cleanup.py" combined --lazy-registration
```

Use the `legacy` source and native TCP setup from the legacy-advertisement replay.
The mixed revision test exercises the older client's literal automatic address.
The relay uses the combined branch's stage client and different addresses for
its stage contact and connector binding. The ownership check expects zero
native registrations before the first claim. It pauses the receiver after
claiming a payload and checks producer cleanup, an independent transfer, and
key reuse.
On a slow CPU guest, set `NIXL_TEST_STARTUP_TIMEOUT_S=240` for the relay and
ownership probes to allow additional time for child startup.

With NIXL 1.5.2 and UCX TCP on Linux, the legacy producer and combined receiver
returned exact tensor values for padded automatic, concrete, and omitted
metadata. The separate three-process relay passed advertised, missing,
configured, and stale endpoint cases with exact tensors. Each successful case
reclaimed its source registrations after ACK.

The native ownership check confirmed that producer cleanup kept request A's
claimed registration live while independent request B finished. A then read
its exact tensor and acknowledged completion. Reusing A's key returned the
new tensor, and the producer ended with zero live registrations.

### Lost completion reply during key reuse

This probe drops the first completion reply after the real producer handler
has reclaimed the source allocation. It verifies the first tensor, publishes
a new generation under the same key, and pauses its READ after the receiver
claims it. The first receiver then retries the old completion. The probe
checks that the retry carries the same generation and claim, and that the new
generation's claim and registration survive until its own READ completes.
The fixture gives metadata queries and completion replies a two-second socket
timeout so the emulated guest reaches the intended completion-retry case.

Use `combined` from the reference patch above, and prepare the control from
main `ec4b3cb5` with the same native TCP environment:

```bash
ack_main=ec4b3cb5021a84a44b9f28757136262b78b43d4f
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$ack_main"
mkdir ack-main
git --git-dir=sources.git archive "$ack_main" vllm_omni/distributed/omni_connectors | tar -x -C ack-main
.venv/bin/python tools/validation/nixl/nixl_native_lost_ack.py ack-main
.venv/bin/python tools/validation/nixl/nixl_native_lost_ack.py combined
```

Both control `ec4b3cb5` and combined `d409da60` passed on native NIXL 1.5.2
and UCX TCP. The first completion reclaimed its generation before the reply
was dropped. The repeated completion did not retire the replacement claim.
The replacement READ returned the exact tensor, and its completion cleared
the sender's pending entry and registrations. This covers one lost reply
with same-key reuse while both processes remain alive.

## Producer cleanup with an outstanding claim

After preparing the source trees and environment above, run:

```bash
claim_probe=tools/validation/nixl/nixl_native_claim_cleanup.py
.venv/bin/python "$claim_probe" nixl-base
.venv/bin/python "$claim_probe" nixl-current
```

One receiver pauses after acquiring the source claim for A. The producer calls
`cleanup(A)`, and the probe checks that A retains its claim and registered
storage while a second receiver independently transfers B. The first receiver
then proceeds through a real NIXL READ and ACK. The producer reuses A's key and
checks that the new value arrives and all registrations are released.

Upstream `5dd51173` and #10412 head `ec968e3d` both passed on Ubuntu 24.04
with native NIXL 1.5.2 and UCX TCP. Each revision completed all three
receives with exact tensor values and ended with zero producer registrations.

The gate is before READ submission, so it exercises the ownership contract
between claim acquisition and ACK. The probe does not measure native teardown
latency or exercise EngineCore scheduling or model/GPU execution.

## Producer shutdown with an outstanding claim

Run the same probe against upstream and the exact `5a3b14e8` PR revision
prepared above.

```bash
claim_probe=tools/validation/nixl/nixl_native_claim_cleanup.py
.venv/bin/python "$claim_probe" nixl-base --close
.venv/bin/python "$claim_probe" nixl-stage-endpoint --close
```

The receiver pauses after claiming a published tensor. The producer publishes a
second tensor and calls `close()`. The probe checks that the unclaimed
registration is reclaimed and the claimed registration survives while shutdown
is deferred. It then resumes the receiver and checks the exact tensor, the
completion ACK, and the end of the background closer with zero producer
registrations. It measures connector behavior on native CPU NIXL and UCX TCP.

## Metadata request socket reuse after a miss

Run against the source trees and environment above:

```bash
socket_probe=tools/validation/nixl/nixl_native_req_socket.py
.venv/bin/python "$socket_probe" nixl-base
.venv/bin/python "$socket_probe" nixl-stage-endpoint
```

After a normal metadata miss, the receiver keeps the same ZeroMQ request
socket and uses it to read the next published tensor. The producer then gates
one reply until the receiver's configured metadata receive timeout expires.
The receiver closes that socket and uses a new socket to read the next tensor
at the same endpoint. The probe uses real ZeroMQ TCP sockets and native NIXL
CPU transfers and checks the returned tensor values and sender reclamation.

## MiniMax H3 conditioning across serializer revisions

Use the Linux native TCP environment above. The control includes #10412's
endpoint change over upstream `ec4b3cb5`. The other peer has the same
connector with the two production serializer files from #10023. Both peers
use the MiniMax H3 conditioning contract from upstream.

```bash
h3_main=ec4b3cb5021a84a44b9f28757136262b78b43d4f
address_base=5dd51173a66893a415bfe8c22c389967420f8fd8
address_head=2f45ebf1dfbd140ec31556c0980db52519e721f4
codec_head=faaee98ae8c3afb891436c8ddf2bce1943df66fa
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$h3_main" "$address_base"
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$address_head" "$codec_head"
paths=(vllm_omni/distributed/omni_connectors vllm_omni/model_executor/models/minimax_h3/conditioning.py)
mkdir h3-control h3-registry
git --git-dir=sources.git archive "$h3_main" "${paths[@]}" | tar -x -C h3-control
git --git-dir=sources.git diff "$address_base" "$address_head" -- vllm_omni/distributed/omni_connectors > h3-address.patch
(cd h3-control && git apply ../h3-address.patch)
cp -a h3-control/. h3-registry/
codec_path=vllm_omni/distributed/omni_connectors/utils
git --git-dir=sources.git archive "$codec_head" "$codec_path/codec_registry.py" "$codec_path/serialization.py" | tar -x -C h3-registry
.venv/bin/python tools/validation/nixl/nixl_native_h3_conditioning.py h3-control h3-registry
```

The input contains deterministic BF16 text states, role IDs, a layout tensor,
and either two empty media slots or FP32 visual and audio condition tensors.
The receiver uses its configured fallback and the production conditioning
parser. The probe checks exact tensors, retains empty shapes without creating
zero-length DMA descriptors, compares the serialized header hashes and byte
counts, and checks that the source has no registrations after ACK.
This is a connector replay with synthetic conditioning tensors.

All four transfers passed with NIXL 1.5.2 over UCX TCP. The text-only and
reference cases transferred 31,096 and 31,768 bytes respectively in each
direction. The peers produced the same serialized header hash. In each case,
the production parser restored the conditioning and ACK reclaimed all source
registrations. The built-in tensor path covered this workload without a
model-specific codec registration.

## Scalar port ownership across worker coordinates

This Linux probe uses the upstream resolver and native NIXL/ZeroMQ
listeners on one local interface. It supplies the rank values passed by the
worker path for two coordinates in a TP=1, PP=2 replica. Both coordinates
have TP-local rank zero. The probe also binds a control connector at TP rank
one to verify that the ordinary TP stride selects a different listener.

```bash
main=10554d6285e270ada19e17712db25cb0d8ac6fd8
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$main"
mkdir -p nixl-port-main
git --git-dir=sources.git archive "$main" vllm_omni/distributed/omni_connectors | tar -x -C nixl-port-main
.venv/bin/python tools/validation/nixl/nixl_native_port_ownership.py nixl-port-main
```

The probe supplies the worker coordinates and starts the connector instances
directly. Model workers, distributed ranks, and model execution are outside the
replay.

Both PP coordinates resolved to TCP port 54405 in the recorded run. The first
listener bound successfully and the second returned `EADDRINUSE`. The
distinct-TP control bound port 54421 on the same interface.

### Ordinary diffusion payloads with CFG parallelism

On main `ec4b3cb5`, the MRv2 model runner rejects PP greater than one before
creating its data plane. The PP result above is therefore a resolver example.
The synchronous diffusion payload path has a different way to reach duplicate
listener ownership. Its leader selection considers the payload broadcast
groups. With TP=1, SP=1, HSDP disabled and CFG=2, the current group selection
omits CFG, so the two CFG coordinates each fall back to TP-local rank zero.
The synchronous connector manager computes its sender port from that same
TP-local rank.

```bash
cfg_main=ec4b3cb5021a84a44b9f28757136262b78b43d4f
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$cfg_main"
mkdir cfg-main
git --git-dir=sources.git archive "$cfg_main" vllm_omni/distributed/omni_connectors \
  vllm_omni/diffusion/worker/stage_payload.py \
  vllm_omni/diffusion/distributed/group_coordinator.py | tar -x -C cfg-main
.venv/bin/python tools/validation/nixl/diffusion_cfg_port_collision.py cfg-main
```

The probe loads the upstream group-selection, rank, and port functions with
fixture group coordinates. Two local processes then hold real ZeroMQ ROUTER
listeners through the bind check. Both CFG coordinates were elected and chose
port 57240. The second bind returned `EADDRINUSE`. A diagnostic control adds
the CFG group to the election and leaves the port formula unchanged. Only
CFG rank zero attempted to bind in that control. The probe tests election and
binding. Model execution and CFG tensor broadcast are outside this test.

To check fan-out separately on Linux, run the ordinary payload broadcast
method with a two-rank Gloo group. Rank zero starts with a tensor and rank
one starts without a payload. The fixture supplies the group's tensor and
object broadcast adapters, and both ranks check exact values after fan-out.

```bash
GLOO_SOCKET_IFNAME=lo .venv/bin/python tools/validation/nixl/diffusion_cfg_fanout_gloo.py cfg-main
```

For the production election with TP=2 and CFG=2, run the pinned upstream
methods on a four-process Linux Gloo grid. Each reference owner starts with
a distinct tensor. The probe verifies which ranks are elected, the exact
values seen by each rank, and the collective behavior when no payload is
available. It uses real Gloo collectives behind fixture group adapters.

```bash
cfg_fixed=881862897f36b86aab1b0f349db2d061a90266d2
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$cfg_fixed"
mkdir cfg-fixed
git --git-dir=sources.git archive "$cfg_fixed" vllm_omni/distributed/omni_connectors \
  vllm_omni/diffusion/worker/stage_payload.py \
  vllm_omni/diffusion/distributed/group_coordinator.py | tar -x -C cfg-fixed
GLOO_SOCKET_IFNAME=lo .venv/bin/python tools/validation/nixl/diffusion_cfg_tp_owner_gloo.py cfg-main base
GLOO_SOCKET_IFNAME=lo .venv/bin/python tools/validation/nixl/diffusion_cfg_tp_owner_gloo.py cfg-fixed fixed
```

In the Linux Gloo run, main elected ranks 0 and 2. Ranks 0–1 received
rank 0's tensor and ranks 2–3 received rank 2's tensor. Commit `881862897`
elected only rank 0 and delivered its exact tensor to all four ranks.
Every rank also returned `None` in the no-payload case in both runs.

Use `--production-coordinator` on both commands to exercise the upstream
`GroupCoordinator`. The harness supplies a CPU platform and the TP and CFG
rank layout. The real coordinators construct and use the Gloo groups.
The base and fixed runs reproduced the same ownership and exact tensor
results with this option. All ranks also checked a nested empty BF16 tensor,
its accompanying metadata, and a separate no-payload broadcast.

The `wan2_2_egd_nixl` deploy config uses NIXL on the denoise-to-decode
edge. The topology declares `latents` as the denoiser's outgoing and the
decoder's incoming payload. The following probe drives the upstream send and
receive adapters with a synthetic BF16 BCTHW tensor. It uses two denoiser
processes in one Gloo group and a separate decoder. The fixture injects CFG
ownership so only denoiser rank zero creates a native NIXL sender. Both
denoiser ranks must produce the same transfer handle, which the decoder uses
to read its tensor. No Wan weights or GPU are needed.

```bash
GLOO_SOCKET_IFNAME=lo .venv/bin/python tools/validation/nixl/nixl_native_wan_cfg_handoff.py cfg-main
GLOO_SOCKET_IFNAME=lo .venv/bin/python tools/validation/nixl/nixl_native_wan_cfg_handoff.py cfg-main --receive-timeout 20
```

The first command uses the upstream adapter's two-second receive budget.
The second gives the emulated guest a separate diagnostic budget. The option
passes a different `retry_seconds` value to that one fixture call. With the
default budget, both denoiser ranks produced identical handles, but the
decoder reported missing `latents`. With the 20-second diagnostic budget,
the decoder received exact BF16 values over NIXL 1.5.2 and UCX TCP, and the
sender had zero pending entries and registrations after ACK. This replay
does not establish whether the production deadline is sufficient on GPUs.

To check cleanup after a timed-out receive, hold the connector's observation
of native READ completion until the test releases a gate. The NIXL agent
still starts the READ. The fixture checks that destination registrations and
the source claim survive the receive timeout, that producer cleanup keeps
the claimed source live, and that receiver shutdown waits for late completion.
Releasing the gate restores native completion polling so the close worker
can drain its transfer and send the final ACK.

```bash
GLOO_SOCKET_IFNAME=lo .venv/bin/python tools/validation/nixl/nixl_native_wan_cfg_handoff.py \
  cfg-main --receive-timeout 5 --check-timeout-cleanup
```

On main `ec4b3cb5`, the decoder reported missing `latents` at the forced
timeout. The destination transfer and registrations stayed live, and producer
cleanup left one claim with its source registration intact. Receiver `close()`
deferred teardown. Once native completion polling resumed, the close worker
drained the receiver and sent the late ACK. The sender ended with no pending
entries or registrations. The fixture controls observation of completion;
this result is a buffer-lifecycle check, independent of production latency.

## Post-bind NIXL endpoint handoff

In the same environment and with `nixl-port-main` above, run:

```bash
.venv/bin/python tools/validation/nixl/nixl_native_dynamic_endpoints.py nixl-port-main
```

The probe holds the preferred port open, then starts two producer processes
with the NIXL connector's existing direct `zmq_port=0` option. It reads the
assigned ports using `get_connection_info()` and supplies each to the
receiver. The producers publish different tensors with the same logical key.
The receiver uses request metadata for one producer and `update_sender_info()`
for the other. It checks both tensors, confirms that the first READ leaves the
other producer's claim state untouched, and verifies that both producers
reclaim their registered buffers after acknowledgements.

The stage worker's scalar port resolver rejects zero for stage 0, TP rank 0.
The replay initializes the receiver through that resolver and sets a 2-second
metadata query timeout for the VM. It then supplies the resolved endpoints to
the receiver. Runtime registration of endpoint lists and full model execution
are outside its scope.

In the recorded run, port 34829 stayed occupied. The producers bound 38691 and
41563, delivered both exact tensors, and ended with zero registrations.
