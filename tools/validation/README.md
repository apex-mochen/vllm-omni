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
