# Qwen2.5-Omni headless GPU acceptance for #10412

This runner prepares the three-stage same-GPU topology from [#9357](https://github.com/vllm-project/vllm-omni/issues/9357), using NIXL on both edges of Thinker → Talker → Code2Wav. It pins [the PR revision](https://github.com/vllm-project/vllm-omni/pull/10412) and a common upstream comparison, and generates the same deploy config from each revision. The run captures the Talker listener, the Code2Wav TCP destination, a request ID, HTTP status, and a decoded WAV.

## Run on an authorized GPU host

Use Linux, a compatible vLLM-Omni GPU container or Python environment, `strace`, and the locally downloaded `Qwen/Qwen2.5-Omni-3B` snapshot `f75b40e3da2003cdd6e1829b1f420ca70797c34e`. The original report used an A100 40 GB or an H100 80 GB. Expose one GPU to all three child processes. Use the same image, GPU and model snapshot for both runs. The environment must provide the runtime dependencies for both revisions and allow `strace` on child processes. The script binds its HTTP API and master to loopback. The NIXL listeners use the selected local interface.

```bash
git clone --filter=blob:none https://github.com/vllm-project/vllm-omni.git omni-src
git -C omni-src fetch origin refs/pull/10412/head
git -C omni-src worktree add --detach ../omni-base 5dd51173a66893a415bfe8c22c389967420f8fd8
git -C omni-src worktree add --detach ../omni-pr 2f45ebf1dfbd140ec31556c0980db52519e721f4

runner=/path/to/validation/tools/validation/nixl/headless/run_qwen25_headless.py
model=/path/to/snapshots/f75b40e3da2003cdd6e1829b1f420ca70797c34e
export CUDA_VISIBLE_DEVICES=0

python "$runner" --revision main --source omni-base --model "$model" --output base-run --run
python "$runner" --revision pr --source omni-pr --model "$model" --output pr-run --run
```

Use fresh output paths each time. Omitting `--run` writes the deploy file and launch manifest for inspection, without starting the server or requiring model weights. Keep the two GPU runs sequential so memory allocation and the four expected listener ports are available for each arm. Dependencies can be installed once and reused across both arms because the runner selects source through `PYTHONPATH`.

## Results

- **`manifest.json` and `environment.txt`** record the tested source, config digest, dependency versions and visible GPU.
- **`strace-preflight.txt`** records whether the environment can trace a child process before any model loads.
- **`stage0.log` through `stage2.log` and `stage2.connect.*`** capture registration, the producer listener, and the receiver's `connect`, `getsockopt`, and `close` calls. The runner uses the first audio request after readiness and records attempts to the second NIXL port during that request's time window.
- **`request.json`, `http.json`, `response.json`, `audio.wav`, and `result.json`** preserve the request, wire response and completed acceptance checks. Success requires HTTP 200, a nonempty PCM WAV, and a confirmed Code2Wav TCP connection to the Talker listener during the request. The runner accepts a successful `connect` or a nonblocking `connect` followed by `SO_ERROR=0` on the same file descriptor in the same trace file. If audio completes without that evidence, the runner retains the result and reports the endpoint evidence as incomplete.

Use `result.json`'s `outcome` for the run verdict. `phase` identifies where a
failed run stopped: GPU and tracing preflight, stage startup, the audio request,
post-request stage liveness, endpoint confirmation, or cleanup. A failed run
exits with an error and preserves any request timing and bind/dial evidence it
collected. HTTP 200 and a verified address can both appear in a failed run if
a stage exited before the liveness check. A passing run ends in `complete` and
includes the decoded WAV and its digest.

A Linux fixture using real child processes, HTTP, and `strace` verified the
verdicts for success, preflight failure, early stage exit, request timeout,
HTTP 503, a refused connection to the advertised listener, and a stage exit
after valid audio. These fixture runs do not exercise model inference.

This is a natural request with stage metadata handling enabled. Record any separate request-endpoint omission experiment separately from this run.

## Check the trace parser on Linux

With `strace`, PyYAML, and PyZMQ installed, run `python check_zmq_trace.py` from this directory. Keep TCP port 50062 free on loopback. The probe sends a request through a real ZeroMQ REQ socket and checks the nonblocking `connect` and `SO_ERROR` seen in the I/O thread trace. It checks an ACK from the advertised address and an ACK from a different address after the advertised connection is refused. Only the first case should satisfy `address_verified`. This probe exercises the trace parser without loading NIXL or model weights.
