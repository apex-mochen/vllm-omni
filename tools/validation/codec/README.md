# Cross-process SHM replay for #10023

This probe uses the production `SharedMemoryConnector`, POSIX shared memory, and two Python processes. It compares upstream with the serializer production changes from [#10023](https://github.com/vllm-project/vllm-omni/pull/10023) applied to upstream. The built-in payload contains the project's `OmniPayloadStruct` with codec IDs and metadata, an ndarray, and a PIL image. It is sent and received using all four revision combinations.

The three custom-leaf cases exercise default configuration, private registration on the sender only, and private registration on both processes. These cases use a diagnostic type and explicitly access the connector's internal serializer. The harness isolates connector imports from the full vLLM runtime and does not run a model.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install 'numpy==2.2.6' 'Pillow==11.3.0' 'msgspec==0.19.0'

git init --bare sources.git
main=5dd51173a66893a415bfe8c22c389967420f8fd8
overlay=7a70282c8399daf5b64ffcfbc302e21a023b18fe
git --git-dir=sources.git fetch --depth=1 https://github.com/vllm-project/vllm-omni.git "$main"
git --git-dir=sources.git fetch --depth=1 https://github.com/apex-mochen/vllm-omni.git "$overlay"
mkdir main overlay
paths=(vllm_omni/distributed/omni_connectors vllm_omni/entrypoints/stage_utils.py vllm_omni/data_entry_keys.py vllm_omni/model_executor/stage_input_processors/audio8_tts.py)
git --git-dir=sources.git archive "$main" "${paths[@]}" | tar -x -C main
git --git-dir=sources.git archive "$overlay" "${paths[@]}" | tar -x -C overlay
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python tools/validation/codec/shm_replay.py main overlay
```

## Audio8 TTS chunk compatibility

Use the same sources and environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python tools/validation/codec/shm_audio8_replay.py main overlay
```

This replay feeds deterministic ten-codebook frames into Audio8 TTS's
upstream `slow_ar_to_codec_decoder_async_chunk` processor with the shipped
4-frame initial chunk, 25-frame regular chunk, and 25-frame left-context
settings. It sends the emitted payloads through the configured transport,
`SharedMemoryConnector`, with default codec behavior on each peer.

Each revision pairing exercises a 49-frame stream ending on a chunk boundary
and a 55-frame stream ending with a six-frame tail. The receiving process
checks frame values, left context, finish flags, and exact frame count after
dropping context. It reads through both explicit metadata and key lookup,
and compares the wire sizes and hashes across all four pairings. The inputs
are synthetic codec IDs. Model inference and waveform decoding are outside
this replay.

All four sender/receiver revision pairings passed 16 chunks each. The
per-chunk wire manifest had SHA-256
`051ef75aeea5cc2d9cac468a397c38ada1134af9e50e40307f5af0d9e12a0376`
on every pairing. Each sender reclaimed all SHM publication records.
