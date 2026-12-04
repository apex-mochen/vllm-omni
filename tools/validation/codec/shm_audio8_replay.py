"""Replay actual Audio8 chunk payloads across mixed serializer revisions."""

from collections import defaultdict
from contextlib import closing
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

import torch

from shm_replay import load, receive

CODEBOOKS = 10
FRAME_COUNTS = (49, 55)
EXTRA = {
    "initial_codec_chunk_frames": 4,
    "codec_chunk_frames": 25,
    "codec_left_context_frames": 25,
}


def frames(count):
    return torch.arange(1, count * CODEBOOKS + 1, dtype=torch.long).reshape(
        -1, CODEBOOKS
    )


def publish(connector, scope):
    process = importlib.import_module(
        "vllm_omni.model_executor.stage_input_processors.audio8_tts"
    ).slow_ar_to_codec_decoder_async_chunk
    manager = SimpleNamespace(
        code_prompt_token_ids=defaultdict(list),
        put_req_chunk=defaultdict(int),
        connector=connector,
    )
    wire = {}
    write = connector._write_bytes

    def record(data, name):
        wire[name] = (len(data), hashlib.sha256(data).hexdigest())
        return write(data, name)

    connector._write_bytes = record
    metadata = {}
    for count in FRAME_COUNTS:
        req = SimpleNamespace(
            external_req_id=f"{scope}_{count}", is_finished=lambda: False
        )

        def send(payload):
            index = manager.put_req_chunk[req.external_req_id]
            key = f"{req.external_req_id}_0_{index}"
            ok, size, info = connector.put("0", "1", key, payload)
            assert ok and size == wire[key][0]
            metadata[key] = info
            manager.put_req_chunk[req.external_req_id] += 1

        for frame in frames(count):
            result = process(manager, {"codes": {"audio": frame}}, req)
            if result is not None:
                send(result)
        send(process(manager, None, req, is_finished=True))
        assert manager.put_req_chunk[req.external_req_id] == 8
    return metadata, {key.removeprefix(scope): value for key, value in wire.items()}


def consume(connector, scope, metadata):
    for count in FRAME_COUNTS:
        cursor = 0
        expected = frames(count).T
        left_sizes = [0, 4, 8, 12, 16, 20, 24, 25 if count == 55 else 0]
        new_sizes = [4] * 6 + [25, count - 49]
        for index, (left, new) in enumerate(zip(left_sizes, new_sizes, strict=True)):
            key = f"{scope}_{count}_0_{index}"
            message = connector.get(
                "0", "1", key, metadata[key] if index % 2 == 0 else None
            )
            assert message is not None, key
            decoded, size = message
            assert size == metadata[key]["size"]
            meta = decoded["meta"]
            assert int(meta.get("left_context_size", 0)) == left, key
            assert bool(meta["finished"]) == (index == 7), key
            audio = decoded["codes"]["audio"]
            if new:
                torch.testing.assert_close(
                    audio, expected[:, cursor - left : cursor + new], rtol=0, atol=0
                )
            else:
                assert audio.numel() == 0, key
            cursor += new
        assert cursor == count


def worker(source, stage, scope, pipe):
    connector_type, _ = load(source)
    with (
        pipe,
        closing(
            connector_type({"stage_id": stage, "wakeup_scope": scope, **EXTRA})
        ) as connector,
    ):
        pipe.send("ready")
        message = receive(pipe)
        if stage == 0:
            assert message == "start"
            pipe.send(publish(connector, scope))
            assert receive(pipe) == "read"
            connector.reap_consumed()
            assert not connector._pending_keys
        else:
            consume(connector, scope, message)
        pipe.send("done")


def run(source, target):
    ctx = multiprocessing.get_context("spawn")
    scope = uuid.uuid4().hex
    pipes, workers = [], []
    try:
        for stage, path in enumerate((source, target)):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(path, stage, scope, child))
            process.start()
            child.close()
            pipes.append(parent)
            workers.append(process)
        producer, consumer = pipes
        assert receive(producer) == receive(consumer) == "ready"
        producer.send("start")
        metadata, wire = receive(producer)
        assert len(wire) == 16
        consumer.send(metadata)
        assert receive(consumer) == "done"
        producer.send("read")
        assert receive(producer) == "done"
        for process in workers:
            process.join(15)
            assert process.exitcode == 0, process.exitcode
        print(
            f"AUDIO8_SHM_PAIR_PASSED {Path(source).name}->{Path(target).name}: 16 chunks",
            flush=True,
        )
        return wire
    finally:
        for pipe in pipes:
            pipe.close()
        for process in workers:
            if process.is_alive():
                process.terminate()
                process.join(5)


if __name__ == "__main__":
    sources = sys.argv[1:]
    assert len(sources) == 2
    results = [run(source, target) for source in sources for target in sources]
    assert all(result == results[0] for result in results)
    wire = json.dumps(results[0], sort_keys=True).encode()
    print(
        f"AUDIO8_SHM_PASSED manifest_sha256={hashlib.sha256(wire).hexdigest()}",
        flush=True,
    )
