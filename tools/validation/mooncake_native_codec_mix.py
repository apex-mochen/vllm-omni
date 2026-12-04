"""Check both directions of a mixed codec-registry deployment over native TCP."""

import hashlib
import importlib
import json
import multiprocessing
import socket
import sys
from contextlib import closing

import numpy as np
from PIL import Image
import torch

from mooncake_native_tcp import HOST, POOL_SIZE, configure, load_connector


def fixtures(types):
    return {
        "structured": {
            "typed": types.OmniPayloadStruct(
                codes=types.CodesStruct(
                    audio=torch.arange(96, dtype=torch.int32).reshape(12, 8)[:, ::2]
                ),
                meta=types.MetaStruct(request_id="mixed-revision", chunk_seq=7),
            ),
            "array": np.arange(9, dtype=np.float32),
            "image": Image.new("RGB", (3, 2), (1, 45, 79)),
        },
        "bytearray": bytearray(b"legacy encoded input"),
        "memoryview": memoryview(b"legacy encoded view"),
        "empty-bytearray": bytearray(),
    }


def verify(key, actual, expected):
    if key != "structured":
        assert type(actual) is bytes and actual == bytes(expected)
        return
    assert actual["typed"]["meta"]["request_id"] == "mixed-revision"
    assert actual["typed"]["meta"]["chunk_seq"] == 7
    torch.testing.assert_close(
        actual["typed"]["codes"]["audio"], expected["typed"].codes.audio, rtol=0, atol=0
    )
    np.testing.assert_array_equal(actual["array"], expected["array"])
    assert actual["image"].mode == expected["image"].mode
    assert actual["image"].size == expected["image"].size
    assert actual["image"].tobytes() == expected["image"].tobytes()


def peer(source, expected_registry, send_port, receive_port, pipe):
    module = load_connector(source)
    types = importlib.import_module("vllm_omni.data_entry_keys")
    data = fixtures(types)
    with (
        pipe,
        closing(configure(module, "sender", send_port)) as sender,
        closing(configure(module, "receiver", receive_port)) as receiver,
    ):
        assert hasattr(sender._serde.encoder, "codec_registry") == expected_registry
        assert hasattr(receiver._serde.decoder, "codec_registry") == expected_registry
        manifest, wire = {}, {}
        for key, payload in data.items():
            ok, size, metadata = sender.put("0", "1", key, payload)
            assert (
                ok and size == metadata["data_size"] and not metadata["is_fast_path"]
            ), key
            internal = sender._make_key(key, "0", "1")
            _, _, holder, owned, _, _ = sender._local_buffers[internal]
            assert owned
            manifest[key] = metadata
            wire[key] = (
                size,
                hashlib.sha256(holder.tensor.numpy().tobytes()).hexdigest(),
            )
        pipe.send((manifest, wire))
        assert pipe.poll(60)
        remote = pipe.recv()
        for index, key in enumerate(data):
            response = receiver.get(
                "0", "1", key, remote[key] if index % 2 == 0 else None
            )
            assert response is not None, key
            actual, size = response
            assert size == remote[key]["data_size"], key
            verify(key, actual, data[key])
            assert receiver.allocator.free_blocks == [(0, POOL_SIZE)], key
        pipe.send("received")
        assert pipe.poll(30) and pipe.recv() == "checked"
        assert not sender._local_buffers
        assert sender.allocator.free_blocks == [(0, POOL_SIZE)]
        pipe.send("reclaimed")


def main(buffer_only, combined):
    ctx = multiprocessing.get_context("spawn")
    with socket.socket() as first, socket.socket() as second:
        first.bind((HOST, 0))
        second.bind((HOST, 0))
        ports = (first.getsockname()[1], second.getsockname()[1])
    pipes, processes = [], []
    try:
        for index, source in enumerate((buffer_only, combined)):
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=peer,
                args=(source, bool(index), ports[index], ports[1 - index], child),
            )
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        manifests = []
        for pipe in pipes:
            assert pipe.poll(75)
            manifests.append(pipe.recv())
        assert manifests[0][1] == manifests[1][1], manifests
        for pipe, remote in zip(pipes, reversed(manifests), strict=True):
            pipe.send(remote[0])
        for pipe in pipes:
            assert pipe.poll(60) and pipe.recv() == "received"
        for pipe in pipes:
            pipe.send("checked")
        for pipe in pipes:
            assert pipe.poll(30) and pipe.recv() == "reclaimed"
    finally:
        for pipe in pipes:
            pipe.close()
        for process in processes:
            process.join(12)
            if process.is_alive():
                process.terminate()
                process.join(5)
    assert all(process.exitcode == 0 for process in processes)
    print(
        "MOONCAKE_CODEC_MIX_PASSED: four exact transfers in each direction, all pools reclaimed"
    )
    print(json.dumps(manifests[0][1], sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
