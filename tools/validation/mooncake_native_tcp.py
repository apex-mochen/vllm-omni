"""Run the OmniConnector on native Mooncake TCP in two local processes."""

import argparse
import ctypes
import hashlib
import importlib
import json
import multiprocessing
import os
import socket
import sys
import types
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import torch

HOST = "127.0.0.1"
POOL_SIZE = 8 * 1024 * 1024


def load_connector(source):
    root = Path(source).resolve() / "vllm_omni"
    for name, path in (
        ("vllm_omni", root),
        ("vllm_omni.distributed", root / "distributed"),
        (
            "vllm_omni.distributed.omni_connectors",
            root / "distributed" / "omni_connectors",
        ),
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        sys.modules[name] = module

    # Only the serializer's unrelated vLLM result types are stubbed.
    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    sys.modules["vllm"] = vllm
    outputs = types.ModuleType("vllm.outputs")
    outputs.RequestOutput = type("RequestOutput", (), {})
    outputs.CompletionOutput = type("CompletionOutput", (), {})
    sys.modules["vllm.outputs"] = outputs

    module = importlib.import_module(
        "vllm_omni.distributed.omni_connectors.connectors.mooncake_transfer_engine_connector"
    )
    from mooncake.engine import TransferEngine

    assert module.TransferEngine is TransferEngine
    return module


def configure(module, role, port, **overrides):
    config = {
        "host": HOST,
        "protocol": "tcp",
        "role": role,
        "zmq_port": port,
        "sender_host": HOST,
        "sender_zmq_port": port,
        "memory_pool_size": POOL_SIZE,
        "memory_pool_device": "cpu",
        "buffer_ttl_seconds": 180,
    }
    if (version := os.environ.get("OMNI_TEST_NATIVE_TCP_PROTO_VERSION")) is not None:
        config["native_tcp_proto_version"] = int(version)
    config.update(overrides)
    # CPU-only PyTorch cannot allocate CUDA-pinned memory. Keep the real
    # connector pool and native register_memory call, using pageable DRAM.
    with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
        connector = module.MooncakeTransferEngineConnector(config)
    assert not connector.pool.is_pinned()
    assert connector.rpc_port > 0
    return connector


def payloads():
    return {
        "first": {"ids": [1, 2, 3], "tensor": torch.arange(32, dtype=torch.int32)[::2]},
        "large": {
            "label": "second encode",
            "tensor": torch.arange(262144, dtype=torch.int32),
        },
        "last": {
            "ids": [8, 13],
            "tensor": torch.arange(12, dtype=torch.int32).reshape(3, 4).T,
        },
        "raw": b"native Mooncake TCP",
        "bytearray": bytearray(b"legacy encoded input"),
        "empty-bytearray": bytearray(),
        "memoryview": memoryview(b"legacy encoded view"),
    }


def send(source, port, pipe, workload=None):
    module = load_connector(source)
    with pipe, closing(configure(module, "sender", port)) as connector:
        manifest = {}
        for key, value in (workload.payloads() if workload else payloads()).items():
            ok, size, metadata = (
                workload.publish(connector, key, value)
                if workload
                else connector.put("0", "1", key, value)
            )
            assert ok and size == metadata["data_size"], key
            manifest[key] = metadata
        fingerprints = {}
        for key, metadata in manifest.items():
            stored_key = connector._make_key(key, "0", "1")
            addresses, lengths, *_ = connector._local_buffers[stored_key]
            assert len(addresses) == len(lengths) == 1
            wire = ctypes.string_at(addresses[0], lengths[0])
            fingerprints[key] = {
                "size": len(wire),
                "sha256": hashlib.sha256(wire).hexdigest(),
                "fast_path": metadata["is_fast_path"],
            }
        pipe.send((manifest, fingerprints))
        assert pipe.poll(100) and pipe.recv() == "transfers complete"
        assert not connector._local_buffers, list(connector._local_buffers)
        assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
        pipe.send("sender pool fully reclaimed")


def receive(source, port, pipe, workload=None):
    module = load_connector(source)
    assert pipe.poll(45), "Sender did not announce payloads"
    manifest, fingerprints = pipe.recv()
    with closing(configure(module, "receiver", port)) as connector:
        data = workload.payloads() if workload else payloads()
        for index, (key, expected) in enumerate(data.items()):
            metadata = manifest[key] if index % 2 == 0 else None
            result = connector.get("0", "1", key, metadata)
            assert result is not None, key
            actual, size = result
            assert size == fingerprints[key]["size"], key
            if workload:
                workload.verify(actual, expected)
            elif key == "raw":
                assert isinstance(actual, module.ManagedBuffer), key
                try:
                    assert actual.to_bytes()[:size] == expected, key
                finally:
                    actual.release()
            elif isinstance(expected, dict):
                assert type(actual) is dict and actual.keys() == expected.keys(), key
                for field, value in expected.items():
                    if torch.is_tensor(value):
                        torch.testing.assert_close(actual[field], value, rtol=0, atol=0)
                    else:
                        assert actual[field] == value, (key, field)
            else:
                assert type(actual) is bytes and actual == bytes(expected), key
            assert connector.allocator.free_blocks == [(0, POOL_SIZE)], key
            print(f"PASS {key}: {size} bytes, receiver pool reclaimed", flush=True)
        assert connector.health()["gets"] == len(manifest)
        pipe.send("transfers complete")
        assert pipe.poll(10) and pipe.recv() == "sender pool fully reclaimed"
    return fingerprints


def main(source, result_path, receiver_source=None, workload=None):
    ctx = multiprocessing.get_context("spawn")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    receiver, sender = ctx.Pipe()
    worker = ctx.Process(target=send, args=(source, port, sender, workload))
    worker.start()
    sender.close()
    try:
        with receiver:
            fingerprints = receive(receiver_source or source, port, receiver, workload)
    finally:
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
    assert worker.exitcode == 0, worker.exitcode
    Path(result_path).write_text(
        json.dumps(fingerprints, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("result_path")
    parser.add_argument("--receiver-source")
    args = parser.parse_args()
    main(args.source, args.result_path, args.receiver_source)
