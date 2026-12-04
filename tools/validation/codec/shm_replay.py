"""Replay actual SHM transport with default and explicitly registered leaf codecs."""

import ast
import importlib
import logging
import multiprocessing
from multiprocessing import shared_memory
from pathlib import Path
import sys
from types import ModuleType
from typing import Any
import uuid

import numpy as np
from PIL import Image
import torch


def package(name, path=None):
    module = ModuleType(name)
    module.__path__ = [] if path is None else [str(path)]
    sys.modules[name] = module
    return module


def load(source):
    root = Path(source) / "vllm_omni"
    package("vllm")
    outputs = package("vllm.outputs")
    outputs.RequestOutput = type("RequestOutput", (), {})
    outputs.CompletionOutput = type("CompletionOutput", (), {})
    package("vllm_omni", root)
    package("vllm_omni.entrypoints", root / "entrypoints")
    package("vllm_omni.distributed", root / "distributed")
    package(
        "vllm_omni.distributed.omni_connectors",
        root / "distributed" / "omni_connectors",
    )
    # The full stage utility imports engines. Load the exact two independent SHM helpers.
    stage = package("vllm_omni.entrypoints.stage_utils")
    stage.__dict__.update(
        Any=Any, _shm=shared_memory, logger=logging.getLogger(stage.__name__)
    )
    path = root / "entrypoints/stage_utils.py"
    selected = [
        node
        for node in ast.parse(path.read_bytes()).body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"shm_write_bytes", "shm_read_bytes"}
    ]
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"),
        vars(stage),
    )
    module = importlib.import_module(
        "vllm_omni.distributed.omni_connectors.connectors.shm_connector"
    )
    types = importlib.import_module("vllm_omni.data_entry_keys")
    return module.SharedMemoryConnector, types


class Leaf:
    def __init__(self, value):
        self.value = value


def encode_leaf(value):
    return {"__diagnostic_leaf__": True, "value": value.value}


def decode_leaf(value):
    return Leaf(value["value"])


def payload(types):
    return {
        "typed": types.OmniPayloadStruct(
            codes=types.CodesStruct(
                audio=torch.arange(96, dtype=torch.int32).reshape(12, 8)
            ),
            meta=types.MetaStruct(request_id="typed-stage-payload", chunk_seq=7),
        ),
        "array": np.arange(9, dtype=np.float32),
        "image": Image.new("RGB", (3, 2), (1, 45, 79)),
    }


def worker(source, stage, scope, pipe, register):
    constructor, types = load(source)
    conn = constructor({"stage_id": stage, "wakeup_scope": scope})
    try:
        if register and stage == 0:
            conn._serde.encoder.codec_registry.register(
                Leaf, "__diagnostic_leaf__", encode=encode_leaf
            )
        if register and stage == 1:
            conn._serde.decoder.codec_registry.register(
                Leaf, "__diagnostic_leaf__", decode=decode_leaf
            )
        pipe.send("ready")
        kind, key, meta = pipe.recv()
        if stage == 0:
            data = payload(types) if kind == "builtin" else {"leaf": Leaf(9)}
            pipe.send(conn.put("0", "1", key, data))
            assert pipe.recv() == "read-complete"
            pipe.send(conn.reap_consumed())
        elif kind != "skip":
            received, length = conn.get("0", "1", key, meta)
            if kind == "builtin":
                assert received["typed"]["meta"]["request_id"] == "typed-stage-payload"
                assert received["typed"]["meta"]["chunk_seq"] == 7
                torch.testing.assert_close(
                    received["typed"]["codes"]["audio"],
                    payload(types)["typed"].codes.audio,
                )
                np.testing.assert_array_equal(
                    received["array"], np.arange(9, dtype=np.float32)
                )
                assert received["image"].tobytes() == bytes((1, 45, 79)) * 6
                status = "exact builtin payload"
            elif register:
                assert type(received["leaf"]) is Leaf and received["leaf"].value == 9
                status = "typed custom leaf"
            else:
                assert received["leaf"] == {"__diagnostic_leaf__": True, "value": 9}
                status = "plain marker dict"
            pipe.send((status, length))
    finally:
        conn.close()
        pipe.close()


def receive(pipe):
    assert pipe.poll(90), "Child did not reply"
    return pipe.recv()


def run(source, target, kind, send_register=False, receive_register=False):
    ctx = multiprocessing.get_context("spawn")
    scope = uuid.uuid4().hex
    pairs = [ctx.Pipe() for _ in range(2)]
    workers = [
        ctx.Process(target=worker, args=(path, stage, scope, pairs[stage][1], register))
        for stage, (path, register) in enumerate(
            ((source, send_register), (target, receive_register))
        )
    ]
    try:
        for process in workers:
            process.start()
        send, get = (pair[0] for pair in pairs)
        for _, child in pairs:
            child.close()
        assert receive(send) == receive(get) == "ready"
        key = scope + "_0_0"
        send.send((kind, key, None))
        ok, sent_size, meta = receive(send)
        if not ok:
            assert kind == "custom" and not send_register and sent_size == 0
            get.send(("skip", key, None))
            outcome = "publication rejected"
        else:
            get.send((kind, key, meta))
            outcome, received_size = receive(get)
            assert sent_size == received_size
        send.send("read-complete")
        receive(send)
        for process in workers:
            process.join(25)
            assert process.exitcode == 0, process.exitcode
        print(
            f"SHM {Path(source).name}->{Path(target).name} {kind} registered={send_register}/{receive_register}: {outcome} ({sent_size} bytes)",
            flush=True,
        )
        return ok, sent_size
    finally:
        for parent, child in pairs:
            parent.close()
            child.close()
        for process in workers:
            if process.is_alive():
                process.terminate()
                process.join(5)


if __name__ == "__main__":
    main, candidate = sys.argv[1:]
    builtins = [
        run(source, target, "builtin")
        for source in (main, candidate)
        for target in (main, candidate)
    ]
    assert len(set(builtins)) == 1 and builtins[0][0]
    assert not run(candidate, candidate, "custom")[0]
    assert run(candidate, candidate, "custom", send_register=True)[0]
    assert run(
        candidate, candidate, "custom", send_register=True, receive_register=True
    )[0]
    print("CODEC_SHM_REPLAY_PASSED", flush=True)
