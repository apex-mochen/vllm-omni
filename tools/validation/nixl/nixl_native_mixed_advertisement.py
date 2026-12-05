"""Replay an actual legacy stage client's advertisement in a rolling upgrade."""

import ast
from contextlib import closing
import multiprocessing
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import torch

from nixl_native_claim_cleanup import make_payload, producer
from nixl_native_relay import available_ports, components, request, result

HOST = "127.0.0.1"


def legacy_advertisement(source, connector_config, port_offset):
    path = Path(source) / "vllm_omni/engine/stage_engine_core_client.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "StageEngineCoreClientBase"
    )
    names = {
        "_build_payload_sender_info",
        "_get_kv_connector_config",
        "_resolve_sender_host_from_config",
    }
    methods = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in methods} == names
    client_class = ast.ClassDef(
        name="LegacyClient",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
        type_params=[],
    )
    scope = {"Any": Any, "os": os, "KV_TRANSFER_PORT_OFFSET": port_offset}
    module = ast.fix_missing_locations(ast.Module(body=[client_class], type_ignores=[]))
    exec(compile(module, str(path), "exec"), scope)
    client = scope["LegacyClient"]()
    client.stage_id = client.replica_id = 0
    client._resolve_contact_host = lambda: HOST
    client.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(stage_connector_config=connector_config)
    )
    return client._build_payload_sender_info()


def main(legacy_source, current_source):
    _, config, init, receiver_type = components(current_source)
    port, _ = available_ports()
    extra = {
        "host": HOST,
        "sender_host": " AUTO ",
        "zmq_port": port,
        "from_stage": 0,
        "num_threads": 0,
    }
    spec = config.ConnectorSpec(name="NixlConnector", extra=extra)
    receiver_config = init.resolve_connector_spec(
        spec, stage_id=1, role="receiver"
    ).extra
    receiver_config["metadata_query_timeout_ms"] = 2000
    assert (receiver_config["sender_host"], receiver_config["sender_zmq_port"]) == (
        HOST,
        port,
    )
    sender_config = {**extra, "role": "sender", "stage_id": 0}
    old_client_config = {"name": spec.name, "extra": sender_config}
    advertised = legacy_advertisement(
        legacy_source, old_client_config, init.KV_TRANSFER_PORT_OFFSET
    )
    assert advertised == {"host": " AUTO ", "zmq_port": port}, advertised

    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=producer, args=(legacy_source, sender_config, child))
    process.start()
    child.close()
    try:
        listener = result(parent, timeout=210)
        assert listener == {"host": HOST, "zmq_port": port}, listener
        with closing(receiver_type(receiver_config)) as receiver:
            cases = (
                (
                    "legacy-advertised",
                    {
                        "source_host": advertised["host"],
                        "source_port": advertised["zmq_port"],
                    },
                ),
                (
                    "concrete",
                    {
                        "source_host": listener["host"],
                        "source_port": listener["zmq_port"],
                    },
                ),
                ("absent", None),
            )
            for index, (key, metadata) in enumerate(cases, start=1):
                request(parent, "put", (key, index))
                reply = receiver.get("0", "1", key, metadata)
                assert reply is not None, key
                value, _ = reply
                assert value["marker"] == index
                torch.testing.assert_close(
                    value["tensor"], make_payload(index)["tensor"], rtol=0, atol=0
                )
                assert request(parent, "state") == ({}, 0)
                print(
                    f"MIXED_NIXL_PASS {key}: exact tensor, producer reclaimed",
                    flush=True,
                )
    finally:
        if process.is_alive():
            try:
                parent.send(("stop", None))
            except (BrokenPipeError, EOFError):
                pass
        parent.close()
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join(5)
    assert process.exitcode == 0, process.exitcode


if __name__ == "__main__":
    main(*sys.argv[1:])
