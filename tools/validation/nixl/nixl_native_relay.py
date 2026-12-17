"""Reproduce the NIXL receiver fallback over native UCX in three Linux processes."""

import ast
import importlib
import logging
import multiprocessing
import os
import socket
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch

PACKAGE = "vllm_omni.distributed.omni_connectors"


def package(name, path=None):
    module = ModuleType(name)
    module.__path__ = [] if path is None else [str(path)]
    sys.modules[name] = module
    return module


def runtime_logger(name):
    logger = logging.getLogger(name)
    logger.info_once = logger.info
    logger.warning_once = logger.warning
    return logger


def components(source):
    root = Path(source).resolve() / "vllm_omni"
    package("vllm_omni", root)
    package("vllm_omni.distributed", root / "distributed")
    omni = package(PACKAGE, root / "distributed/omni_connectors")
    package("vllm")
    package("vllm.distributed")
    outputs = ModuleType("vllm.outputs")
    outputs.RequestOutput = type("RequestOutput", (), {})
    outputs.CompletionOutput = type("CompletionOutput", (), {})
    sys.modules[outputs.__name__] = outputs
    logger = ModuleType("vllm.logger")
    logger.init_logger = runtime_logger
    sys.modules[logger.__name__] = logger
    platform = ModuleType("vllm.platforms")
    platform.current_platform = SimpleNamespace(is_rocm=lambda: False)
    sys.modules[platform.__name__] = platform
    # Execute the vLLM lazy loader, using exactly the same native SDK alias.
    name = "vllm.distributed.nixl_utils"
    utils = ModuleType(name)
    sys.modules[name] = utils
    path = Path(__file__).with_name("upstream-nixl_utils.py")
    exec(compile(path.read_bytes(), str(path), "exec"), vars(utils))
    config = importlib.import_module(f"{PACKAGE}.utils.config")
    init = importlib.import_module(f"{PACKAGE}.utils.initialization")
    omni.get_stage_connector_config = init.get_stage_connector_config
    connector = importlib.import_module(f"{PACKAGE}.connectors.nixl_connector")
    return root, config, init, connector.NixlConnector


def load_stage_spec(root, config, init):
    path = root / "engine/stage_init_utils.py"
    tree = ast.parse(path.read_bytes())
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "get_stage_connector_spec"
    )
    scope = {
        "Any": Any,
        "TRANSFER_ENGINE_CONNECTOR_NAMES": config.TRANSFER_ENGINE_CONNECTOR_NAMES,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[node.name]


def stage_specs(source, port_01, port_12):
    root, config, init, _ = components(source)
    host_case = os.environ.get("NIXL_TEST_HOST")
    case_config = {
        "host": {"null": None, "padded-auto": " AUTO ", "sender-auto": "127.0.0.1"}.get(
            host_case, "auto"
        ),
        "num_threads": 0,
        "metadata_query_timeout_ms": 2000,
        "transfer_timeout_s": 15,
    }
    if host_case == "sender-auto":
        case_config["sender_host"] = " AUTO "
    deploy = config.OmniTransferConfig(
        connectors={
            ("0", "1"): config.ConnectorSpec(
                "NixlConnector", {**case_config, "zmq_port": port_01}
            ),
            ("1", "2"): config.ConnectorSpec(
                "NixlConnector", {**case_config, "zmq_port": port_12 - 1}
            ),
        }
    )
    builder = load_stage_spec(root, config, init)
    return init, [
        config.ConnectorSpec(**builder(deploy, stage, True)) for stage in range(3)
    ]


def send_config(source, port_01, port_12):
    init, specs = stage_specs(source, port_01, port_12)
    return [
        init.resolve_connector_spec(spec, stage_id=stage, role=spec.extra["role"]).extra
        for stage, spec in enumerate(specs)
    ]


def advertised_endpoints(source, ports, listeners):
    """Build request metadata using the exact source revision's stage client."""
    init, specs = stage_specs(source, *ports)
    namespace = {
        "Any": Any,
        "KV_TRANSFER_PORT_OFFSET": init.KV_TRANSFER_PORT_OFFSET,
        "is_auto_host": importlib.import_module(
            f"{PACKAGE}.utils.network"
        ).is_auto_host,
        "os": os,
    }
    path = Path(source) / "vllm_omni/engine/stage_engine_core_client.py"
    owner = next(
        node
        for node in ast.parse(path.read_bytes()).body
        if isinstance(node, ast.ClassDef) and node.name == "StageEngineCoreClientBase"
    )
    methods = {
        "_build_payload_sender_info",
        "_get_kv_connector_config",
        "_resolve_sender_host_from_config",
    }
    client = ast.ClassDef(
        name="Client",
        bases=[],
        keywords=[],
        decorator_list=[],
        type_params=[],
        body=[
            node
            for node in owner.body
            if isinstance(node, ast.FunctionDef) and node.name in methods
        ],
    )
    assert len(client.body) == len(methods)
    module = ast.fix_missing_locations(ast.Module(body=[client], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    metadata = []
    for stage, listener in enumerate(listeners[:2]):
        instance = namespace["Client"]()
        instance.stage_id = stage
        instance.replica_id = 0
        contact = (
            "127.0.0.2"
            if os.environ.get("NIXL_TEST_HOST") == "sender-auto"
            else listener["host"]
        )
        instance._resolve_contact_host = lambda contact=contact: contact
        instance.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                stage_connector_config={
                    "name": specs[stage].name,
                    "extra": specs[stage].extra,
                }
            )
        )
        sender = instance._build_payload_sender_info()
        assert sender == listener, (sender, listener)
        metadata.append(
            {"source_host": sender["host"], "source_port": sender["zmq_port"]}
        )
    return metadata


def worker(source, stage, config, pipe):
    _, _, _, cls = components(source)
    item = cls(config)
    incoming = {}
    try:
        assert item._agent.__class__.__module__.startswith("nixl"), type(item._agent)
        pipe.send(item.get_connection_info())
        while True:
            try:
                action, value = pipe.recv()
            except EOFError:
                break
            if action == "stop":
                break
            if action == "put":
                tensor = incoming.pop(value) + 1 if stage else torch.arange(4096)
                ok, _, _ = item.put(
                    str(stage),
                    str(stage + 1),
                    value,
                    {"tensor": tensor, "index": stage},
                )
                assert ok
                pipe.send(True)
            if action == "get":
                key, metadata = value
                response = item.get(str(stage - 1), str(stage), key, metadata)
                if response is not None:
                    payload = response[0]
                    assert payload["index"] == stage - 1
                    torch.testing.assert_close(
                        payload["tensor"],
                        torch.arange(4096) + stage - 1,
                        atol=0,
                        rtol=0,
                    )
                    if stage == 1:
                        incoming[key] = payload["tensor"]
                pipe.send(response is not None)
            if action == "pending":
                pipe.send(item.health()["pending_requests"])
            if action == "configure":
                item.update_sender_info(value["host"], value["zmq_port"])
                pipe.send(True)
            if action == "cleanup":
                item.cleanup(value)
                pipe.send(item.health()["pending_requests"])
    finally:
        item.close()
        pipe.close()


def available_ports():
    with socket.socket() as first, socket.socket() as second:
        for sock in (first, second):
            sock.bind(("0.0.0.0", 0))
        return first.getsockname()[1], second.getsockname()[1]


def result(pipe, timeout=90):
    assert pipe.poll(timeout), "Stage did not reply"
    return pipe.recv()


def request(pipe, action, value=None):
    pipe.send((action, value))
    return result(pipe)


def main(source, expect_missing):
    ports = available_ports()
    configs = send_config(source, *ports)
    ctx = multiprocessing.get_context("spawn")
    processes = []
    pipes = []
    try:
        for stage, cfg in enumerate(configs):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(source, stage, cfg, child))
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        startup_timeout = float(os.environ.get("NIXL_TEST_STARTUP_TIMEOUT_S", "90"))
        endpoints = [result(pipe, timeout=startup_timeout) for pipe in pipes]
        assert [entry["zmq_port"] for entry in endpoints[:2]] == list(ports), endpoints
        assert endpoints[0]["host"] == endpoints[1]["host"], endpoints
        if expect_missing:
            assert (configs[2]["sender_host"], configs[2]["sender_zmq_port"]) == (
                endpoints[1]["host"],
                endpoints[1]["zmq_port"],
            )
        print(
            "NIXL bind:",
            endpoints[:2],
            "sink fallback:",
            (configs[2]["sender_host"], configs[2]["sender_zmq_port"]),
            flush=True,
        )
        metadata = [
            {"source_host": ep["host"], "source_port": ep["zmq_port"]}
            for ep in endpoints[:2]
        ]
        if os.environ.get("NIXL_TEST_STAGE_ENDPOINTS") == "1":
            metadata = advertised_endpoints(source, ports, endpoints)
        modes = ["advertised", "missing"]
        if os.environ.get("NIXL_TEST_STALE_METADATA") == "1":
            modes.append("stale")
        modes.append("configured")
        for mode in modes:
            key = "relay-" + mode
            assert request(pipes[0], "put", key)
            assert request(pipes[1], "get", (key, metadata[0]))
            assert request(pipes[0], "pending") == 0
            assert request(pipes[1], "put", key)
            if mode == "configured":
                assert request(pipes[2], "configure", endpoints[1])
            sink_metadata = metadata[1] if mode == "advertised" else None
            if mode == "stale":
                sink_metadata = {**metadata[1], "source_host": " AUTO "}
            delivered = request(pipes[2], "get", (key, sink_metadata))
            assert delivered == (expect_missing or mode != "missing"), (mode, delivered)
            assert request(pipes[1], "pending") == int(not delivered)
            print(
                f"NIXL {mode}: {'exact payload; sender released' if delivered else 'no payload; sender retained'}",
                flush=True,
            )
            if not delivered:
                assert request(pipes[1], "cleanup", key) == 0
        for pipe in pipes:
            pipe.send(("stop", None))
        for process in processes:
            process.join(30)
            assert process.exitcode == 0, process.exitcode
    finally:
        for pipe in pipes:
            pipe.close()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(5)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] == "patched")
