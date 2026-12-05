"""Replay the upstream ordinary-payload rank election and bind decision."""

import __future__
import argparse
import ast
import multiprocessing
import socket
import sys
from contextlib import suppress
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import zmq


def definition(path, name, owner=None):
    body = ast.parse(path.read_bytes()).body
    if owner is not None:
        body = next(
            node.body
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == owner
        )
    return next(
        node for node in body if isinstance(node, ast.FunctionDef) and node.name == name
    )


def load(node, scope):
    tree = ast.Module(body=[node], type_ignores=[])
    exec(
        compile(
            tree,
            "<pinned upstream method>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    return scope[node.name]


def rank_and_port(source, rank, base_port, cfg_control):
    omni = source / "vllm_omni"
    connector = omni / "distributed/omni_connectors"
    parallel_name = "vllm_omni.diffusion.distributed.parallel_state"
    parallel = ModuleType(parallel_name)
    parallel.get_fs_group = parallel.get_hsdp_replicate_group = lambda: None
    parallel.get_sp_group = lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    cfg_group = SimpleNamespace(world_size=2, rank_in_group=rank)
    sys.modules[parallel_name] = parallel

    class Base:
        def _get_local_tp_group(self):
            return SimpleNamespace(world_size=1, rank_in_group=0)

    Base._stage_payload_broadcast_groups = load(
        definition(
            connector / "model_runner/omni_connector_payload_transport.py",
            "_stage_payload_broadcast_groups",
            "_OmniConnectorPayloadTransportMixin",
        ),
        {"Any": Any},
    )
    runtime_path = connector / "model_runner/omni_connector_runtime.py"
    Base.is_data_transfer_rank = load(
        definition(runtime_path, "is_data_transfer_rank", "_OmniConnectorRuntimeMixin"),
        {"Any": Any},
    )
    method = definition(
        omni / "diffusion/worker/stage_payload.py",
        "_stage_payload_broadcast_groups",
        "DiffusionStagePayloadMixin",
    )
    # Compile inside a class so the original zero-argument super() keeps working.
    cls = ast.parse("class Runner(Base): pass").body[0]
    cls.body = [method]
    scope = {"Base": Base, "Any": Any}
    exec(
        compile(
            ast.Module(body=[cls], type_ignores=[]),
            "<pinned diffusion method>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        scope,
    )
    runner = scope["Runner"]()
    rank_helper = load(
        definition(connector / "utils/kv_utils.py", "get_local_tp_rank"),
        {"get_tensor_model_parallel_rank": lambda: 0},
    )
    runner._local_rank = rank_helper()
    groups = runner._stage_payload_broadcast_groups
    assert groups() == ()
    if cfg_control:
        runner._stage_payload_broadcast_groups = lambda: (*groups(), cfg_group)

    init_path = connector / "utils/initialization.py"
    init = ast.parse(init_path.read_bytes()).body
    constants = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in init
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.endswith(("_PORT_OFFSET", "_PORT_STRIDE"))
    }
    compute = load(definition(init_path, "compute_connector_zmq_port"), constants)
    kv_port = load(
        definition(connector / "utils/kv_utils.py", "kv_zmq_port"),
        {"compute_connector_zmq_port": compute},
    )
    return runner.is_data_transfer_rank(), kv_port(
        base_port, 1, runner._local_rank, replica_id=0
    )


def worker(source, rank, base_port, cfg_control, pipe):
    leader, port = rank_and_port(source, rank, base_port, cfg_control)
    with pipe, zmq.Context() as context, context.socket(zmq.ROUTER) as endpoint:
        if not leader:
            pipe.send((leader, port, "skipped"))
        else:
            try:
                endpoint.bind(f"tcp://127.0.0.1:{port}")
            except zmq.ZMQError as error:
                assert error.errno == zmq.EADDRINUSE, error
                pipe.send((leader, port, "EADDRINUSE"))
            else:
                pipe.send((leader, port, "bound"))
        assert pipe.poll(20) and pipe.recv() == "stop"


def run(source, cfg_control):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        expected_port = sock.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    entries = []
    try:
        for rank in range(2):
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=worker,
                args=(source, rank, expected_port - 101, cfg_control, child),
            )
            process.start()
            child.close()
            entries.append((parent, process))
            assert parent.poll(15), f"rank {rank} did not return a bind result"
            actual = parent.recv()
            expected = (
                (True, expected_port, "bound")
                if rank == 0
                else (
                    not cfg_control,
                    expected_port,
                    "skipped" if cfg_control else "EADDRINUSE",
                )
            )
            assert actual == expected, (rank, actual, expected)
            print(
                f"cfg_control={cfg_control} rank={rank} leader={actual[0]} port={actual[1]} result={actual[2]}"
            )
    finally:
        for parent, process in entries:
            if process.is_alive():
                with suppress(BrokenPipeError, EOFError):
                    parent.send("stop")
            parent.close()
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)
    assert all(process.exitcode == 0 for _, process in entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    run(args.source, False)
    run(args.source, True)
