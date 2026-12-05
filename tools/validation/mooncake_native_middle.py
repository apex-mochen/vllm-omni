"""Exercise the #9479 Mooncake middle-stage connector with three native peers."""

import argparse
import ast
import importlib
import multiprocessing
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from mooncake_native_tcp import HOST, POOL_SIZE, load_connector

KEYS = ("metadata", "key-lookup")
BASE_PORTS = (26500, 26600)
CONNECTOR_PACKAGE = "vllm_omni.distributed.omni_connectors"


def load_stage_spec(source, stage, *, edge_count=2):
    module = load_connector(source)
    config = importlib.import_module(f"{CONNECTOR_PACKAGE}.utils.config")
    init = importlib.import_module(f"{CONNECTOR_PACKAGE}.utils.initialization")
    package = importlib.import_module(CONNECTOR_PACKAGE)
    package.get_stage_connector_config = init.get_stage_connector_config
    path = Path(source) / "vllm_omni/engine/stage_init_utils.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    method = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_stage_connector_spec"
    )
    scope = {
        "Any": Any,
        "TRANSFER_ENGINE_CONNECTOR_NAMES": config.TRANSFER_ENGINE_CONNECTOR_NAMES,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)

    edges = config.OmniTransferConfig(
        connectors={
            (str(index), str(index + 1)): config.ConnectorSpec(
                "MooncakeTransferEngineConnector",
                {
                    "host": HOST,
                    "zmq_port": port,
                    "protocol": "tcp",
                    "memory_pool_device": "cpu",
                    "memory_pool_size": POOL_SIZE,
                    "buffer_ttl_seconds": 180,
                },
            )
            for index, port in enumerate(BASE_PORTS[:edge_count])
        }
    )
    spec = config.ConnectorSpec(**scope["get_stage_connector_spec"](edges, stage, True))
    return module, init, spec


def setup(source, stage):
    module, init, spec = load_stage_spec(source, stage)
    resolved = init.resolve_connector_spec(
        spec, stage_id=stage, role=spec.extra["role"]
    )
    with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
        return module.MooncakeTransferEngineConnector(resolved.extra)


def receive(pipe):
    assert pipe.poll(90), "Peer did not report within 90 seconds"
    return pipe.recv()


def stage_payload(index, hops):
    return {
        "tensor": torch.arange(32 * (index + 1), dtype=torch.int32)[::2]
        + index * 100
        + hops,
        "hops": hops,
    }


def stage_main(source, stage, pipe):
    with pipe, closing(setup(source, stage)) as connector:
        info = connector.get_connection_info()
        pipe.send((info["can_put"], connector.sender_zmq_port, info["zmq_port"]))
        incoming = receive(pipe)
        outgoing = {}
        for index, key in enumerate(KEYS):
            if stage:
                metadata = incoming[key] if index == 0 else None
                result = connector.get(str(stage - 1), str(stage), key, metadata)
                assert result is not None, (stage, key)
                data, size = result
                expected = stage_payload(index, stage - 1)
                assert size == incoming[key]["data_size"]
                assert data["hops"] == expected["hops"]
                torch.testing.assert_close(
                    data["tensor"], expected["tensor"], rtol=0, atol=0
                )
            else:
                data = stage_payload(index, 0)
            if stage < 2:
                if stage == 1:
                    data = {"tensor": data["tensor"] + 1, "hops": data["hops"] + 1}
                ok, size, metadata = connector.put(
                    str(stage), str(stage + 1), key, data
                )
                assert (
                    ok
                    and size == metadata["data_size"]
                    and not metadata["is_fast_path"]
                ), (stage, key)
                outgoing[key] = metadata
        pipe.send(outgoing)
        assert receive(pipe) == "check reclamation"
        assert not connector._local_buffers, (stage, connector._local_buffers)
        assert connector.allocator.free_blocks == [(0, POOL_SIZE)], stage
        pipe.send("reclaimed")


@contextmanager
def stage_workers(source, worker_target, stage_count):
    ctx = multiprocessing.get_context("spawn")
    pipes, workers = [], []
    try:
        for stage in range(stage_count):
            parent, child = ctx.Pipe()
            worker = ctx.Process(target=worker_target, args=(source, stage, child))
            worker.start()
            child.close()
            pipes.append(parent)
            workers.append(worker)
        yield pipes
    finally:
        for pipe in pipes:
            pipe.close()
        for worker in workers:
            worker.join(10)
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
    assert all(worker.exitcode == 0 for worker in workers)


def replay(source, worker_target=stage_main):
    with stage_workers(source, worker_target, 3) as pipes:
        source_info, middle_info, sink_info = map(receive, pipes)
        assert source_info[0] and middle_info[0] and not sink_info[0]
        assert source_info[2] == middle_info[1]
        assert middle_info[2] == sink_info[1] and middle_info[2] != middle_info[1]
        print(
            f"PORTS source={source_info[2]} middle_in={middle_info[1]} middle_out={middle_info[2]} sink_in={sink_info[1]}",
            flush=True,
        )

        incoming = None
        for pipe in pipes:
            pipe.send(incoming)
            incoming = receive(pipe)
        for pipe in pipes:
            pipe.send("check reclamation")
        assert all(receive(pipe) == "reclaimed" for pipe in pipes)
    print(
        "MIDDLE_RELAY_PASSED: four exact transfers, three fully reclaimed pools",
        flush=True,
    )


def baseline(source):
    with closing(setup(source, 1)) as middle:
        assert not middle.can_put
        assert middle.put("1", "2", KEYS[0], stage_payload(0, 1)) == (False, 0, None)
        assert middle.allocator.free_blocks == [(0, POOL_SIZE)]
    print("BASELINE_REJECTED: a receiver-only middle cannot publish", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    (baseline if args.baseline else replay)(args.source)
