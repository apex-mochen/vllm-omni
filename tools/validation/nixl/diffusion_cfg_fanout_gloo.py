"""Check one-owner diffusion payload fan-out with a Linux Gloo group."""

import multiprocessing
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from diffusion_cfg_port_collision import definition, load
from torch import distributed as dist


def run(rank, rendezvous, checkout):
    method = definition(
        checkout
        / "vllm_omni/distributed/omni_connectors/model_runner/omni_connector_payload_transport.py",
        "_broadcast_tp_payload_packet",
        "_OmniConnectorPayloadTransportMixin",
    )
    broadcast = load(method, {})
    print(f"CFG_GLOO_START rank={rank}", flush=True)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=75),
    )
    try:

        def broadcast_object(value, src):
            objects = [value]
            dist.broadcast_object_list(objects, src=src)
            return objects[0]

        def broadcast_tensor_dict(value, src):
            tensor = (
                value["condition"]
                if rank == src
                else torch.empty(12, dtype=torch.int32)
            )
            dist.broadcast(tensor, src=src)
            return {"condition": tensor}

        cfg = SimpleNamespace(
            rank_in_group=rank,
            broadcast_object=broadcast_object,
            broadcast_tensor_dict=broadcast_tensor_dict,
        )
        runner = SimpleNamespace(_stage_payload_broadcast_groups=lambda: (cfg,))
        expected = torch.arange(12, dtype=torch.int32) + 19
        received = broadcast(
            runner, {"condition": expected} if rank == 0 else None, tensor_payload=True
        )
        torch.testing.assert_close(received["condition"], expected, rtol=0, atol=0)
        print(f"CFG_GLOO_PASS rank={rank} exact values", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    checkout = Path(sys.argv[1]).resolve()
    ctx = multiprocessing.get_context("fork")
    with TemporaryDirectory(prefix="cfg-fanout-") as directory:
        init = (Path(directory) / "rendezvous").as_uri()
        workers = [
            ctx.Process(target=run, args=(rank, init, checkout)) for rank in range(2)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(100)
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
        assert [worker.exitcode for worker in workers] == [0, 0]
