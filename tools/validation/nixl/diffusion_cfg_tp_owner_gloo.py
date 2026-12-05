"""Compare production diffusion payload ownership on a TP=2, CFG=2 CPU grid."""

import __future__

import argparse
import ast
import multiprocessing
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import torch
from diffusion_cfg_port_collision import definition, load
from torch import distributed as dist


def group_adapter(rank, members, group):
    def broadcast_object(value, src):
        packet = [value]
        dist.broadcast_object_list(packet, src=members[src], group=group)
        return packet[0]

    def broadcast_tensor_dict(value, src):
        tensor = (
            value["latents"]
            if rank == members[src]
            else torch.empty(64, dtype=torch.int32)
        )
        dist.broadcast(tensor, src=members[src], group=group)
        return {"latents": tensor}

    return SimpleNamespace(
        rank_in_group=members.index(rank),
        world_size=len(members),
        broadcast_object=broadcast_object,
        broadcast_tensor_dict=broadcast_tensor_dict,
    )


def production_runner(source, groups):
    omni = source / "vllm_omni"
    transport = (
        omni
        / "distributed/omni_connectors/model_runner/omni_connector_payload_transport.py"
    )
    runtime = (
        omni / "distributed/omni_connectors/model_runner/omni_connector_runtime.py"
    )
    stage_payload = omni / "diffusion/worker/stage_payload.py"

    parallel_name = "vllm_omni.diffusion.distributed.parallel_state"
    parallel = ModuleType(parallel_name)
    parallel.get_fs_group = parallel.get_hsdp_replicate_group = (
        parallel.get_sp_group
    ) = lambda: None
    parallel.get_cfg_group = lambda: groups["cfg"]
    sys.modules[parallel_name] = parallel

    class Base:
        def _get_local_tp_group(self):
            return groups["tp"]

    transport_owner = "_OmniConnectorPayloadTransportMixin"
    for method in ("_stage_payload_broadcast_groups", "_broadcast_tp_payload_packet"):
        setattr(Base, method, load(definition(transport, method, transport_owner), {}))
    Base.is_data_transfer_rank = load(
        definition(runtime, "is_data_transfer_rank", "_OmniConnectorRuntimeMixin"), {}
    )
    # Compile the pinned production method inside a class for zero-argument super().
    body = ast.parse("class Runner(Base): pass").body[0]
    body.body = [
        definition(
            stage_payload,
            "_stage_payload_broadcast_groups",
            "DiffusionStagePayloadMixin",
        )
    ]
    namespace = {"Base": Base}
    exec(
        compile(
            ast.Module(body=[body], type_ignores=[]),
            "<pinned diffusion stage method>",
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return namespace["Runner"]()


def worker(source, variant, rank, rendezvous):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=90),
    )
    try:
        groups = {}
        for axis, members in (
            ("tp", (0, 1)),
            ("tp", (2, 3)),
            ("cfg", (0, 2)),
            ("cfg", (1, 3)),
        ):
            backend_group = dist.new_group(list(members), timeout=timedelta(seconds=90))
            if rank in members:
                groups[axis] = group_adapter(rank, members, backend_group)
        runner = production_runner(source, groups)
        expected_owner = 0 if variant == "fixed" else rank // 2 * 2
        elected = runner.is_data_transfer_rank()
        assert elected == (rank == expected_owner)
        expected = torch.arange(64, dtype=torch.int32) + expected_owner
        packet = runner._broadcast_tp_payload_packet(
            {"latents": expected} if elected else None, tensor_payload=True
        )
        torch.testing.assert_close(packet["latents"], expected, rtol=0, atol=0)
        assert runner._broadcast_tp_payload_packet(None, tensor_payload=True) is None
        print(
            f"CFG_TP_OWNER_PASS {variant} rank={rank} elected={elected} received_from={expected_owner}",
            flush=True,
        )
    finally:
        dist.destroy_process_group()


def main(source, variant):
    ctx = multiprocessing.get_context("fork")
    with TemporaryDirectory(prefix="cfg-tp-owner-") as directory:
        rendezvous = (Path(directory) / "store").as_uri()
        workers = [
            ctx.Process(target=worker, args=(source, variant, rank, rendezvous))
            for rank in range(4)
        ]
        for process in workers:
            process.start()
        for process in workers:
            process.join(100)
            if process.is_alive():
                process.terminate()
                process.join(5)
        assert [process.exitcode for process in workers] == [0] * 4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("variant", choices=("base", "fixed"))
    args = parser.parse_args()
    main(args.source.resolve(), args.variant)
