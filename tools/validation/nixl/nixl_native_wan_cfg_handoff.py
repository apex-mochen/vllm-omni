"""Replay the Wan denoise-to-decode handoff with an explicitly scoped CFG owner."""

import argparse
import multiprocessing
import time
from contextlib import closing
from datetime import timedelta
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch
from diffusion_cfg_port_collision import definition, load, rank_and_port
from nixl_native_relay import available_ports, components, result, runtime_logger
from torch import distributed as dist

HANDLE = "_stage_payload_transfer"
REQUEST = "synthetic-wan-cfg"
LATENTS = torch.arange(120, dtype=torch.bfloat16).reshape(1, 2, 3, 4, 5)


def methods(root, is_sender):
    omni = root / "vllm_omni"
    transport = (
        omni
        / "distributed/omni_connectors/model_runner/omni_connector_payload_transport.py"
    )
    worker = omni / "diffusion/worker/stage_payload.py"
    transport_owner = "_OmniConnectorPayloadTransportMixin"
    worker_owner = "DiffusionStagePayloadMixin"
    scope = {
        "logger": runtime_logger(__name__),
        "OmniDiffusionRequest": SimpleNamespace(
            is_dummy_run_request_id=lambda _: False
        ),
        "time": time,
        "torch": torch,
    }
    methods = {
        name: load(definition(transport, name, transport_owner), scope)
        for name in (
            "_broadcast_tp_payload_packet",
            "_stage_payload_recv_spec",
            "recv_stage_payload",
        )
    }
    methods["_stage_payload_recv_spec"] = methods["_stage_payload_recv_spec"].__func__
    load(definition(worker, "_to_device"), scope)
    key = "_maybe_send_stage_payload" if is_sender else "_maybe_recv_stage_payload"
    methods[key] = load(definition(worker, key, worker_owner), scope)
    return methods


def runner(source, is_sender, groups, owner, connector):
    stage = 1 if is_sender else 2
    instance = SimpleNamespace(
        _STAGE_PAYLOAD_HANDLE_KEY=HANDLE,
        _stage_payload_broadcast_groups=lambda: groups,
        is_data_transfer_rank=lambda: owner,
        _stage_payload_connector=lambda: connector,
        _target_device=None,
        device=torch.device("cpu"),
        _kv_transfer_manager=SimpleNamespace(
            send_stages=("1", "2"), recv_stages=("1", "2")
        ),
        od_config=SimpleNamespace(
            stage_id=stage,
            stage_output_payload_keys=("latents",),
            stage_input_payload_keys=("latents",),
            stage_input_optional_payload_keys=(),
        ),
    )
    for name, method in methods(source, is_sender).items():
        setattr(
            instance,
            name,
            method
            if name == "_stage_payload_recv_spec"
            else MethodType(method, instance),
        )
    return instance


def denoise(source, rank, rendezvous, port, pipe):
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:

        def broadcast_object(value, src):
            packet = [value]
            dist.broadcast_object_list(packet, src=src)
            return packet[0]

        cfg_group = SimpleNamespace(
            rank_in_group=rank, broadcast_object=broadcast_object
        )
        elected, resolved = rank_and_port(source, rank, port - 101, cfg_control=True)
        assert elected == (rank == 0) and resolved == port
        connector = None
        try:
            if elected:
                _, _, _, cls = components(source)
                connector = cls(
                    {
                        "host": "127.0.0.1",
                        "zmq_port": port,
                        "role": "sender",
                        "from_stage": 1,
                        "stage_id": 1,
                        "num_threads": 0,
                    }
                )
                assert type(connector._agent).__module__.startswith("nixl")
            stage = runner(source, True, (cfg_group,), elected, connector)
            output = SimpleNamespace(custom_output={"latents": LATENTS.clone()})
            stage._maybe_send_stage_payload(
                [SimpleNamespace(request_id=REQUEST)], [output]
            )
            assert set(output.custom_output) == {HANDLE}
            pipe.send((elected, output.custom_output[HANDLE]))
            if connector is not None:
                action = result(pipe, timeout=120)
                if action == "retained":
                    key = output.custom_output[HANDLE]["key"]
                    connector.cleanup(key)
                    with connector._state_lock:
                        assert len(connector._pending[key].claims) == 1
                        assert connector._registered_descs
                    pipe.send("source retained")
                    action = result(pipe, timeout=90)
                assert action == "read"
                assert not connector._pending and not connector._registered_descs
                pipe.send("reclaimed")
        finally:
            if connector is not None:
                connector.close()
    finally:
        dist.destroy_process_group()
        pipe.close()


def verify_timeout(connector, decoder, request, sender):
    allow_completion = Event()
    check_xfer_state = connector._agent.check_xfer_state

    def hold_completion(handle):
        if not allow_completion.is_set():
            return "PROC"
        return check_xfer_state(handle)

    with patch.object(connector._agent, "check_xfer_state", hold_completion):
        try:
            try:
                decoder._maybe_recv_stage_payload(request)
            except RuntimeError as error:
                assert "missing keys: ['latents']" in str(error), error
            else:
                raise AssertionError(
                    "Decoder returned a payload before READ completion"
                )
            with connector._state_lock:
                (transfer,) = connector._deferred_transfers
                assert transfer.handles and transfer.registrations and transfer.tensors
            sender.send("retained")
            assert result(sender) == "source retained"
            connector.close()
            assert connector._closing and not connector._closed
            assert connector._close_thread is not None
            print(
                "WAN_CFG_NIXL_TIMEOUT_RETAINED local registration and source claim",
                flush=True,
            )
        finally:
            allow_completion.set()
        connector._close_thread.join(60)
        assert not connector._close_thread.is_alive()
        assert connector._closed and connector._zmq_ctx is None
        assert not connector._deferred_transfers and not connector._abandoned_queries


def replay(source, directory, receive_timeout, check_timeout_cleanup):
    port, _ = available_ports()
    ctx = multiprocessing.get_context("fork")
    pipes, workers = [], []
    try:
        for rank in range(2):
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=denoise,
                args=(source, rank, (directory / "store").as_uri(), port, child),
            )
            process.start()
            child.close()
            pipes.append(parent)
            workers.append(process)
        leader, follower = (result(pipe, timeout=140) for pipe in pipes)
        assert leader[0] and not follower[0] and leader[1] == follower[1]
        handle = leader[1]
        assert handle["payload_keys"] == ["latents"] and (
            handle["from_stage"],
            handle["to_stage"],
        ) == ("1", "2")
        _, _, _, cls = components(source)
        with closing(
            cls(
                {
                    "role": "receiver",
                    "sender_host": "127.0.0.1",
                    "sender_zmq_port": port,
                    "stage_id": 2,
                    "from_stage": 1,
                    "num_threads": 0,
                }
            )
        ) as connector:
            assert type(connector._agent).__module__.startswith("nixl")
            decoder = runner(source, False, (), True, connector)
            if receive_timeout is not None:
                decoder.recv_stage_payload = partial(
                    decoder.recv_stage_payload, retry_seconds=receive_timeout
                )
            request = SimpleNamespace(request_id=REQUEST, prompt={HANDLE: handle})
            if check_timeout_cleanup:
                verify_timeout(connector, decoder, request, pipes[0])
            else:
                decoder._maybe_recv_stage_payload(request)
                torch.testing.assert_close(
                    request.prompt["additional_information"]["latents"],
                    LATENTS,
                    rtol=0,
                    atol=0,
                )
            pipes[0].send("read")
            assert result(pipes[0]) == "reclaimed"
        if check_timeout_cleanup:
            print(
                "WAN_CFG_NIXL_TIMEOUT_DRAINED receiver closed and late ACK reclaimed source",
                flush=True,
            )
        else:
            print(
                "WAN_CFG_NIXL_PASS one sender, identical handles, exact BF16 latents and ACK reclaimed",
                flush=True,
            )
    finally:
        for pipe in pipes:
            pipe.close()
        for process in workers:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join(5)
    assert all(process.exitcode == 0 for process in workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--receive-timeout",
        type=float,
        help="Override the adapter's receive budget in a slow VM.",
    )
    parser.add_argument("--check-timeout-cleanup", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="wan-cfg-") as directory:
        replay(
            args.source.resolve(),
            Path(directory),
            args.receive_timeout,
            args.check_timeout_cleanup,
        )
