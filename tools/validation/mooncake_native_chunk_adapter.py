"""Replay a two-chunk stream through the legacy Mooncake scheduler adapters."""

import importlib
import logging
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from mooncake_native_middle import (
    CONNECTOR_PACKAGE,
    KEYS,
    load_stage_spec,
    receive,
    replay,
)
from mooncake_native_tcp import POOL_SIZE


def module(name, **attributes):
    result = ModuleType(name)
    vars(result).update(attributes)
    sys.modules[name] = result
    return result


def load_adapter(source, stage, *, edge_count=2, buffer_ttl_seconds=None):
    native, _, spec = load_stage_spec(source, stage, edge_count=edge_count)
    top = Path(source).resolve() / "vllm_omni"
    # Isolate model-worker imports. All adapter, queue, routing, factory,
    # Mooncake, serialization, and pool code exercised below is production code.
    module("vllm.v1", __path__=[])
    module("vllm.v1.metrics", __path__=[])
    module("vllm.v1.metrics.stats", PrefillStats=SimpleNamespace)
    module("vllm.v1.request", Request=SimpleNamespace, RequestStatus=SimpleNamespace)
    module("vllm.v1.utils", ConstantList=tuple)
    module("vllm.logger", init_logger=logging.getLogger)
    module("vllm.distributed", __path__=[])
    module(
        "vllm.distributed.parallel_state",
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
    )
    module("vllm_omni.metrics", OrchestratorAggregator=SimpleNamespace)
    module("vllm_omni.core", __path__=[str(top / "core")])
    module("vllm_omni.core.sched", __path__=[str(top / "core/sched")])
    module(
        f"{CONNECTOR_PACKAGE}.connectors.shm_connector",
        SharedMemoryConnector=type("UnusedSharedMemoryConnector", (), {}),
    )
    adapter_module = importlib.import_module(
        f"{CONNECTOR_PACKAGE}.transfer_adapter.chunk_transfer_adapter"
    )
    if buffer_ttl_seconds is not None:
        spec.extra["buffer_ttl_seconds"] = buffer_ttl_seconds
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            stage_id=stage,
            worker_type="generation",
            stage_connector_config={"name": spec.name, "extra": spec.extra},
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
    )
    with patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor):
        adapter = adapter_module.OmniChunkTransferAdapter(config)
    assert isinstance(adapter.connector, native.MooncakeTransferEngineConnector)
    assert adapter.recv_thread.is_alive() and adapter.save_thread.is_alive()
    adapter.custom_process_next_stage_input_func = process_payload
    return adapter


def process_payload(*, transfer_manager, multimodal_output, request, is_finished):
    from vllm_omni.data_entry_keys import CodesStruct, OmniPayloadStruct

    return OmniPayloadStruct(codes=CodesStruct(audio=multimodal_output["frames"]))


def make_request(stage, external_id):
    return SimpleNamespace(
        request_id=f"stage-{stage}-{external_id}",
        external_req_id=external_id,
        is_finished=lambda: False,
        resumable=False,
        prompt_token_ids=[],
        _all_token_ids=[],
        _output_token_ids=[],
    )


def wait_for(condition, label):
    deadline = time.monotonic() + 35
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError(f"Timed out waiting for {label}")


def frames(index):
    return torch.arange(12, dtype=torch.int32).reshape(3, 4) + index * 20


def adapter_worker(source, stage, pipe):
    adapter = load_adapter(source, stage)
    connector = adapter.connector
    with pipe:
        try:
            info = connector.get_connection_info()
            pipe.send((info["can_put"], connector.sender_zmq_port, info["zmq_port"]))
            incoming = receive(pipe)
            request = make_request(stage, "stream")
            for index in range(len(KEYS)):
                terminal = index == len(KEYS) - 1
                if stage:
                    request.payload_sender_info = incoming if index == 0 else None
                    adapter.load_async(request)
                    wait_for(
                        lambda: request.request_id in adapter._finished_load_reqs,
                        f"stage {stage} chunk {index}",
                    )
                    payload = request.additional_information
                    value = payload["codes"]["audio"]
                    assert adapter.get_req_chunk[request.request_id] == index + 1
                    assert (
                        request.request_id in adapter.upstream_exhausted_requests
                    ) is terminal
                    if terminal:
                        assert bool(payload["meta"]["finished"])
                    torch.testing.assert_close(
                        value, frames(index) + (stage - 1), rtol=0, atol=0
                    )
                    with adapter._receiver_state_lock:
                        adapter._finished_load_reqs.discard(request.request_id)
                else:
                    value = frames(index)
                if stage < 2:
                    adapter.save_async(
                        {"frames": value + (1 if stage else 0)},
                        request,
                        force_request_finished=terminal,
                        confirmed_num_computed_tokens=index + 1,
                    )
            if stage < 2:
                # Downstream waits for this announcement while both queued
                # publications are sent by the adapter's real worker thread.
                wait_for(
                    lambda: len(connector._local_buffers) == len(KEYS),
                    f"stage {stage} sends",
                )
                assert not adapter.collect_failed_send_request_ids()
            pipe.send({"host": info["host"], "zmq_port": info["zmq_port"]})
            assert receive(pipe) == "check reclamation"
            assert not connector._local_buffers
            assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
            assert not adapter.collect_failed_receive_request_ids()
            print(
                f"ADAPTER_STAGE_PASSED stage={stage} terminal={stage > 0}", flush=True
            )
            pipe.send("reclaimed")
        finally:
            adapter.shutdown()
            adapter.recv_thread.join(6)
            adapter.save_thread.join(6)
            assert (
                not adapter.recv_thread.is_alive()
                and not adapter.save_thread.is_alive()
            )


if __name__ == "__main__":
    os.environ["LOCAL_RANK"] = "0"
    os.environ["VLLM_OMNI_REPLICA_ID"] = "0"
    replay(sys.argv[1], adapter_worker)
