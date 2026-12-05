"""Observe Mooncake buffer reclamation after legacy scheduler cancellation."""

import ast
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from mooncake_native_chunk_adapter import frames, load_adapter, make_request, wait_for
from mooncake_native_middle import receive, stage_workers
from mooncake_native_tcp import POOL_SIZE

TTL_SECONDS = 2.0


def release_request_resources(source, adapter, request_id):
    path = Path(source) / "vllm_omni/engine/stage_engine_core_proc.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "omni_release_request_resources"
    )
    scope = {"logger": logging.getLogger(__name__)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    core = SimpleNamespace(scheduler=SimpleNamespace(chunk_transfer_adapter=adapter))
    scope[method.name](core, [request_id])


def check_cancelled_publication(source, adapter):
    connector = adapter.connector
    request = make_request(0, "cancelled")
    adapter.save_async({"frames": frames(0)}, request)
    wait_for(
        lambda: adapter.put_req_chunk.get(request.external_req_id) == 1, "the first put"
    )
    key = connector._make_key("cancelled_0_0", "0", "1")
    with connector._local_buffers_lock:
        published = connector._local_buffers[key][-1]
    adapter.cleanup(request.request_id, request.external_req_id)
    release_request_resources(source, adapter, request.external_req_id)
    assert not adapter.has_active_sender(request.external_req_id)
    with connector._local_buffers_lock:
        assert key in connector._local_buffers
        assert connector.allocator.free_blocks != [(0, POOL_SIZE)]
    print(
        "CANCEL_RETAINED: request state retired, unconsumed publication still allocated",
        flush=True,
    )

    def reclaimed():
        with connector._local_buffers_lock:
            return (
                key not in connector._local_buffers
                and connector.allocator.free_blocks == [(0, POOL_SIZE)]
            )

    wait_for(reclaimed, "the listener's TTL reaper")
    elapsed = time.monotonic() - published
    assert elapsed >= TTL_SECONDS
    print(
        f"CANCEL_RECLAIMED: full pool after {elapsed:.3f}s (TTL {TTL_SECONDS:.1f}s)",
        flush=True,
    )


def worker(source, stage, pipe):
    adapter = load_adapter(
        source,
        stage,
        edge_count=1,
        buffer_ttl_seconds=TTL_SECONDS if stage == 0 else None,
    )
    connector = adapter.connector
    with pipe:
        try:
            info = connector.get_connection_info()
            pipe.send((info["can_put"], connector.sender_zmq_port, info["zmq_port"]))
            assert receive(pipe) == "begin"
            request = make_request(stage, "recovered")
            if stage == 0:
                check_cancelled_publication(source, adapter)
                adapter.save_async(
                    {"frames": frames(1)}, request, force_request_finished=True
                )
                wait_for(lambda: len(connector._local_buffers) == 1, "the recovery put")
                assert not adapter.collect_failed_send_request_ids()
            else:
                adapter.load_async(request)
                wait_for(
                    lambda: request.request_id in adapter._finished_load_reqs,
                    "the recovery receive",
                )
                payload = request.additional_information
                assert request.request_id in adapter.upstream_exhausted_requests
                assert bool(payload["meta"]["finished"])
                torch.testing.assert_close(
                    payload["codes"]["audio"], frames(1), rtol=0, atol=0
                )
                assert not adapter.collect_failed_receive_request_ids()
            pipe.send("recovery complete")
            assert receive(pipe) == "check reclamation"
            assert not connector._local_buffers
            assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
            pipe.send("reclaimed")
        finally:
            adapter.shutdown()
            adapter.recv_thread.join(6)
            adapter.save_thread.join(6)
            assert (
                not adapter.recv_thread.is_alive()
                and not adapter.save_thread.is_alive()
            )


def run(source):
    with stage_workers(source, worker, 2) as (sender, recipient):
        source_info, recipient_info = receive(sender), receive(recipient)
        assert (
            source_info[0]
            and not recipient_info[0]
            and source_info[2] == recipient_info[1]
        )
        for pipe in (sender, recipient):
            pipe.send("begin")
            assert receive(pipe) == "recovery complete"
        for pipe in (sender, recipient):
            pipe.send("check reclamation")
        assert all(receive(pipe) == "reclaimed" for pipe in (sender, recipient))
    print(
        "CANCEL_RECOVERY_PASSED: exact follow-up payload and fully reclaimed pools",
        flush=True,
    )


if __name__ == "__main__":
    os.environ["LOCAL_RANK"] = "0"
    os.environ["VLLM_OMNI_REPLICA_ID"] = "0"
    run(sys.argv[1])
