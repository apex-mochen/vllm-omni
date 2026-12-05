"""Verify that native TCP publications survive a TTL sweep during a pending write."""

import argparse
import multiprocessing
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import torch

from mooncake_native_middle import receive
from mooncake_native_tcp import HOST, POOL_SIZE, configure, load_connector

TTL_SECONDS = 2.0


class GatedEngine:
    """Pause one worker before calling the original, unmodified native SDK."""

    def __init__(self, engine):
        self.engine = engine
        self.entered = threading.Event()
        self.release = threading.Event()

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def batch_transfer_sync_write(self, *arguments):
        if not self.entered.is_set():
            self.entered.set()
            if not self.release.wait(25):
                raise TimeoutError("Test did not release the first sender worker")
        return self.engine.batch_transfer_sync_write(*arguments)


def payload(value):
    return {"tensor": torch.arange(32768, dtype=torch.int32) + value, "marker": value}


def publish(connector, key, value):
    ok, size, metadata = connector.put("0", "1", key, payload(value))
    assert ok and size == metadata["data_size"] and not metadata["is_fast_path"], key
    return metadata


def sender(source, port, pipe, verify_encode_buffer):
    module = load_connector(source)
    with (
        pipe,
        closing(
            configure(module, "sender", port, buffer_ttl_seconds=TTL_SECONDS)
        ) as connector,
    ):
        engine = GatedEngine(connector.engine)
        connector.engine = engine
        assert receive(pipe) == "receiver ready"
        first = publish(connector, "first", 10)
        if verify_encode_buffer:
            scratch = connector._encode_buffer
            assert len(scratch) >= first["data_size"]
        key = connector._make_key("first", "0", "1")
        with connector._local_buffers_lock:
            original = connector._local_buffers[key]
        free_before = connector.allocator.free_blocks.copy()
        swept = threading.Event()
        sweep = connector._cleanup_stale_buffers

        def observe_sweep():
            sweep()
            if (
                engine.entered.is_set()
                and time.monotonic() - original[-1] >= TTL_SECONDS
            ):
                swept.set()

        connector._cleanup_stale_buffers = observe_sweep
        pipe.send(first)
        try:
            assert engine.entered.wait(20), (
                "Sender worker did not enter the native write path"
            )
            assert swept.wait(20), "The listener did not finish an eligible TTL sweep"
            with connector._local_buffers_lock:
                assert connector._local_buffers[key] is original
                assert key in connector._in_flight_buffers
                assert connector.allocator.free_blocks == free_before
            print(
                "PENDING_WRITE_PINNED: eligible TTL sweep preserved the exact source allocation",
                flush=True,
            )
            if verify_encode_buffer:
                first_wire = original[2].to_bytes()
            second = publish(connector, "second", 20)
            if verify_encode_buffer:
                assert connector._encode_buffer is scratch
                assert original[2].to_bytes() == first_wire
                print(
                    "ENCODE_REUSE_PRESERVED: scratch reused with first pool copy intact",
                    flush=True,
                )
            pipe.send(second)
            assert receive(pipe) == "release sender"
        finally:
            engine.release.set()
        assert receive(pipe) == "both transfers verified"
        assert not connector._local_buffers
        assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
        pipe.send("sender reclaimed")


def get(connector, key, metadata, deadline_aware, seconds=25):
    if deadline_aware:
        return connector.get_with_deadline(
            "0", "1", key, metadata, deadline=time.monotonic() + seconds
        )
    return connector.get("0", "1", key, metadata)


def verify(result, expected, metadata):
    assert result is not None
    actual, size = result
    assert size == metadata["data_size"] and actual["marker"] == expected
    torch.testing.assert_close(
        actual["tensor"], payload(expected)["tensor"], rtol=0, atol=0
    )


def wait_for_ack(connector):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        with connector._state_lock:
            if not connector._pending_receives:
                assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
                return
        time.sleep(0.005)
    raise AssertionError("Late ACK did not reclaim the destination")


def run(source, deadline_aware, late_ack, verify_encode_buffer):
    ctx = multiprocessing.get_context("spawn")
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    parent, child = ctx.Pipe()
    worker = ctx.Process(
        target=sender, args=(source, port, child, verify_encode_buffer)
    )
    worker.start()
    child.close()
    try:
        module = load_connector(source)
        with (
            parent,
            closing(
                configure(module, "receiver", port, max_inflight_receives=1)
            ) as connector,
        ):
            parent.send("receiver ready")
            first = receive(parent)
            with ThreadPoolExecutor(max_workers=1) as executor:
                first_budget = 3 if late_ack else 25
                future = executor.submit(
                    get, connector, "first", first, deadline_aware, first_budget
                )
                try:
                    second = receive(parent)
                    if late_ack:
                        assert future.result(timeout=8) is None
                        key = connector._make_key("first", "0", "1")
                        with connector._state_lock:
                            assert key in connector._pending_receives
                            assert connector.allocator.free_blocks != [(0, POOL_SIZE)]
                        print(
                            "TIMED_OUT_DESTINATION_PINNED: late ACK is still pending",
                            flush=True,
                        )
                    else:
                        assert not future.done()
                    if deadline_aware:
                        free_before = connector.allocator.free_blocks.copy()
                        count_before = connector.health()["receive_capacity_rejections"]
                        assert get(connector, "second", second, deadline_aware) is None
                        assert (
                            connector.health()["receive_capacity_rejections"]
                            == count_before + 1
                        )
                        assert connector.allocator.free_blocks == free_before
                        print(
                            "CAPACITY_REJECTION_OBSERVED: counter incremented, second receive allocated nothing",
                            flush=True,
                        )
                finally:
                    parent.send("release sender")
                if late_ack:
                    wait_for_ack(connector)
                    print("LATE_ACK_RECLAIMED: destination pool restored", flush=True)
                else:
                    verify(future.result(timeout=20), 10, first)
            verify(get(connector, "second", second, deadline_aware), 20, second)
            assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
            parent.send("both transfers verified")
            assert receive(parent) == "sender reclaimed"
    finally:
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
    assert worker.exitcode == 0
    print(
        "ACTIVE_OWNERSHIP_PASSED: recovery payload verified and both pools reclaimed"
        if late_ack
        else "ACTIVE_OWNERSHIP_PASSED: two exact payloads and fully reclaimed pools",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--deadline-aware", action="store_true")
    parser.add_argument("--late-ack", action="store_true")
    parser.add_argument("--verify-encode-buffer", action="store_true")
    args = parser.parse_args()
    if args.late_ack and not args.deadline_aware:
        parser.error("--late-ack requires --deadline-aware")
    run(args.source, args.deadline_aware, args.late_ack, args.verify_encode_buffer)
