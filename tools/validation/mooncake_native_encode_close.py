"""Replay an encode racing with close on a native Mooncake TCP sender."""

import argparse
import multiprocessing
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event, current_thread
from unittest.mock import patch


from mooncake_native_pool_pressure import payload, put, read, wait_for
from mooncake_native_tcp import HOST, POOL_SIZE, configure, load_connector


def close_during_encode(connector):
    entered = Event()
    resume = Event()
    closing_at_lock = Event()
    original_lock = connector._put_lock
    serde_type = type(connector._serde)
    serialize_into = serde_type.serialize_into

    class ObservedLock:
        def __enter__(self):
            if current_thread().name.startswith("close"):
                closing_at_lock.set()
            return original_lock.__enter__()

        def __exit__(self, *exc):
            return original_lock.__exit__(*exc)

    def pause_after_encode(serde, value, scratch):
        size = serialize_into(serde, value, scratch)
        assert scratch is connector._encode_buffer and len(scratch) >= size
        entered.set()
        assert resume.wait(30), "Close probe did not release the encoder"
        return size

    connector._put_lock = ObservedLock()
    with (
        patch.object(serde_type, "serialize_into", pause_after_encode),
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="put") as sender,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="close") as closer,
    ):
        pending = sender.submit(put, connector, "reused", 7)
        try:
            assert entered.wait(30), "The encoder did not reach the gate"
            close = closer.submit(connector.close)
            assert closing_at_lock.wait(15), "Close did not reach the put lock"
            assert not close.done() and not connector._closed
            assert connector._encode_buffer and connector.pool is not None
        finally:
            resume.set()
        pending.result(timeout=30)
        close.result(timeout=30)

    assert connector._closed and connector.pool is None and not connector._encode_buffer
    assert not connector._local_buffers and not connector._in_flight_buffers
    assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
    try:
        connector.put("0", "1", "after-close", payload(11))
    except RuntimeError as exc:
        assert "connector is closed" in str(exc).lower()
    else:
        raise AssertionError("Put after close was accepted")
    print(
        "ENCODE_CLOSE_PASS: close waited for encoding and reclaimed the sender pool",
        flush=True,
    )


def send(source, port, pipe):
    module = load_connector(source)
    with pipe:
        with closing(configure(module, "sender", port)) as connector:
            close_during_encode(connector)
        with closing(configure(module, "sender", port)) as replacement:
            pipe.send("replacement ready")
            wait_for(pipe, "old key absent")
            pipe.send(put(replacement, "reused", 19))
            wait_for(pipe, "replacement received")
            assert not replacement._local_buffers
            assert replacement.allocator.free_blocks == [(0, POOL_SIZE)]
            pipe.send("replacement reclaimed")


def main(source):
    module = load_connector(source)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    receiver, sender = ctx.Pipe()
    process = ctx.Process(target=send, args=(source, port, sender))
    process.start()
    sender.close()
    try:
        with receiver:
            assert receiver.poll(120) and receiver.recv() == "replacement ready"
            with closing(configure(module, "receiver", port)) as connector:
                assert connector.get("0", "1", "reused") is None
                receiver.send("old key absent")
                assert receiver.poll(45)
                metadata = receiver.recv()
                read(connector, "reused", 19, metadata["data_size"], metadata)
                receiver.send("replacement received")
                wait_for(receiver, "replacement reclaimed")
    finally:
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join(5)
    assert process.exitcode == 0, process.exitcode
    print(
        "ENCODE_RESTART_PASS: old key absent, new tensor exact, both pools reclaimed",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    main(parser.parse_args().source)
