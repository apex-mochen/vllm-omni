"""Verify publication ownership and retry under native Mooncake TCP pool pressure."""

import hashlib
import json
import multiprocessing
import socket
import sys
from contextlib import closing
from pathlib import Path

import torch

from mooncake_native_tcp import HOST, POOL_SIZE, configure, load_connector


def payload(marker):
    count = 3 * 1024 * 1024 // 4
    return {"marker": marker, "tensor": torch.arange(count, dtype=torch.int32) + marker}


def put(connector, key, marker):
    ok, size, metadata = connector.put("0", "1", key, payload(marker))
    assert ok and size == metadata["data_size"]
    assert not metadata["is_fast_path"]
    return metadata


def pending_keys(connector):
    with connector._local_buffers_lock:
        return set(connector._local_buffers)


def wait_for(pipe, expected):
    assert pipe.poll(45) and pipe.recv() == expected, expected


def send(source, port, pipe):
    module = load_connector(source)
    with pipe, closing(configure(module, "sender", port)) as connector:
        first = put(connector, "first", 10)
        second = put(connector, "second", 20)
        first_key = connector._make_key("first", "0", "1")
        second_key = connector._make_key("second", "0", "1")
        original_free = list(connector.allocator.free_blocks)
        with connector._local_buffers_lock:
            original_second = connector._local_buffers[second_key]

        # Each payload fits an empty pool. Neither fits the remaining capacity
        # while two previously advertised payloads still own their allocations.
        for key, marker in (("retry", 30), ("second", 99)):
            assert connector.put("0", "1", key, payload(marker)) == (False, 0, None)
            assert connector.allocator.free_blocks == original_free
            assert pending_keys(connector) == {first_key, second_key}
            with connector._local_buffers_lock:
                assert connector._local_buffers[second_key] is original_second

        pipe.send((first, second))
        wait_for(pipe, "first received")
        assert pending_keys(connector) == {second_key}
        retried = put(connector, "retry", 30)
        pipe.send(retried)
        wait_for(pipe, "all received")
        assert not pending_keys(connector)
        assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
        pipe.send("sender reclaimed")


def read(connector, key, marker, expected_size, metadata):
    result = connector.get("0", "1", key, metadata)
    assert result is not None, key
    actual, size = result
    expected = payload(marker)
    assert size == expected_size and actual["marker"] == expected["marker"], key
    torch.testing.assert_close(actual["tensor"], expected["tensor"], rtol=0, atol=0)
    assert connector.allocator.free_blocks == [(0, POOL_SIZE)], key
    return {
        "size": size,
        "sha256": hashlib.sha256(actual["tensor"].numpy().tobytes()).hexdigest(),
    }


def receive(source, port, pipe):
    module = load_connector(source)
    with closing(configure(module, "receiver", port)) as connector:
        assert pipe.poll(45)
        first, second = pipe.recv()
        assert connector.get("0", "1", "retry") is None
        assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
        records = {"first": read(connector, "first", 10, first["data_size"], first)}
        pipe.send("first received")
        assert pipe.poll(45)
        retried = pipe.recv()
        records["retry"] = read(connector, "retry", 30, retried["data_size"], None)
        records["second"] = read(connector, "second", 20, second["data_size"], None)
        pipe.send("all received")
        wait_for(pipe, "sender reclaimed")
    return records


def main(source, output):
    ctx = multiprocessing.get_context("spawn")
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    receiver, sender = ctx.Pipe()
    process = ctx.Process(target=send, args=(source, port, sender))
    process.start()
    sender.close()
    try:
        with receiver:
            records = receive(source, port, receiver)
    finally:
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(5)
    assert process.exitcode == 0, process.exitcode
    Path(output).write_text(
        json.dumps(records, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "POOL_PRESSURE_PASSED: two rejections, three exact transfers, both pools reclaimed",
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
