"""Measure public put on a registered CPU pool without timing transfer or cleanup."""

import argparse
import gc
import hashlib
import json
import socket
import statistics
import time
from pathlib import Path

import torch

from mooncake_native_tcp import HOST, POOL_SIZE, configure, load_connector

WARMUP = 10
SAMPLES = 50
ROUNDS = 3


def checked_publication(connector, case, data):
    success, size, metadata = connector.put("0", "1", case, data)
    assert success and size == metadata["data_size"] and not metadata["is_fast_path"]
    key = connector._make_key(case, "0", "1")
    _, _, holder, owns_buffer, _, _ = connector._local_buffers[key]
    assert owns_buffer
    checksum = hashlib.sha256(holder.tensor.numpy().tobytes()).hexdigest()
    connector.cleanup(case, "0", "1")
    return [size, checksum]


def time_puts(connector, case, data):
    elapsed = []
    for index in range(WARMUP + SAMPLES):
        start = time.perf_counter_ns()
        ok, size, metadata = connector.put("0", "1", case, data)
        end = time.perf_counter_ns()
        assert ok and size == metadata["data_size"] and not metadata["is_fast_path"]
        connector.cleanup(case, "0", "1")
        if index >= WARMUP:
            elapsed.append((end - start) / 1000)
    assert not connector._local_buffers
    assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
    return round(statistics.median(elapsed), 3)


def scratch_capacity(connector):
    scratch = getattr(connector, "_encode_buffer", None)
    return scratch.__alloc__() if isinstance(scratch, bytearray) else None


def rejected_publication(connector, *, invalid):
    payload = {"data": b"z" * (2 * POOL_SIZE)}
    if invalid:
        payload["unsupported"] = object()
    key = "oversized"
    expected_failure = connector.put("0", "1", key, payload)
    assert expected_failure == (False, 0, None)
    assert not connector._local_buffers
    assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
    after_rejection = scratch_capacity(connector)
    wire = checked_publication(connector, "after-rejection", {"data": b"short"})
    assert not connector._local_buffers
    assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
    return {
        "wire": wire,
        "scratch_capacity_bytes": [after_rejection, scratch_capacity(connector)],
    }


def main(source, output, oversize):
    module = load_connector(source)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    connector = configure(module, "sender", port)
    if oversize:
        try:
            report = {
                "oversized": rejected_publication(connector, invalid=False),
                "partial_encoding": rejected_publication(connector, invalid=True),
            }
        finally:
            connector.close()
        report["scratch_after_close_bytes"] = scratch_capacity(connector)
        write_report(output, report)
        return
    small_size = 64 * 1024
    large_size = 1024 * 1024
    cases = {
        "bytes_64KiB": {"data": b"x" * small_size},
        "tensor_64KiB": {"data": torch.ones(small_size // 2, dtype=torch.bfloat16)},
        "bytes_1MiB": {"data": b"y" * large_size},
        "tensor_1MiB": {"data": torch.ones(large_size // 2, dtype=torch.bfloat16)},
    }
    timings = {case: [] for case in cases}
    try:
        wire = {
            case: checked_publication(connector, case, data)
            for case, data in cases.items()
        }
        gc.collect()
        for index in range(ROUNDS):
            order = tuple(cases)
            for case in order[index:] + order[:index]:
                timings[case].append(time_puts(connector, case, cases[case]))
        checked_publication(connector, "large", {"data": b"z" * (4 * large_size)})
        after_large = scratch_capacity(connector)
        checked_publication(connector, "small", {"data": b"short"})
        after_small = scratch_capacity(connector)
    finally:
        connector.close()
    report = {
        "wire": wire,
        "put_median_us_by_round": timings,
        "scratch_capacity_bytes": [
            after_large,
            after_small,
            scratch_capacity(connector),
        ],
    }

    write_report(output, report)


def write_report(output, report):
    Path(output).write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--oversize", action="store_true")
    args = parser.parse_args()
    main(args.source, args.output, args.oversize)
