"""Exercise concurrent publication and cross-thread cleanup with native TCP."""

import ctypes
import hashlib
import json
import multiprocessing
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

import torch

from mooncake_native_tcp import HOST, POOL_SIZE, configure, load_connector

WRITERS = 4
WAVES = 3
COUNTS = (8, 1024, 32768, 65536)


def make_payload(wave, writer, slot):
    offset = wave * 1000 + writer * 100 + slot
    return {"id": offset, "tensor": torch.arange(COUNTS[slot], dtype=torch.int32) + offset}


def publish(connector, wave, writer, barrier):
    records = {}
    for slot in range(len(COUNTS)):
        key = f"{wave}-{writer}-{slot}"
        payload = make_payload(wave, writer, slot)
        barrier.wait(timeout=20)
        ok, size, metadata = connector.put("0", "1", key, payload)
        assert ok and size == metadata["data_size"], key
        records[key] = metadata
    return records


def finish_wave(connector, pipe):
    assert pipe.poll(90) and pipe.recv() == "checked"
    assert not connector._local_buffers
    assert connector.allocator.free_blocks == [(0, POOL_SIZE)]
    pipe.send("reclaimed")


def send(source, port, pipe):
    module = load_connector(source)
    with pipe, closing(configure(module, "sender", port)) as connector:
        with ThreadPoolExecutor(max_workers=WRITERS) as workers:
            for wave in range(WAVES):
                barrier = Barrier(WRITERS)
                jobs = [workers.submit(publish, connector, wave, writer, barrier) for writer in range(WRITERS)]
                manifest = {}
                for job in jobs:
                    manifest.update(job.result())
                fingerprints = {}
                for key, metadata in manifest.items():
                    addresses, lengths, *_ = connector._local_buffers[connector._make_key(key, "0", "1")]
                    assert len(addresses) == len(lengths) == 1, key
                    wire = ctypes.string_at(addresses[0], lengths[0])
                    fingerprints[key] = (len(wire), hashlib.sha256(wire).hexdigest(), metadata["is_fast_path"])
                pipe.send((manifest, fingerprints))
                finish_wave(connector, pipe)
        ok, _, _ = connector.put("0", "1", "shutdown", make_payload(0, 0, 0))
        assert ok
        pipe.send("ready")
        finish_wave(connector, pipe)


def check_payload(connector, key, expected, metadata=None):
    actual, size = connector.get("0", "1", key, metadata)
    assert actual.keys() == expected.keys() and actual["id"] == expected["id"], key
    torch.testing.assert_close(actual["tensor"], expected["tensor"], rtol=0, atol=0)
    assert connector.allocator.free_blocks == [(0, POOL_SIZE)], key
    return size


def check_sender_reclaimed(pipe):
    pipe.send("checked")
    assert pipe.poll(15) and pipe.recv() == "reclaimed"


def check_cross_thread_close(module, port, pipe, expected):
    assert pipe.poll(15) and pipe.recv() == "ready"
    connector = configure(module, "receiver", port)
    entered_term = Event()
    release_socket = Event()
    get_complete = Event()
    context = connector.zmq_ctx
    context_type = type(context)
    original_term = context_type.term

    def record_term(instance):
        if instance is context:
            entered_term.set()
        return original_term(instance)

    def receive_and_hold_socket():
        check_payload(connector, "shutdown", make_payload(0, 0, 0))
        cache = connector._req_local.cache
        assert len(cache) == 1
        get_complete.set()
        try:
            assert release_socket.wait(20)
        finally:
            for sock in cache.values():
                sock.close(linger=0)
            cache.clear()

    with ThreadPoolExecutor(max_workers=2) as threads, patch.object(context_type, "term", record_term):
        recv_job = threads.submit(receive_and_hold_socket)
        try:
            assert get_complete.wait(15), "receiver never finished"
            check_sender_reclaimed(pipe)
            close_job = threads.submit(connector.close)
            assert entered_term.wait(10), "close never reached native context termination"
            try:
                close_job.result(timeout=0.5 if expected == "blocked" else 5)
            except TimeoutError as error:
                if close_job.done() or expected != "blocked":
                    raise error
                print("BLOCKED: connector.close waited in Context.term with one idle worker socket", flush=True)
            else:
                assert expected == "returns", "close returned while the idle worker still held its socket"
                print("CLOSED: connector.close returned while the receiving worker was still alive", flush=True)
        finally:
            release_socket.set()
        recv_job.result(timeout=5)
        close_job.result(timeout=5)
    if expected == "blocked":
        print("RELEASED: connector.close finished after the owning worker closed its socket", flush=True)


def receive(source, port, pipe, expected):
    module = load_connector(source)
    results = {}
    with closing(configure(module, "receiver", port)) as connector:
        for wave in range(WAVES):
            assert pipe.poll(45), f"sender did not announce wave {wave}"
            manifest, fingerprints = pipe.recv()
            assert len(manifest) == WRITERS * len(COUNTS)
            for index, key in enumerate(sorted(manifest, reverse=True)):
                fields = map(int, key.split("-"))
                metadata = manifest[key] if index % 2 == 0 else None
                size = check_payload(connector, key, make_payload(*fields), metadata)
                assert size == fingerprints[key][0], key
            check_sender_reclaimed(pipe)
            results.update(fingerprints)
            print(f"PASS wave {wave}: {len(manifest)} transfers, both pools reclaimed", flush=True)
    check_cross_thread_close(module, port, pipe, expected)
    return results


def main(source, output, expected="blocked"):
    assert expected in ("blocked", "returns")
    ctx = multiprocessing.get_context("spawn")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    receive_pipe, send_pipe = ctx.Pipe()
    worker = ctx.Process(target=send, args=(source, port, send_pipe))
    worker.start()
    send_pipe.close()
    try:
        with receive_pipe:
            results = receive(source, port, receive_pipe, expected)
    finally:
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
    assert worker.exitcode == 0, worker.exitcode
    Path(output).write_text(json.dumps(results, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
