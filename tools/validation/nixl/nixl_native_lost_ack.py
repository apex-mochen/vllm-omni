"""Check that retrying a lost completion reply leaves a newer generation live."""

import argparse
import multiprocessing
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import torch

from nixl_native_claim_cleanup import make_payload
from nixl_native_relay import available_ports, components, request, result

KEY = "reused"


def producer(source, port, pipe):
    _, _, _, cls = components(source)
    message = sys.modules[cls.__module__]
    config = {"host": "127.0.0.1", "zmq_port": port, "role": "sender", "num_threads": 0}
    with pipe, closing(cls(config)) as connector:
        assert type(connector._agent).__module__.startswith("nixl")
        handle = connector._handle_handshake_message
        completions = []

        def drop_first_reply(payload):
            reply = handle(payload)
            if payload.startswith(message._XFER_DONE_MSG):
                body = message.msgspec.msgpack.decode(
                    payload[len(message._XFER_DONE_MSG) :]
                )
                completions.append((body["generation"], body["claim_id"]))
                if len(completions) == 1:
                    # The handler has retired A. The ROUTER never sends this reply.
                    raise RuntimeError("Fixture suppressed the first completion reply")
            return reply

        connector._handle_handshake_message = drop_first_reply
        pipe.send("ready")
        while True:
            action, value = pipe.recv()
            if action == "stop":
                return
            if action == "put":
                ok, _, metadata = connector.put("0", "1", KEY, make_payload(value))
                assert ok and metadata is not None
                pipe.send(metadata["generation"])
            elif action == "state":
                with connector._state_lock:
                    pending = connector._pending.get(KEY)
                    state = (
                        (pending.generation, len(pending.claims)) if pending else None
                    )
                    pipe.send(
                        (state, len(connector._registered_descs), list(completions))
                    )
            else:
                raise AssertionError(action)


def read(connector, port, marker):
    response = connector.get(
        "0", "1", KEY, {"source_host": "127.0.0.1", "source_port": port}
    )
    assert response is not None
    payload, _ = response
    assert payload["marker"] == marker
    torch.testing.assert_close(
        payload["tensor"], make_payload(marker)["tensor"], rtol=0, atol=0
    )


def verify(source, port, sender):
    _, _, _, cls = components(source)
    config = {
        "role": "receiver",
        "sender_host": "127.0.0.1",
        "sender_zmq_port": port,
        "stage_id": 1,
        "num_threads": 0,
        "metadata_query_timeout_ms": 2000,
        "handshake_timeout_ms": 2000,
    }
    with closing(cls(config)) as first, closing(cls(config)) as second:
        permit_retry = Event()
        hold_replacement = Event()
        replacement_claimed = Event()
        notify = first._notify_transfer_done
        resolve = second._resolve_metadata
        initial = Event()

        def gate_old_retry(key, metadata):
            if initial.is_set() and not permit_retry.is_set():
                return False
            initial.set()
            return notify(key, metadata)

        def hold_new_claim(key, metadata):
            claimed = resolve(key, metadata)
            assert claimed is not None and claimed["claim_id"]
            replacement_claimed.set()
            assert hold_replacement.wait(45), "Replacement READ gate timed out"
            return claimed

        first._notify_transfer_done = gate_old_retry
        second._resolve_metadata = hold_new_claim
        generation_a = request(sender, "put", 7)
        read(first, port, 7)
        with first._state_lock:
            assert len(first._deferred_transfers) == 1
        state, registered, messages = request(sender, "state")
        assert state is None and registered == 0 and len(messages) == 1
        assert messages[0][0] == generation_a
        generation_b = request(sender, "put", 19)
        assert generation_b != generation_a
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(read, second, port, 19)
            try:
                assert replacement_claimed.wait(25)
                state, registered, _ = request(sender, "state")
                assert state == (generation_b, 1) and registered > 0
                permit_retry.set()
                deadline = time.monotonic() + 30
                while first._deferred_transfers and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert not first._deferred_transfers
                after, live, messages = request(sender, "state")
                assert after == state and live == registered
                assert len(messages) == 2 and messages[0] == messages[1]
                print(
                    "NIXL_ACK_RETRY_PASS same completion retried; B claim and registration intact",
                    flush=True,
                )
            finally:
                permit_retry.set()
                hold_replacement.set()
            future.result(timeout=40)
        state, registered, messages = request(sender, "state")
        assert state is None and registered == 0 and messages[-1][0] == generation_b
        print(
            "NIXL_ACK_REPLACEMENT_PASS exact new tensor and zero live registrations",
            flush=True,
        )


def main(source):
    port, _ = available_ports()
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=producer, args=(source, port, child))
    worker.start()
    child.close()
    try:
        assert result(parent, timeout=170) == "ready"
        verify(source, port, parent)
        parent.send(("stop", None))
    finally:
        parent.close()
        worker.join(15)
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
    assert worker.exitcode == 0, worker.exitcode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    main(parser.parse_args().source)
