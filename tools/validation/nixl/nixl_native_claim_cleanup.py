"""Verify NIXL cleanup and shutdown while a receiver owns a source claim."""

import argparse
import multiprocessing
import os
from contextlib import closing

import torch

from nixl_native_relay import available_ports, components, request, result, send_config


def make_payload(marker):
    return {"tensor": torch.arange(32768, dtype=torch.int32) + marker, "marker": marker}


def producer(source, config, pipe):
    _, _, _, cls = components(source)
    with pipe, closing(cls(config)) as item:
        assert type(item._agent).__module__.startswith("nixl")
        pipe.send(item.get_connection_info())
        while True:
            action, value = pipe.recv()
            if action == "stop":
                return
            if action == "put":
                key, marker = value
                ok, _, metadata = item.put("0", "1", key, make_payload(marker))
                assert ok and metadata is not None
                pipe.send(metadata)
            if action == "cleanup":
                item.cleanup(value)
            if action == "close":
                item.close()
                assert item._close_thread is not None and item._close_thread.is_alive()
                assert item._closing and not item._closed
            if action == "wait_for_close":
                item._close_thread.join(15)
                assert not item._close_thread.is_alive()
                assert item._closed and item._zmq_ctx is None
            if action in ("cleanup", "state", "close", "wait_for_close"):
                with item._state_lock:
                    claims = {
                        key: len(pending.claims)
                        for key, pending in item._pending.items()
                    }
                    pipe.send((claims, len(item._registered_descs)))


def consumer(source, config, pipe, claimed=None, proceed=None):
    _, _, _, cls = components(source)
    with pipe, closing(cls(config)) as item:
        assert type(item._agent).__module__.startswith("nixl")
        if claimed is not None:
            resolve_metadata = item._resolve_metadata

            def hold_claim(key, metadata):
                resolved = resolve_metadata(key, metadata)
                assert resolved is not None and resolved["claim_id"]
                claimed.set()
                assert proceed.wait(30), "Controlled receiver gate timed out"
                return resolved

            item._resolve_metadata = hold_claim
        pipe.send("ready")
        while True:
            action, value = pipe.recv()
            if action == "stop":
                return
            assert action == "get"
            key, marker, endpoint = value
            reply = item.get("0", "1", key, endpoint)
            assert reply is not None, key
            payload, _ = reply
            expect = make_payload(marker)
            assert payload["marker"] == marker, key
            torch.testing.assert_close(
                payload["tensor"], expect["tensor"], atol=0, rtol=0
            )
            pipe.send("exact payload")


def main(source, shutdown, lazy_registration):
    producer_config, _, receiver_config = send_config(source, *available_ports())
    receiver_config = {**receiver_config, "from_stage": 0, "stage_id": 1}
    ctx = multiprocessing.get_context("spawn")
    claimed = ctx.Event()
    proceed = ctx.Event()
    pipes, processes = [], []
    try:
        workers = [
            (producer, producer_config, ()),
            (consumer, receiver_config, (claimed, proceed)),
        ]
        if not shutdown:
            workers.append((consumer, receiver_config, ()))
        for worker, config, options in workers:
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(source, config, child, *options))
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        sender, held_reader, *other_readers = pipes
        startup_timeout = float(os.environ.get("NIXL_TEST_STARTUP_TIMEOUT_S", "90"))
        address = result(sender, timeout=startup_timeout)
        endpoint = {"source_host": address["host"], "source_port": address["zmq_port"]}
        assert all(
            result(reader, timeout=startup_timeout) == "ready" for reader in pipes[1:]
        )
        request(sender, "put", ("held", 7))
        before, initial_registrations = request(sender, "state")
        assert before == {"held": 0}, before
        if lazy_registration:
            assert initial_registrations == 0, initial_registrations
        else:
            assert initial_registrations > 0, initial_registrations

        held_reader.send(("get", ("held", 7, endpoint)))
        assert claimed.wait(20), "Receiver did not acquire its native source claim"
        after, registration_count = request(sender, "state")
        assert after == {"held": 1} and registration_count > 0, (
            after,
            registration_count,
        )
        if shutdown:
            request(sender, "put", ("unclaimed", 13))
            assert request(sender, "close", None) == ({"held": 1}, registration_count)
            print("CLOSE_DEFERRED: only the claimed registration remains", flush=True)
            proceed.set()
            assert result(held_reader) == "exact payload"
            assert request(sender, "wait_for_close", None) == ({}, 0)
            print(
                "CLOSE_DRAINED: exact READ and ACK, background shutdown finished",
                flush=True,
            )
        else:
            (other_reader,) = other_readers
            assert request(sender, "cleanup", "held") == (
                {"held": 1},
                registration_count,
            )
            request(sender, "put", ("independent", 13))
            assert (
                request(other_reader, "get", ("independent", 13, endpoint))
                == "exact payload"
            )
            assert request(sender, "state") == ({"held": 1}, registration_count)
            print(
                "CLAIM_RETAINED: cleanup left A registered and independent B finished",
                flush=True,
            )

            proceed.set()
            assert result(held_reader) == "exact payload"
            assert request(sender, "state") == ({}, 0)
            request(sender, "put", ("held", 19))
            assert (
                request(other_reader, "get", ("held", 19, endpoint)) == "exact payload"
            )
            assert request(sender, "state") == ({}, 0)
            print(
                "CLAIM_RELEASED: A finished, key reuse delivered new bytes, no registrations remain",
                flush=True,
            )
    finally:
        proceed.set()
        for pipe, process in zip(pipes, processes, strict=True):
            if process.is_alive():
                try:
                    pipe.send(("stop", None))
                except (BrokenPipeError, EOFError):
                    pass
            pipe.close()
        for process in processes:
            process.join(15)
            if process.is_alive():
                process.terminate()
                process.join(5)
    assert all(process.exitcode == 0 for process in processes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--close", action="store_true")
    parser.add_argument("--lazy-registration", action="store_true")
    args = parser.parse_args()
    main(args.source, args.close, args.lazy_registration)
