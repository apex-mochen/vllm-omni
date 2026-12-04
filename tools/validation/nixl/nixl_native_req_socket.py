"""Verify reuse and retirement of native NIXL metadata request sockets."""

import multiprocessing
import sys
from contextlib import closing

import torch

from nixl_native_claim_cleanup import make_payload
from nixl_native_relay import available_ports, components, request, result, send_config


def producer(source, config, pipe, armed, stalled, resume):
    _, _, _, connector = components(source)
    with pipe, closing(connector(config)) as sender:
        handle = sender._handle_handshake_message

        def delay_one_reply(message):
            if armed.is_set():
                armed.clear()
                stalled.set()
                assert resume.wait(15), "Producer reply gate expired"
            return handle(message)

        sender._handle_handshake_message = delay_one_reply
        pipe.send(sender.get_connection_info())
        while True:
            action, value = pipe.recv()
            if action == "stop":
                return
            if action == "put":
                ok, _, _ = sender.put("0", "1", value, make_payload(7))
                assert ok
            else:
                assert action == "drained"
                assert not sender._pending and not sender._registered_descs
            pipe.send(True)


def read(receiver, key):
    result = receiver.get("0", "1", key)
    assert result is not None, key
    actual, _ = result
    assert actual["marker"] == 7
    torch.testing.assert_close(
        actual["tensor"], make_payload(7)["tensor"], rtol=0, atol=0
    )


def main(source):
    producer_config, _, receiver_config = send_config(source, *available_ports())
    receiver_config.update(from_stage=0, stage_id=1, metadata_query_timeout_ms=500)
    ctx = multiprocessing.get_context("spawn")
    armed, stalled, resume = (ctx.Event() for _ in range(3))
    parent, child = ctx.Pipe()
    process = ctx.Process(
        target=producer, args=(source, producer_config, child, armed, stalled, resume)
    )
    process.start()
    child.close()
    try:
        address = result(parent)
        _, _, _, connector = components(source)
        with closing(connector(receiver_config)) as receiver:
            host, port = address["host"], address["zmq_port"]
            receiver.update_sender_info(host, port)
            endpoint = f"tcp://{host}:{port}"
            assert request(parent, "put", "warmup")
            read(receiver, "warmup")
            socket = receiver._req_local.cache[endpoint]
            assert receiver.get("0", "1", "normal-miss") is None
            assert not socket.closed and receiver._req_local.cache[endpoint] is socket
            assert request(parent, "put", "after-miss")
            read(receiver, "after-miss")
            assert receiver._req_local.cache[endpoint] is socket
            print(
                "REQ_MISS_REUSED: same socket returned a miss and delivered the next tensor",
                flush=True,
            )

            armed.set()
            assert receiver.get("0", "1", "timed-out-miss") is None
            assert (
                stalled.is_set()
                and socket.closed
                and endpoint not in receiver._req_local.cache
            )
            resume.set()
            assert request(parent, "put", "after-timeout")
            read(receiver, "after-timeout")
            replacement = receiver._req_local.cache[endpoint]
            assert replacement is not socket and not replacement.closed
            assert request(parent, "drained")
            print(
                "REQ_TIMEOUT_REPLACED: timed-out socket retired, replacement delivered exact tensor",
                flush=True,
            )
    finally:
        resume.set()
        if process.is_alive():
            try:
                parent.send(("stop", None))
            except (BrokenPipeError, EOFError):
                pass
        parent.close()
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join(5)
    assert process.exitcode == 0, process.exitcode


if __name__ == "__main__":
    main(sys.argv[1])
