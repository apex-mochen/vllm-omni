# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the headless trace parser against real ZeroMQ TCP syscalls on Linux."""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import zmq

from run_qwen25_headless import SECOND_NIXL_PORT, handshake

ADVERTISED_HOST = "127.0.0.1"
OTHER_HOST = "127.0.0.2"


def request(host, timeout_ms=4000):
    with zmq.Context() as context, context.socket(zmq.REQ) as socket:
        socket.linger = 0
        socket.rcvtimeo = timeout_ms
        socket.connect(f"tcp://{host}:{SECOND_NIXL_PORT}")
        socket.send(b"nixl-handshake")
        try:
            reply = socket.recv()
        except zmq.Again:
            return 1
        if reply != b"ack":
            raise RuntimeError(f"Unexpected ZeroMQ reply {reply!r}")
    return 0


def check(bound_host):
    with tempfile.TemporaryDirectory(prefix="headless-zmq-trace-") as directory:
        output = Path(directory)
        (output / "stage1.log").write_text(
            f"NixlConnector handshake listener bound on {ADVERTISED_HOST}:{SECOND_NIXL_PORT}\n",
            encoding="utf-8",
        )
        with zmq.Context() as context, context.socket(zmq.REP) as server:
            server.linger = 0
            server.rcvtimeo = 6000
            server.bind(f"tcp://{bound_host}:{SECOND_NIXL_PORT}")
            started = time.time()
            with subprocess.Popen(
                [
                    "strace",
                    "-ff",
                    "-ttt",
                    "-e",
                    "trace=connect,getsockopt,close",
                    "-o",
                    str(output / "stage2.connect"),
                    sys.executable,
                    __file__,
                    "--client",
                    bound_host,
                ]
            ) as client:
                if server.recv() != b"nixl-handshake":
                    raise RuntimeError("Unexpected ZeroMQ request")
                server.send(b"ack")
                if client.wait(timeout=10) != 0:
                    raise RuntimeError("ZeroMQ client failed")
            finished = time.time()

        result = handshake(output, started, finished)
        attempts = result["receiver_connections_during_audio"]
        confirmed = [
            entry
            for entry in attempts
            if entry["host"] == bound_host
            and entry.get("completion_timestamp")
            and entry["connected"]
        ]
        advertised = bound_host == ADVERTISED_HOST
        refused = any(
            entry["host"] == ADVERTISED_HOST
            and entry.get("completion_timestamp")
            and not entry["connected"]
            for entry in attempts
        )
        if (
            not confirmed
            or result["address_verified"] != advertised
            or (not advertised and not refused)
        ):
            for trace in output.glob("stage2.connect.*"):
                for line in trace.read_text(encoding="utf-8").splitlines():
                    if f"htons({SECOND_NIXL_PORT})" in line or "SO_ERROR" in line:
                        print(f"{trace.name} {line}", file=sys.stderr)
            raise AssertionError(result)
        print(
            f"bound={bound_host} address_verified={result['address_verified']} connection={confirmed[0]}",
            flush=True,
        )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--client":
        bound_host = sys.argv[2]
        if bound_host != ADVERTISED_HOST and request(ADVERTISED_HOST, 350) != 1:
            raise RuntimeError("The advertised address unexpectedly served the request")
        sys.exit(request(bound_host))
    check(ADVERTISED_HOST)
    check(OTHER_HOST)
