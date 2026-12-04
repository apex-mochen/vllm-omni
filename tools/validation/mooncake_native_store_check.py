"""Check upstream Omni Store put/get against a real local Mooncake master."""

import importlib
import multiprocessing
import socket
import subprocess
import sys
import time
from contextlib import closing

import torch

from mooncake_native_tcp import HOST, load_connector

KEY = "store-native-payload"


def payload():
    return {"kind": "tensor", "value": torch.arange(16384, dtype=torch.int32)[::2]}


def make_connector(source, master_port):
    load_connector(source)
    module = importlib.import_module(
        "vllm_omni.distributed.omni_connectors.connectors.mooncake_store_connector"
    )
    connector = module.MooncakeStoreConnector(
        {
            "host": HOST,
            "master": f"{HOST}:{master_port}",
            "metadata_server": "P2PHANDSHAKE",
            "segment": 64 * 1024 * 1024,
            "localbuf": 32 * 1024 * 1024,
            "proto": "tcp",
        }
    )
    assert type(connector.store).__module__.startswith("mooncake")
    return connector


def receive(pipe):
    assert pipe.poll(45), "Peer did not respond"
    return pipe.recv()


def sender(source, master_port, pipe):
    with pipe, closing(make_connector(source, master_port)) as connector:
        pipe.send("ready")
        assert receive(pipe) == "publish"
        ok, size, _ = connector.put("0", "1", KEY, payload())
        assert ok and size > 0
        pipe.send(size)
        assert receive(pipe) == "verified"


def receiver(source, master_port, pipe):
    with pipe, closing(make_connector(source, master_port)) as connector:
        key = connector._make_key(KEY, "0", "1")
        assert not connector.store.get(key)
        pipe.send("unpublished key absent")
        expected_size = receive(pipe)
        for _ in range(2):
            result = connector.get("0", "1", KEY)
            assert result is not None
            received, size = result
            expected = payload()
            assert size == expected_size and received["kind"] == expected["kind"]
            torch.testing.assert_close(
                received["value"], expected["value"], rtol=0, atol=0
            )
        health = connector.health()
        assert health["gets"] == 2 and health["timeouts"] == 0
        pipe.send("two exact reads")


def wait_master(port, master):
    for _ in range(200):
        assert master.poll() is None, f"Mooncake master exited with {master.returncode}"
        try:
            with socket.create_connection((HOST, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("Mooncake master listener did not become ready")


def main(source, executable):
    ctx = multiprocessing.get_context("spawn")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    master = subprocess.Popen(
        [executable, f"--rpc_address={HOST}", f"--rpc_port={port}"]
    )
    pipes, workers = [], []
    try:
        wait_master(port, master)
        for target in (sender, receiver):
            parent, child = ctx.Pipe()
            worker = ctx.Process(target=target, args=(source, port, child))
            worker.start()
            child.close()
            pipes.append(parent)
            workers.append(worker)
        producer, consumer = pipes
        assert receive(producer) == "ready"
        assert receive(consumer) == "unpublished key absent"
        producer.send("publish")
        size = receive(producer)
        consumer.send(size)
        assert receive(consumer) == "two exact reads"
        producer.send("verified")
        for worker in workers:
            worker.join(15)
            assert worker.exitcode == 0, worker.exitcode
        print(
            f"STORE_NATIVE_PASSED: pre-publication miss and two exact reads, {size} bytes",
            flush=True,
        )
    finally:
        for pipe in pipes:
            pipe.close()
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(5)
        if master.poll() is None:
            master.terminate()
            try:
                master.wait(timeout=5)
            except subprocess.TimeoutExpired:
                master.kill()
                master.wait(timeout=5)


if __name__ == "__main__":
    main(*sys.argv[1:])
