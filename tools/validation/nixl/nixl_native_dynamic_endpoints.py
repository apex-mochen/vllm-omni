"""Transfer native NIXL payloads using two live, dynamically bound endpoints."""

from contextlib import closing
import multiprocessing
import socket
import sys

import torch

from nixl_native_claim_cleanup import make_payload, producer
from nixl_native_port_ownership import HOST
from nixl_native_relay import components, request, result


def main(source):
    _, config, init, connector_type = components(source)
    ctx = multiprocessing.get_context("spawn")
    pipes, workers = [], []
    key = "same-key-on-two-workers"
    with socket.socket() as occupied:
        occupied.bind((HOST, 0))
        occupied.listen()
        preferred = occupied.getsockname()[1]
        spec = config.ConnectorSpec(
            "NixlConnector", {"host": HOST, "zmq_port": preferred, "from_stage": 0}
        )
        resolved = init.resolve_connector_spec(spec, stage_id=0, role="sender").extra
        assert resolved["zmq_port"] == preferred
        try:
            init.resolve_connector_spec(
                config.ConnectorSpec("NixlConnector", {**resolved, "zmq_port": 0}),
                stage_id=0,
                role="sender",
            )
        except ValueError as error:
            assert "Resolved connector port" in str(error)
        else:
            raise AssertionError("Expected the scalar resolver to reject port zero")

        # Start directly with the connector's existing dynamic bind option.
        sender_config = {**resolved, "zmq_port": 0, "num_threads": 0}
        try:
            for _ in range(2):
                parent, child = ctx.Pipe()
                process = ctx.Process(
                    target=producer, args=(source, sender_config, child)
                )
                process.start()
                child.close()
                pipes.append(parent)
                workers.append(process)
            address_records = [result(pipe) for pipe in pipes]
            chosen = {info["zmq_port"] for info in address_records}
            assert len(chosen) == 2 and not ({0, preferred} & chosen)
            markers = (7, 19)
            for pipe, marker in zip(pipes, markers, strict=True):
                request(pipe, "put", (key, marker))

            receiver_config = init.resolve_connector_spec(
                spec, stage_id=1, role="receiver"
            ).extra
            receiver_config.update(num_threads=0, metadata_query_timeout_ms=2000)
            with closing(connector_type(receiver_config)) as receiver:
                for index, (endpoint, marker) in enumerate(
                    zip(address_records, markers, strict=True)
                ):
                    host, port = endpoint["host"], endpoint["zmq_port"]
                    if index == 0:
                        metadata = {"source_host": host, "source_port": port}
                    else:
                        receiver.update_sender_info(host, port)
                        metadata = None
                    message = receiver.get("0", "1", key, metadata)
                    assert message is not None, endpoint
                    payload, _ = message
                    assert payload["marker"] == marker
                    torch.testing.assert_close(
                        payload["tensor"],
                        make_payload(marker)["tensor"],
                        rtol=0,
                        atol=0,
                    )
                    assert request(pipes[index], "state") == ({}, 0)
                    if index == 0:
                        pending, registered = request(pipes[1], "state")
                        assert pending == {key: 0} and registered > 0
            print(
                f"NIXL_DYNAMIC_ENDPOINTS_PASSED occupied={preferred}, assigned={sorted(chosen)}; "
                "two exact payloads with the same key, both producers reclaimed",
                flush=True,
            )
        finally:
            for pipe, process in zip(pipes, workers, strict=True):
                if process.is_alive():
                    try:
                        pipe.send(("stop", None))
                    except (BrokenPipeError, EOFError):
                        pass
                pipe.close()
            for process in workers:
                process.join(15)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
        assert all(process.exitcode == 0 for process in workers)


if __name__ == "__main__":
    main(sys.argv[1])
