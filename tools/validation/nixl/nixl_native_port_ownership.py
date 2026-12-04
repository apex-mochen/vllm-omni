"""Show how the TP-local scalar port resolver behaves for two local workers."""

from contextlib import closing
import socket
import sys

import zmq

from nixl_native_relay import components

HOST = "127.0.0.1"


def available_base():
    for _ in range(40):
        with socket.socket() as first, socket.socket() as second:
            first.bind((HOST, 0))
            port = first.getsockname()[1]
            if port + 16 > 65535:
                continue
            try:
                second.bind((HOST, port + 16))
            except OSError:
                continue
            return port
    raise RuntimeError("Could not find two local ports for the replay")


def main(source):
    _, config, init, connector_type = components(source)
    spec = config.ConnectorSpec(
        "NixlConnector", {"host": HOST, "zmq_port": available_base()}
    )

    def resolve(tp_rank):
        return init.resolve_connector_spec(
            spec, stage_id=0, role="sender", local_rank=tp_rank, replica_id=0
        ).extra

    pp0, pp1, tp1 = resolve(0), resolve(0), resolve(1)
    assert pp0["zmq_port"] == pp1["zmq_port"]
    assert tp1["zmq_port"] == pp0["zmq_port"] + init.KV_RANK_PORT_STRIDE

    with closing(connector_type(pp0)) as first:
        assert type(first._agent).__module__.startswith("nixl")
        assert first.get_connection_info()["zmq_port"] == pp0["zmq_port"]
        try:
            second = connector_type(pp1)
        except RuntimeError as error:
            assert isinstance(error.__cause__, zmq.ZMQError), error
            assert error.__cause__.errno == zmq.EADDRINUSE, error
        else:
            second.close()
            raise AssertionError(
                "Two workers with the same TP-local rank both bound the same endpoint"
            )

        with closing(connector_type(tp1)) as separate:
            assert separate.get_connection_info()["zmq_port"] == tp1["zmq_port"]
            print(
                f"NIXL_PORT_OWNERSHIP_PASSED pp0/tp0={pp0['zmq_port']} "
                f"pp1/tp0={pp1['zmq_port']} EADDRINUSE; tp1={tp1['zmq_port']} bound",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
