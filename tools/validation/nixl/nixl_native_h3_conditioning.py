"""Replay MiniMax H3's encoder conditioning over native NIXL with mixed serializers."""

import hashlib
import importlib.util
import multiprocessing
import os
import sys
from contextlib import closing
from pathlib import Path

import torch

from nixl_native_relay import available_ports, components, request, result


def load_contract(root):
    path = root / "model_executor/models/minimax_h3/conditioning.py"
    spec = importlib.util.spec_from_file_location("h3_conditioning", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.MiniMaxH3EncoderConditioning


def expected(contract, with_media):
    hidden = torch.arange(3 * 5120, dtype=torch.int32).reshape(3, 5120)
    condition = {
        "hidden_states": (hidden % 61).to(torch.bfloat16),
        "token_tags": torch.tensor([0, 1, 0]),
        "task": "ref2va" if with_media else "t2va",
        "height": 64,
        "width": 64,
        "num_frames": 9,
        "latent_t": 3,
        "audio_t": 4,
    }
    if with_media:
        condition.update(
            visual_condition=torch.arange(96, dtype=torch.float32).reshape(1, 96),
            visual_condition_shapes=((1, 2, 2),),
            audio_condition=torch.arange(64, dtype=torch.float32).reshape(2, 32),
            audio_condition_lengths=(1,),
        )
    return contract(**condition).to_omni_payload()


def check_wire(value, reference):
    assert value.keys() == reference.keys()
    for group, fields in reference.items():
        assert value[group].keys() == fields.keys()
        for field, expected_tensor in fields.items():
            tensor = value[group][field]
            torch.testing.assert_close(tensor, expected_tensor, rtol=0, atol=0)


def worker(source, config, pipe):
    root, _, _, cls = components(source)
    contract = load_contract(root)
    with pipe, closing(cls(config)) as connector:
        assert type(connector._agent).__module__.startswith("nixl")
        pipe.send("ready")
        while True:
            action, value = pipe.recv()
            if action == "stop":
                return
            if action == "state":
                with connector._state_lock:
                    pipe.send(
                        (len(connector._pending), len(connector._registered_descs))
                    )
                continue
            key, with_media = value
            reference = expected(contract, with_media)
            if action == "put":
                ok, size, metadata = connector.put("0", "1", key, reference)
                assert ok and metadata is not None
                assert len(metadata["tensor_specs"]) == 6
                registered = {
                    index
                    for group in metadata["descriptor_groups"]
                    for index in group["tensor_indices"]
                }
                nonempty = {
                    index
                    for index, spec in enumerate(metadata["tensor_specs"])
                    if spec["size"]
                }
                assert registered == nonempty and len(registered) == (
                    6 if with_media else 4
                )
                header = connector._pending[key].tensors[0].numpy().tobytes()
                pipe.send((size, hashlib.sha256(header).hexdigest()))
            elif action == "get":
                reply = connector.get("0", "1", key)
                assert reply is not None, key
                payload, size = reply
                check_wire(payload, reference)
                condition = contract.from_omni_payload(payload)
                assert condition.task == ("ref2va" if with_media else "t2va")
                assert condition.visual_condition_shapes == (
                    ((1, 2, 2),) if with_media else ()
                )
                assert condition.audio_condition_lengths == ((1,) if with_media else ())
                pipe.send(size)
            else:
                raise AssertionError(action)


def replay(sender_source, receiver_source):
    port, _ = available_ports()
    _, config, init, _ = components(receiver_source)
    extra = {
        "host": "127.0.0.1",
        "sender_host": " AUTO ",
        "zmq_port": port,
        "from_stage": 0,
        "num_threads": 0,
    }
    spec = config.ConnectorSpec(name="NixlConnector", extra=extra)
    receiver_config = init.resolve_connector_spec(
        spec, stage_id=1, role="receiver"
    ).extra
    receiver_config["metadata_query_timeout_ms"] = 2000
    assert (receiver_config["sender_host"], receiver_config["sender_zmq_port"]) == (
        "127.0.0.1",
        port,
    )
    sender_config = {**extra, "role": "sender", "stage_id": 0}
    ctx = multiprocessing.get_context("spawn")
    pipes, workers = [], []
    try:
        for source, configuration in (
            (sender_source, sender_config),
            (receiver_source, receiver_config),
        ):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(source, configuration, child))
            process.start()
            child.close()
            pipes.append(parent)
            workers.append(process)
        sender, receiver = pipes
        startup_timeout = float(os.environ.get("NIXL_TEST_STARTUP_TIMEOUT_S", "90"))
        assert all(result(pipe, timeout=startup_timeout) == "ready" for pipe in pipes)
        manifest = []
        for key, with_media in (("text", False), ("reference", True)):
            size, header = request(sender, "put", (key, with_media))
            assert request(receiver, "get", (key, with_media)) == size
            assert request(sender, "state") == (0, 0), key
            manifest.append((size, header))
            print(
                f"H3_NIXL_PASS {Path(sender_source).name}->{Path(receiver_source).name} {key}: {size} bytes",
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
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join(5)
    assert all(process.exitcode == 0 for process in workers)
    return manifest


if __name__ == "__main__":
    base, overlay = sys.argv[1:]
    base_to_overlay = replay(base, overlay)
    assert replay(overlay, base) == base_to_overlay
    print(f"H3_NIXL_WIRE_MATCH {base_to_overlay}", flush=True)
