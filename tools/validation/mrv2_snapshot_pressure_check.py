"""Exercise upstream MRv2 delivery with a controlled connector admission failure."""

import ast
from collections import defaultdict, deque
from dataclasses import dataclass
import importlib.util
import logging
from pathlib import Path
from queue import Full, Queue
import sys
import threading
from types import SimpleNamespace
from typing import Any

FRAME_BYTES = 2176


class TemporarySnapshotPressure(MemoryError):
    """Stand-in for a connector's transient prepare_payload error."""


def extract_methods(path, class_name, method_names):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    methods = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    assert {node.name for node in methods} == set(method_names)
    return tree, methods


def load_upstream(root):
    worker = root / "vllm_omni/worker_v2/omni_data_plane.py"
    transport = (
        root
        / "vllm_omni/distributed/omni_connectors/model_runner/omni_connector_payload_transport.py"
    )
    delivery_path = worker.with_name("delivery.py")
    delivery_spec = importlib.util.spec_from_file_location(
        "upstream_delivery", delivery_path
    )
    delivery = importlib.util.module_from_spec(delivery_spec)
    delivery_spec.loader.exec_module(delivery)
    tree, worker_methods = extract_methods(
        worker,
        "OmniRunnerDataPlane",
        {
            "_start_output_worker",
            "_record_output_error",
            "_raise_output_error",
            "_output_worker_loop",
            "enqueue_outputs",
        },
    )
    _, transport_methods = extract_methods(
        transport,
        "_OmniConnectorPayloadTransportMixin",
        {"_publish_chunk_cohort", "_enqueue_chunk_payload"},
    )
    batch = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_NativeOutputBatch"
    )
    base = ast.ClassDef(
        name="UpstreamOutput",
        bases=[],
        keywords=[],
        body=worker_methods + transport_methods,
        type_params=[],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[batch, base], type_ignores=[]))
    enough_context = {
        "__name__": __name__,
        "Any": Any,
        "dataclass": dataclass,
        "Queue": Queue,
        "Full": Full,
        "threading": threading,
        "deque": deque,
        "_NATIVE_OUTPUT_STOP": object(),
        "logger": logging.getLogger(__name__),
    }
    exec(compile(module, str(worker), "exec"), enough_context)
    return (
        enough_context["UpstreamOutput"],
        enough_context["_NATIVE_OUTPUT_STOP"],
        delivery,
    )


def replay(upstream, stop, delivery, budget):
    class Probe(upstream):
        def __init__(self):
            self._delivery_manager = delivery.OmniDeliveryManager(delivery_timeout_s=10)
            self._put_req_chunk = defaultdict(int)
            self._ramp_chunk_count = defaultdict(int)
            self._stage_id, self._next_stage_id = 0, 1
            self._lock = threading.Lock()
            self._pending_save_reqs = {}
            self._pending_save_counts = defaultdict(int)
            self._save_work_available = threading.Event()
            self.admissions = Queue()
            self.finished_batches = Queue()
            self.error_recorded = threading.Event()
            self.bytes_held = 0

        def _resolve_external_req_id(self, _request, raw):
            return raw

        def _task_client_index(self, _request):
            return 0

        def _return_stage_payload(self, *_args):
            return False

        def _create_send_completion(self, *, request_id, put_key):
            return self._delivery_manager.create_ticket(
                request_id=request_id, put_key=put_key
            )

        def _record_output_error(self, error):
            super()._record_output_error(error)
            self.error_recorded.set()

        def _enqueue_chunk_payload(
            self, request, payload_data, *, wait_for_delivery=False
        ):
            with self._lock:
                if self.bytes_held + len(payload_data) > budget:
                    raise TemporarySnapshotPressure(
                        "second snapshot exceeds remaining capacity"
                    )
                self.bytes_held += len(payload_data)
            result = super()._enqueue_chunk_payload(
                request, payload_data, wait_for_delivery=wait_for_delivery
            )
            self.admissions.put(request.req_id)
            return result

        def complete_outputs(self, *, req_ids, inter_stage_outputs, **_):
            requests = [
                SimpleNamespace(req_id=key, additional_information=None)
                for key in req_ids
            ]
            count = self._publish_chunk_cohort(
                list(zip(requests, inter_stage_outputs, strict=True)),
                wait_for_delivery=True,
            )
            self.finished_batches.put(count)

        def finish(self, key):
            with self._lock:
                task = self._pending_save_reqs[key].popleft()
                self.bytes_held -= len(task["data"])
            return task["completion"].set_delivered()

        def submit(self, keys):
            self.enqueue_outputs(
                req_ids=keys,
                inter_stage_outputs=[bytes(FRAME_BYTES) for _ in keys],
                sampled_token_ids=None,
            )

    probe = Probe()
    probe._start_output_worker(max_pending_batches=2)
    try:
        try:
            probe.submit(["first", "second"])
        except RuntimeError as error:
            assert budget == 4096 and isinstance(
                error.__cause__, TemporarySnapshotPressure
            )
        assert probe.admissions.get(timeout=4) == "first"
        if budget == 4096:
            assert (
                probe.error_recorded.wait(4) and probe._delivery_manager.is_quarantined
            )
            assert probe.admissions.empty()
            assert probe.bytes_held == FRAME_BYTES
            assert probe.finish("first") is False
            assert probe.bytes_held == 0
            try:
                probe.submit(["later"])
            except RuntimeError as error:
                assert isinstance(error.__cause__, TemporarySnapshotPressure)
            else:
                raise AssertionError(
                    "Recovered capacity did not preserve the observed worker error"
                )
            print(
                "PRESSURE: second payload was not queued; capacity returned; later batch was rejected"
            )
        else:
            assert probe.admissions.get(timeout=4) == "second"
            assert probe.finish("first") and probe.finish("second")
            assert probe.finished_batches.get(timeout=4) == 2
            probe.submit(["later"])
            assert probe.admissions.get(timeout=4) == "later" and probe.finish("later")
            assert probe.finished_batches.get(timeout=4) == 1
            assert not probe._delivery_manager.is_quarantined and probe.bytes_held == 0
            print("CONTROL: both ordered payloads and the later batch were delivered")
    finally:
        probe._delivery_manager.shutdown()
        probe._native_output_queue.put(stop, timeout=2)
        probe._native_output_worker.join(timeout=5)
        assert not probe._native_output_worker.is_alive()


if __name__ == "__main__":
    upstream, stop, delivery = load_upstream(Path(sys.argv[1]))
    for budget in (8192, 4096):
        replay(upstream, stop, delivery, budget)
