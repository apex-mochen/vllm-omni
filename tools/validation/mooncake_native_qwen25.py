"""Replay the Qwen2.5-Omni Thinker-to-Talker payload through native Mooncake TCP."""

import argparse
import ast
import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from mooncake_native_tcp import main

LOG = logging.getLogger(__name__)


def load_function(path, name, scope, *, owner=None):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    body = tree.body
    if owner:
        body = next(
            node.body
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == owner
        )
    node = next(
        node for node in body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


@dataclass(frozen=True)
class Qwen25Workload:
    upstream: Path

    def payloads(self):
        from vllm_omni.data_entry_keys import (
            EmbeddingsStruct,
            HiddenStatesStruct,
            IdsStruct,
            OmniPayloadStruct,
            to_dict,
        )

        processors = self.upstream / "vllm_omni/model_executor/stage_input_processors"
        speaker_from_request = load_function(
            processors / "tts_utils.py",
            "extract_speaker_from_request",
            {"Any": Any},
        )
        build = load_function(
            processors / "qwen2_5_omni.py",
            "thinker2talker_full_payload",
            {
                "Any": Any,
                "torch": torch,
                "logger": LOG,
                "EmbeddingsStruct": EmbeddingsStruct,
                "HiddenStatesStruct": HiddenStatesStruct,
                "IdsStruct": IdsStruct,
                "OmniPayloadStruct": OmniPayloadStruct,
                "to_dict": to_dict,
                "extract_speaker_from_request": speaker_from_request,
            },
        )
        data = {}
        for prompt, decoded in ((384, 96), (32, 16)):
            key = f"thinker-{prompt}-{decoded}"
            request = SimpleNamespace(
                request_id=key,
                prompt_token_ids=list(range(prompt)),
                output_token_ids=list(range(1000, 1000 + decoded)),
            )
            generator = torch.Generator().manual_seed(prompt)
            hidden = torch.rand((prompt + decoded, 3584), generator=generator).to(
                torch.bfloat16
            )
            payload = build(None, {"hidden": hidden}, request)
            assert isinstance(payload, dict), key
            torch.testing.assert_close(
                payload["embed"]["prefill"], hidden[:prompt].float(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                payload["hidden_states"]["output"],
                hidden[prompt:].float(),
                rtol=0,
                atol=0,
            )
            data[key] = payload
        return data

    def publish(self, connector, key, payload):
        send = load_function(
            self.upstream
            / "vllm_omni/distributed/omni_connectors/model_runner/omni_connector_payload_transport.py",
            "_send_single_request",
            {"logger": LOG},
            owner="_OmniConnectorPayloadTransportMixin",
        )
        results = []
        decremented = []

        def record_put(**kwargs):
            result = connector.put(**kwargs)
            results.append(result)
            return result

        runtime = SimpleNamespace(
            _omni_connector=SimpleNamespace(put=record_put),
            _decrement_pending_save_count=decremented.append,
        )
        task = {
            "stage_id": 0,
            "next_stage_id": 1,
            "request_id": key,
            "put_key": key,
            "data": payload,
        }
        assert send(runtime, task) and decremented == [key], key
        [(ok, size, metadata)] = results
        assert ok and not metadata["is_fast_path"], key
        return ok, size, metadata

    @classmethod
    def verify(cls, actual, expected):
        if isinstance(expected, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(expected, dict):
            assert type(actual) is dict and actual.keys() == expected.keys()
            for key, value in expected.items():
                cls.verify(actual[key], value)
        else:
            assert type(actual) is type(expected) and actual == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("source")
    parser.add_argument("result_path")
    parser.add_argument("--receiver-source")
    args = parser.parse_args()
    main(
        args.source,
        args.result_path,
        args.receiver_source,
        Qwen25Workload(args.upstream.resolve()),
    )
