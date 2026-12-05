"""Prepare or run the pinned Qwen2.5-Omni headless NIXL acceptance check."""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import yaml

REVISIONS = {
    "main": "5dd51173a66893a415bfe8c22c389967420f8fd8",
    "pr": "2f45ebf1dfbd140ec31556c0980db52519e721f4",
}
MODEL = "Qwen/Qwen2.5-Omni-3B"
MODEL_REVISION = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
API_PORT, MASTER_PORT, FIRST_NIXL_PORT, SECOND_NIXL_PORT = 8091, 25000, 50061, 50062
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ADDRESS = re.compile(r'sin_port=htons\((\d+)\), sin_addr=inet_addr\("([^"]+)"\)')
SO_ERROR = re.compile(r"^(\d+), SOL_SOCKET, SO_ERROR, \[(\w+)\], .*\)\s+= 0$")


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def prepare(source, revision, model, output):
    if git(source, "rev-parse", "HEAD") != REVISIONS[revision]:
        raise ValueError(f"{revision} requires checkout {REVISIONS[revision]}")
    if git(source, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use a checkout with a clean tracked tree")
    config = yaml.safe_load(
        (source / "vllm_omni/deploy/qwen2_5_omni.yaml").read_text(encoding="utf-8")
    )
    if config["async_chunk"] or [stage["stage_id"] for stage in config["stages"]] != [
        0,
        1,
        2,
    ]:
        raise ValueError("Unexpected Qwen2.5-Omni pipeline")
    config["connectors"] = {
        "nixl": {
            "name": "NixlConnector",
            "extra": {"host": "auto", "zmq_port": FIRST_NIXL_PORT, "backends": ["UCX"]},
        },
    }
    for stage, ratio in zip(config["stages"], (0.40, 0.20, 0.15), strict=True):
        stage.update(devices="0", gpu_memory_utilization=ratio)
        stage.pop("input_connectors", None)
        stage.pop("output_connectors", None)
    for edge in (0, 1):
        config["stages"][edge]["output_connectors"] = {f"to_stage_{edge + 1}": "nixl"}
        config["stages"][edge + 1]["input_connectors"] = {f"from_stage_{edge}": "nixl"}
    output.mkdir(parents=True, exist_ok=False)
    deploy = output / "nixl.yaml"
    deploy.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    commands = []
    for stage in range(3):
        commands.append(
            [
                sys.executable,
                "-m",
                "vllm_omni.entrypoints.cli.main",
                "serve",
                str(model),
                "--omni",
                "--served-model-name",
                MODEL,
                "--deploy-config",
                str(deploy),
                "--stage-id",
                str(stage),
                "--omni-master-address",
                "127.0.0.1",
                "--omni-master-port",
                str(MASTER_PORT),
                *(
                    ["--host", "127.0.0.1", "--port", str(API_PORT)]
                    if stage == 0
                    else ["--headless"]
                ),
            ]
        )
    write_json(
        output / "manifest.json",
        {
            "commit": REVISIONS[revision],
            "model_revision": MODEL_REVISION,
            "deploy_sha256": hashlib.sha256(deploy.read_bytes()).hexdigest(),
            "commands": commands,
        },
    )
    return commands


def check_gpu(model, env, output):
    if sys.platform != "linux" or shutil.which("strace") is None:
        raise RuntimeError("This traced run requires Linux and strace")
    if model.name != MODEL_REVISION or not (model / "config.json").is_file():
        raise RuntimeError(
            f"Use the downloaded local snapshot directory ending in {MODEL_REVISION}"
        )
    with (output / "strace-preflight.txt").open("w", encoding="utf-8") as log:
        subprocess.run(
            [
                "strace",
                "-e",
                "trace=connect,getsockopt,close",
                sys.executable,
                "-c",
                "pass",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=15,
        )
    for port in (API_PORT, MASTER_PORT, FIRST_NIXL_PORT, SECOND_NIXL_PORT):
        with socket.socket() as probe:
            probe.bind(("0.0.0.0", port))
    command = [
        sys.executable,
        "-c",
        "import importlib.metadata as m, torch, vllm_omni; "
        "assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "
        "'Expose exactly one supported GPU through CUDA_VISIBLE_DEVICES'; "
        "from nixl import nixl_agent; agent = nixl_agent('headless-repro-preflight'); "
        "print(vllm_omni.__file__, torch.__version__, m.version('vllm'), m.version('nixl'), "
        "torch.cuda.get_device_name(0), torch.cuda.mem_get_info(0))",
    ]
    with (output / "environment.txt").open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=90,
        )


def wait_ready(processes, head_log, startup_timeout):
    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        assert_running(processes)
        if "Orchestrator ready with 3 stages" in head_log.read_text(
            encoding="utf-8", errors="replace"
        ):
            try:
                with OPENER.open(
                    f"http://127.0.0.1:{API_PORT}/health", timeout=2
                ) as response:
                    if response.status == 200:
                        return
            except (OSError, urllib.error.URLError):
                pass
        time.sleep(0.5)
    raise TimeoutError("Three-stage orchestrator did not become healthy")


def assert_running(processes):
    for stage, process in enumerate(processes):
        if (status := process.poll()) is not None:
            raise RuntimeError(f"Stage {stage} exited with status {status}")


def send_audio(output, timeout):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "In one sentence, what is speech synthesis?"}
        ],
        "modalities": ["audio"],
        "stream": False,
    }
    write_json(output / "request.json", payload)
    request = urllib.request.Request(
        f"http://127.0.0.1:{API_PORT}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    info = {"status": None, "started_unix": time.time()}
    try:
        try:
            with OPENER.open(request, timeout=timeout) as response:
                info["status"] = response.status
                raw_response = response.read()
        except urllib.error.HTTPError as error:
            info["status"] = error.code
            raw_response = error.read()
    except OSError as error:
        info["transport_error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        info["finished_unix"] = time.time()
        info["elapsed_s"] = info["finished_unix"] - info["started_unix"]
        write_json(output / "http.json", info)
    (output / "response.json").write_bytes(raw_response)
    if info["status"] != 200:
        raise RuntimeError(f"Audio request returned HTTP {info['status']}")
    parsed = json.loads(raw_response)
    raw = base64.b64decode(
        parsed["choices"][0]["message"]["audio"]["data"], validate=True
    )
    with wave.open(io.BytesIO(raw), "rb") as wav:
        frames, rate = wav.getnframes(), wav.getframerate()
        bytes_per_frame = wav.getnchannels() * wav.getsampwidth()
        if (
            frames <= 0
            or rate <= 0
            or len(wav.readframes(frames)) != frames * bytes_per_frame
        ):
            raise ValueError("Audio response has incomplete or empty PCM data")
    (output / "audio.wav").write_bytes(raw)
    info.update(
        request_id=parsed["id"],
        frames=frames,
        sample_rate=rate,
        audio_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return info


def connect_attempts(trace, started, finished):
    pending = {}
    attempts = []
    with trace.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                continue
            try:
                timestamp = float(parts[0])
            except ValueError:
                continue
            if not started <= timestamp <= finished:
                continue
            call = parts[1].strip()
            name, _, details = call.partition("(")
            if name == "getsockopt":
                match = SO_ERROR.match(details)
                if match and (attempt := pending.pop(match[1], None)) is not None:
                    attempt["connected"] = match[2] == "0"
                    attempt["completion_timestamp"] = timestamp
                continue
            if name not in {"connect", "close"}:
                continue
            fd = details.split(",", 1)[0].split(")", 1)[0]
            pending.pop(fd, None)
            if name == "close":
                continue
            match = ADDRESS.search(details)
            if not match or int(match[1]) != SECOND_NIXL_PORT:
                continue
            status = details.rpartition(" = ")[2]
            attempt = {
                "host": match[2],
                "port": int(match[1]),
                "timestamp": timestamp,
                "trace": trace.name,
                "connected": status == "0",
            }
            if status.startswith("-1 EINPROGRESS"):
                pending[fd] = attempt
            attempts.append(attempt)
    return attempts


def handshake(output, started, finished):
    middle = (output / "stage1.log").read_text(encoding="utf-8", errors="replace")
    hosts = sorted(
        set(
            re.findall(
                r"NixlConnector handshake listener bound on ([0-9.]+):50062\b", middle
            )
        )
    )
    in_window = [
        attempt
        for trace in output.glob("stage2.connect.*")
        for attempt in connect_attempts(trace, started, finished)
    ]
    return {
        "middle_bind_hosts": hosts,
        "receiver_connections_during_audio": in_window,
        "address_verified": len(hosts) == 1
        and any(
            entry["host"] == hosts[0] and entry["connected"] for entry in in_window
        ),
    }


def stop_groups(processes):
    for sig, grace in ((signal.SIGTERM, 8), (signal.SIGKILL, 2)):
        for process in processes:
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + grace
        for process in processes:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        if (
            all(process.poll() is not None for process in processes)
            and sig == signal.SIGKILL
        ):
            return


def run(source, output, model, commands, startup_timeout, request_timeout):
    env = os.environ | {
        "PYTHONPATH": str(source)
        + (
            os.pathsep + os.environ["PYTHONPATH"]
            if os.environ.get("PYTHONPATH")
            else ""
        ),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "NO_COLOR": "1",
    }
    processes = []
    result = {"outcome": "failed", "phase": "preflight"}
    audio = None
    http_record = output / "http.json"
    try:
        check_gpu(model, env, output)
        result["phase"] = "startup"
        for stage, command in enumerate(commands):
            if stage == 2:
                command = [
                    "strace",
                    "-ff",
                    "-ttt",
                    "-e",
                    "trace=connect,getsockopt,close",
                    "-o",
                    str(output / "stage2.connect"),
                    *command,
                ]
            with (output / f"stage{stage}.log").open("w", encoding="utf-8") as log:
                processes.append(
                    subprocess.Popen(
                        command,
                        cwd=source,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
        wait_ready(processes, output / "stage0.log", startup_timeout)
        result["phase"] = "request"
        audio = send_audio(output, request_timeout)
        result["phase"] = "stage_liveness"
        assert_running(processes)
        result["phase"] = "endpoint"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            stop_groups(processes)
        except Exception as error:
            result["cleanup_error"] = f"{type(error).__name__}: {error}"
            if "error" not in result:
                result.update(phase="cleanup", error=result["cleanup_error"])
                raise
        finally:
            if http_record.exists():
                if audio is None:
                    audio = json.loads(http_record.read_text(encoding="utf-8"))
                result.update(audio)
                try:
                    result.update(
                        handshake(output, audio["started_unix"], audio["finished_unix"])
                    )
                except OSError as error:
                    result["endpoint_evidence_error"] = (
                        f"{type(error).__name__}: {error}"
                    )
            if result["phase"] != "endpoint":
                write_json(output / "result.json", result)
    if not result.get("address_verified"):
        message = "Audio completed without a successful receiver connection to the advertised listener"
        result["error"] = f"RuntimeError: {message}"
        write_json(output / "result.json", result)
        raise RuntimeError(message)
    result.update(outcome="passed", phase="complete")
    write_json(output / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--revision", choices=REVISIONS, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Launch the three traced GPU stage processes.",
    )
    args = parser.parse_args()
    source, model, output = (
        args.source.resolve(),
        args.model.resolve(),
        args.output.resolve(),
    )
    commands = prepare(source, args.revision, model, output)
    if args.run:
        run(source, output, model, commands, args.startup_timeout, args.request_timeout)
    else:
        print(output / "manifest.json")
