"""Measure v2ProPlus FP32 process starts and the first request before warmup."""

import argparse
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import re
import runpy
import socket
import subprocess
import time

TOOLS = Path(__file__).resolve().parent
MODELS = runpy.run_path(str(TOOLS / "benchmark-v2proplus-tensorrt.py"))
HTTP = runpy.run_path(str(TOOLS / "benchmark-runtime-http.py"))
PHASE = re.compile(
    r"^\[alice-tts trt\] (\w+) stage=(\w+) phase=(\w+) event=(begin|end)(?: elapsed_ms=([\d.]+))?$",
    re.M,
)


def reserve_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def health(port):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1)) as connection:
        connection.request("GET", "/health")
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"health returned HTTP {response.status}")
        return json.loads(response.read())


def wait_for_log_ready(process, log, port, deadline):
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("server exited before readiness")
        if f"alice-tts listening on http://127.0.0.1:{port}" in log.read_text(
                encoding="utf-8", errors="replace"):
            return health(port)
        time.sleep(0.15)
    raise TimeoutError("readiness log timed out")


def parsed_trace(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    stages = {}
    active = {}
    for kind, stage, phase, event, elapsed in PHASE.findall(text):
        key = (kind, stage, phase)
        if event == "begin":
            active[key] = {"kind": kind, "stage": stage, "phase": phase}
        elif elapsed:
            stages.setdefault(kind, {}).setdefault(stage, {})[phase] = float(elapsed)
            active.pop(key, None)
    lines = text.splitlines()
    requests = [line for line in lines if line.startswith("[alice-tts http]")]
    rust_load = [line for line in lines if line.startswith("[alice-native-tts load] END ")]
    return {"stages": stages, "last_incomplete_phase": next(reversed(active.values()), None),
            "request": requests, "rust_load": rust_load}


def one_start(args, output, voice, payload, index):
    port = reserve_port()
    log_path = output / f"cold-{index:02d}.log"
    wav_path = output / f"cold-{index:02d}.wav"
    commands = [str(args.executable), "serve", str(voice), "--device", "tensor_rt_native",
                "--bind", f"127.0.0.1:{port}"]
    env = {**os.environ, "ALICE_NATIVE_TTS_LOAD_TRACE": "1", "ALICE_NATIVE_TTS_TRT_TRACE_STAGES": "1"}
    row = {"trial": index, "stderr": log_path.name, "polling": args.readiness}
    print(f"Cold start {index}/{args.starts}", flush=True)
    with log_path.open("wb") as log:
        start = time.monotonic()
        process = subprocess.Popen(commands, stdout=subprocess.DEVNULL, stderr=log, env=env)
        row["pid"] = process.pid
        row["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            deadline = start + args.startup_timeout
            if args.readiness == "health":
                info = MODELS["wait_for_ready"](process, port, deadline)
            else:
                info = wait_for_log_ready(process, log_path, port, deadline)
            row["readiness_ms"] = 1000 * (time.monotonic() - start)
            if info["device"] != "tensor_rt_native" or info["model"]["runtime"] != "native_checkpoint":
                raise RuntimeError(f"unexpected runtime {info}")
            with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=90)) as connection:
                row["first"] = HTTP["request"](connection, "/v1/audio/speech", payload, 20, wav_path)
                row["after_first"] = [
                    HTTP["request"](connection, "/v1/audio/speech", payload, 20)
                    for _ in range(args.followups)
                ]
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            try:
                row["process_exit_code"] = f"0x{process.wait(timeout=3) & 0xffffffff:08x}"
            except subprocess.TimeoutExpired:
                row["process_exit_code"] = None
                try:
                    row["health_after_failure"] = health(port)["status"]
                except (OSError, RuntimeError, http.client.HTTPException) as recovery:
                    row["health_after_failure"] = str(recovery)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)
    row["trace"] = parsed_trace(log_path)
    ready = f"{row['readiness_ms'] / 1000:.3f}s" if "readiness_ms" in row else "unavailable"
    if "first" in row:
        pcm = row["first"]
        print(f"  ready {ready}, first PCM {pcm['first_pcm_ms']:.1f} ms, "
              f"complete {pcm['complete_ms']:.1f} ms", flush=True)
    if "error" in row:
        print(f"  ready {ready}, {row['error']}, exit {row['process_exit_code']}, "
              f"last phase {row['trace']['last_incomplete_phase']}", flush=True)
    return row


def summarize(rows):
    def metrics(values, keys):
        return {key: {
            "p50": HTTP["percentile"]([x[key] for x in values], 0.5),
            "p95": HTTP["percentile"]([x[key] for x in values], 0.95),
        } for key in keys} if values else {}

    ready = [row for row in rows if "readiness_ms" in row]
    first = [row["first"] for row in rows if "first" in row]
    subsequent = [item for row in rows for item in row.get("after_first", ())]
    return {
        "cold_starts": len(rows),
        "trials_failed": sum("error" in row for row in rows),
        "first_requests_completed": len(first),
        "readiness": metrics(ready, ("readiness_ms",)),
        "first": metrics(first, HTTP["METRICS"]),
        "subsequent": metrics(subsequent, HTTP["METRICS"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", default=MODELS["DEFAULT_TEXT"])
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--followups", type=int, default=3)
    parser.add_argument("--readiness", choices=("health", "log"), default="health")
    parser.add_argument("--startup-timeout", type=float, default=300)
    args = parser.parse_args()
    if args.starts < 1 or args.followups < 0 or args.startup_timeout <= 0:
        parser.error("use at least one cold start and a positive startup timeout")
    args.executable = args.executable.resolve()
    manifest = args.manifest.resolve()
    voice = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if voice.get("family") != "v2ProPlus" or not voice.get("native_assets"):
        parser.error("provide a direct v2ProPlus checkpoint manifest")
    voice.pop("native_precision", None)
    for field in ("gpt", "sovits", "reference_audio", "native_assets"):
        voice[field] = str((manifest.parent / voice[field]).resolve())
    for profile in voice.get("reference_profiles", {}).values():
        profile["audio"] = str((manifest.parent / profile["audio"]).resolve())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "voice.json"
    source.write_text(json.dumps(voice, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload = json.dumps({"input": args.text, "stream": True}, ensure_ascii=False).encode("utf-8")
    files = ("gpt", "sovits", "reference_audio")
    hashes = {key: MODELS["file_hash"](voice[key]) for key in files}
    rows = []
    parallel = os.environ.get("ALICE_NATIVE_TTS_CHECKPOINT_TRT_PARALLEL_BUILD") == "1"
    report = {"sha256": hashes, "executable_sha256": MODELS["file_hash"](args.executable),
              "text": args.text, "seed": 1234, "precision": "fp32", "parallel_build": parallel, "cases": rows}
    for index in range(1, args.starts + 1):
        rows.append(one_start(args, output, source, payload, index))
        report["summary"] = summarize(rows)
        (output / "cold-starts.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if hashes != {key: MODELS["file_hash"](voice[key]) for key in files}:
        raise RuntimeError("a checkpoint or reference file changed during comparison")


if __name__ == "__main__":
    main()
