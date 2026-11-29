"""Compare a single v2ProPlus voice through the four local HTTP runtimes."""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

CASES = {
    "tensorrt-fp16": ("tensor_rt_native", "fp16"),
    "tensorrt-fp32": ("tensor_rt_native", "fp32"),
    "rust-cuda-fp32": ("cuda", "fp32"),
    "rust-cuda-fp16": ("cuda", "fp16"),
    "python-cuda": ("cuda", None),
}
TRT_STAGES = (
    "bert", "g2pw", "ssl", "vq_encoder", "spectrogram", "sv_embedding",
    "gpt_encoder", "gpt_step", "sovits_features", "sovits_decode",
)
DEFAULT_TEXT = "我知道了，接下来交给我。"


def file_hash(path):
    sha256 = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def wait_for_ready(process, port, deadline):
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("server exited before readiness")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
        try:
            connection.request("GET", "/health")
            response = connection.getresponse()
            if response.status == 200:
                return json.loads(response.read())
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(0.2)
    raise TimeoutError("server readiness timed out")


def benchmark(args, name, manifest, output):
    device, precision = CASES[name]
    voice = dict(manifest)
    options = []
    if precision is None:
        voice.pop("native_assets")
        options.extend(["--gpt-sovits-root", str(args.gpt_sovits_root)])
    else:
        voice["native_precision"] = precision
    model = output / f"{name}.manifest.json"
    model.write_text(json.dumps(voice, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    address = f"127.0.0.1:{port}"
    warmup = args.text + " 重庆银行今天营业。"
    if len(warmup) > 180:
        warmup = "重庆银行今天营业。"
    command = [
        str(args.executable), "serve", str(model), "--device", device, "--bind", address,
        "--warmup-text", warmup, *options,
    ]
    env = {**os.environ, "ALICE_NATIVE_TTS_TRT_TRACE_STAGES": "1"}
    report = output / f"{name}.json"
    audio = output / f"{name}.wav"
    log_path = output / f"{name}.log"
    with log_path.open("wb") as log:
        start = time.monotonic()
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log, env=env)
        try:
            health = wait_for_ready(process, port, start + args.startup_timeout)
            readiness = (time.monotonic() - start) * 1000
            runtime = "gpt_sovits_checkpoint" if precision is None else "native_checkpoint"
            if health["device"] != device or health["model"]["runtime"] != runtime:
                raise ValueError(f"unexpected runtime {health}")
            subprocess.run([
                sys.executable, "-B", str(Path(__file__).with_name("benchmark-runtime-http.py")),
                "--url", f"http://{address}", "--text", args.text,
                "--runs", str(args.runs), "--warmups", str(args.warmups),
                "--output", str(report), "--wav", str(audio),
            ], check=True)
        except Exception as error:
            raise RuntimeError(f"{name} failed, see {log_path}") from error
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=15)
    stages = []
    if device == "tensor_rt_native":
        log = log_path.read_text(encoding="utf-8", errors="replace")
        stages = [stage for stage in TRT_STAGES if f"TensorRT executed {stage}\n" in log]
        if len(stages) != len(TRT_STAGES):
            raise ValueError(f"missing TensorRT execution proof for {set(TRT_STAGES) - set(stages)}")
    data = json.loads(report.read_text(encoding="utf-8"))
    data.update({"seed": 1234, "readiness_ms": readiness, "tensorrt_stages": stages, "precision": precision})
    report.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: readiness {readiness / 1000:.2f} s, log {log_path}", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gpt-sovits-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--startup-timeout", type=float, default=360)
    args = parser.parse_args()
    cases = args.case or list(CASES)
    if "python-cuda" in cases and args.gpt_sovits_root is None:
        parser.error("the Python comparison requires --gpt-sovits-root")
    if args.runs <= 0 or args.warmups < 0:
        parser.error("--runs must be positive and --warmups nonnegative")
    args.executable = args.executable.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest["family"] != "v2ProPlus":
        parser.error("a v2ProPlus checkpoint manifest is required")
    manifest.pop("native_precision", None)
    manifest.pop("reference_profiles", None)
    for field in ("gpt", "sovits", "reference_audio", "native_assets", "bert", "hubert"):
        if manifest.get(field):
            manifest[field] = str((manifest_path.parent / manifest[field]).resolve())
    files = [manifest[key] for key in ("gpt", "sovits", "reference_audio")]
    hashes = {Path(path).name: file_hash(path) for path in files}

    reports = {}
    for case in cases:
        reports[case] = benchmark(args, case, manifest, output)
    if hashes != {Path(path).name: file_hash(path) for path in files}:
        raise ValueError("a checkpoint or reference file changed during comparison")
    (output / "comparison.json").write_text(json.dumps({
        "text": args.text, "seed": 1234, "input_sha256": hashes, "cases": reports,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
