"""Run the experimental Alice TTS quality baseline over local JSONL workers."""

import argparse
from array import array
import base64
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import runpy
import shutil
import statistics
import subprocess
import sys
import threading
import time
import unicodedata
import wave

import psutil

HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE / "speech-quality-corpus.jsonl"
Worker = runpy.run_path(str(HERE / "check-standalone.py"))["Worker"]
AUDIBLE_RMS = 32768 * 10 ** (-45 / 20)


def hash_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def percentile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class Resources:
    """Sample one device's global VRAM, plus the worker process tree's CPU/RSS."""

    def __init__(self, gpu):
        self.gpu = gpu
        self.stop_event = threading.Event()
        self.cpu = []
        self.memory = []
        self.device = []
        self.monitor = None
        smi = shutil.which("nvidia-smi")
        if smi and gpu is not None:
            self.monitor = subprocess.Popen(
                [smi, "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits", "-lms", "150"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="ascii",
                errors="replace",
            )
            self.reader = threading.Thread(target=self.read_device, daemon=True)
            self.reader.start()

    def read_device(self):
        for line in self.monitor.stdout:
            try:
                used, utilization = map(float, line.strip().split(","))
                self.device.append((used, utilization))
            except ValueError:
                continue

    def watch(self, pid):
        self.cpu_reader = threading.Thread(target=self.read_processes, args=(pid,), daemon=True)
        self.cpu_reader.start()

    def read_processes(self, pid):
        root = psutil.Process(pid)
        known = {}
        while not self.stop_event.is_set():
            cpu = 0.0
            rss = 0
            try:
                children = root.children(recursive=True)
            except psutil.NoSuchProcess:
                return
            for process in [root, *children]:
                process = known.setdefault(process.pid, process)
                try:
                    cpu += process.cpu_percent()
                    rss += process.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.cpu.append(cpu / psutil.cpu_count())
            self.memory.append(rss / (1024 ** 2))
            self.stop_event.wait(0.15)

    def finish(self):
        self.stop_event.set()
        if hasattr(self, "cpu_reader"):
            self.cpu_reader.join(timeout=2)
        if self.monitor:
            if self.monitor.poll() is None:
                self.monitor.terminate()
            self.monitor.wait(timeout=5)
            self.reader.join(timeout=2)
        return {
            "gpu_index": self.gpu,
            "gpu_samples": len(self.device),
            "gpu_memory_scope": "device-wide WDDM sampled usage",
            "gpu_vram_first_mib": self.device[0][0] if self.device else None,
            "gpu_vram_sampled_peak_mib": max((v for v, _ in self.device), default=None),
            "gpu_usage_sampled_peak_pct": max((v for _, v in self.device), default=None),
            "worker_cpu_sampled_peak_pct_of_machine": max(self.cpu, default=None),
            "worker_rss_sampled_peak_mib": max(self.memory, default=None),
        }


def samples_from_pcm(pcm):
    values = array("h")
    values.frombytes(pcm)
    if sys.byteorder != "little":
        values.byteswap()
    return values


def acoustic_metrics(pcm, rate):
    values = samples_from_pcm(pcm)
    step = max(1, rate // 100)
    onset = None
    end = None
    silence = 0
    longest_inside = 0
    for start in range(0, len(values), step):
        window = values[start:start + step]
        if sum(sample * sample for sample in window) >= len(window) * AUDIBLE_RMS**2:
            if onset is None:
                onset = start
            longest_inside = max(longest_inside, silence)
            silence = 0
            end = start + len(window)
        elif onset is not None:
            silence += len(window)

    return {
        "audible_sample": onset,
        "leading_quiet_ms": (onset if onset is not None else len(values)) * 1000 / rate,
        "trailing_quiet_ms": (len(values) - end) * 1000 / rate if end is not None else None,
        "interior_quiet_max_ms": longest_inside * 1000 / rate,
        "clipped_samples": sum(value >= 32767 or value <= -32767 for value in values),
        "peak_pcm": max(map(abs, values)),
        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
    }


def playback_timing(arrivals, rate, prebuffer_ms, audible_sample):
    cursor = arrivals[0][0] + prebuffer_ms
    missing = 0.0
    index = 0
    audible = None
    for elapsed, count in arrivals:
        missing += max(0.0, elapsed - cursor)
        begin = max(cursor, elapsed)
        if audible_sample is not None and index <= audible_sample < index + count:
            audible = begin + (audible_sample - index) * 1000 / rate
        cursor = begin + count * 1000 / rate
        index += count
    return {"estimated_playback_gap_ms": missing, "estimated_audible_ms": audible}


class SynthesisFailed(ValueError):
    pass


def capture(worker, prompt, request_id, selected_language, rate, prebuffer_ms, *,
            cancel=False, cancel_after_ms=None, on_audio=None, delivery=None):
    start = time.perf_counter()
    request = {"op": "synthesize", "request_id": request_id, "text": prompt["text"]}
    if selected_language is not None:
        request["language"] = selected_language
    if delivery is not None:
        request["delivery"] = delivery
    worker.send(request)
    arrivals = []
    pcm = bytearray()
    cancel_request = {"op": "cancel", "request_id": request_id}
    delayed_cancel = None
    if cancel and cancel_after_ms is not None:
        delayed_cancel = threading.Timer(cancel_after_ms / 1000, worker.send, args=(cancel_request,))
        delayed_cancel.start()
    try:
        while True:
            event = worker.receive()
            elapsed = (time.perf_counter() - start) * 1000
            if event.get("request_id") != request_id:
                raise ValueError(f"unexpected request event {event.get('type')}")
            kind = event["type"]
            if kind != "audio":
                break
            block = base64.b64decode(event["pcm"], validate=True)
            if event["sample_rate"] != rate or not block or len(block) % 2:
                raise ValueError("invalid PCM packet")
            pcm.extend(block)
            arrivals.append((elapsed, len(block) // 2))
            if on_audio:
                on_audio(block, start)
            if cancel and delayed_cancel is None and len(arrivals) == 1:
                worker.send(cancel_request)
    finally:
        if delayed_cancel is not None:
            delayed_cancel.cancel()
            delayed_cancel.join()
    if kind == "cancelled" and cancel:
        return {"terminal": kind, "samples_before_cancel": len(pcm) // 2, "elapsed_ms": elapsed}, None
    if kind == "error":
        raise SynthesisFailed(f"{prompt['id']}: {event}")
    if kind != "done" or not arrivals or event["samples"] != len(pcm) // 2:
        raise ValueError(f"synthesis failed for {prompt['id']}: {event}")
    duration = len(pcm) / (2 * rate)
    result = {
        "terminal": kind, "first_pcm_ms": arrivals[0][0], "done_ms": elapsed,
        "audio_seconds": duration, "rtf": elapsed / (1000 * duration),
        "chunks": len(arrivals), "sample_rate": rate, "arrivals_ms_and_samples": arrivals,
    }
    if delivery is not None:
        if "applied_delivery" not in event:
            raise ValueError("worker did not acknowledge the requested delivery")
        result["applied_delivery"] = event["applied_delivery"]
    result.update(acoustic_metrics(pcm, rate))
    offset = 0
    boundary_steps = []
    for _, count in arrivals[:-1]:
        offset += count * 2
        before = int.from_bytes(pcm[offset - 2:offset], "little", signed=True)
        after = int.from_bytes(pcm[offset:offset + 2], "little", signed=True)
        boundary_steps.append(abs(after - before))
    result["chunk_boundary_max_step_pcm"] = max(boundary_steps, default=None)
    result.update(playback_timing(arrivals, rate, prebuffer_ms, result["audible_sample"]))
    return result, pcm


def remember_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)


def paths_for_case(case, config_path, hashes):
    executable = (config_path.parent / case["executable"]).resolve()
    model = (config_path.parent / case["model"]).resolve()
    manifest = model / "pack.json" if model.is_dir() else model
    fields = json.loads(manifest.read_text(encoding="utf-8"))
    paths = [executable, manifest]
    reference = None
    for key in ("gpt", "sovits", "checkpoint", "reference_audio", "codec_weights", "denoiser_plan", "decoder_plan"):
        if isinstance(fields.get(key), str):
            file = (manifest.parent / fields[key]).resolve()
            paths.append(file)
            if key == "reference_audio":
                reference = file
    for profile in fields.get("reference_profiles", {}).values():
        if isinstance(profile, dict) and isinstance(profile.get("audio"), str):
            paths.append((manifest.parent / profile["audio"]).resolve())
    if case.get("reference_audio"):
        reference = (config_path.parent / case["reference_audio"]).resolve()
        paths.append(reference)
    paths.extend((config_path.parent / p).resolve() for p in case.get("files", []))
    for path in paths:
        if path not in hashes:
            hashes[path] = hash_file(path)
    return executable, model, reference, {str(p): hashes[p] for p in paths}


def summary(records):
    return {
        field: {"p50": statistics.median(values), "p95": percentile(values, 0.95)}
        for field in ("first_pcm_ms", "done_ms", "rtf", "estimated_audible_ms", "estimated_playback_gap_ms")
        if (values := [r[field] for r in records if r[field] is not None])
    }


def worker_command(case, executable, model):
    device = case.get("device", "cpu")
    command = [str(executable), "worker", str(model), "--device", device, *case.get("options", [])]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ALICE_NATIVE_TTS_")}
    env.update({k.upper() if os.name == "nt" else k: v for k, v in case.get("environment", {}).items()})
    return command, env


def stream_rate(ready):
    if ready.get("type") != "ready" or ready.get("channels") != 1 or ready.get("pcm_format") != "s16le":
        raise ValueError("worker did not announce mono s16le ready")
    rate = ready["model"]["sample_rate"]
    if not isinstance(rate, int) or rate <= 0:
        raise ValueError("invalid worker sample rate")
    return rate


def run_case(case, corpus, config, output, timeout, prebuffer, hashes):
    case_id = case["id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", case_id):
        raise ValueError("case ID must be a simple folder name")
    folder = output / case_id
    folder.mkdir()
    executable, model, reference, fingerprints = paths_for_case(case, config, hashes)
    chosen = [p for p in corpus if p["language"] in case["languages"] and
              ("prompt_ids" not in case or p["id"] in case["prompt_ids"])]
    if not chosen:
        raise ValueError("case has no supported prompts")
    selected = {prompt["id"]: prompt for prompt in chosen}
    latency_id = case.get("latency_prompt", chosen[0]["id"])
    cancel_id = case.get("cancel_prompt")
    if latency_id not in selected or (cancel_id is not None and cancel_id not in selected):
        raise ValueError("latency_prompt and cancel_prompt must name selected prompts")
    repeats = case.get("latency_repeats", 30)
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("latency_repeats must be a positive integer")
    device = case.get("device", "cpu")
    command, env = worker_command(case, executable, model)
    report = {
        "id": case_id, "command": command, "fingerprints_sha256": fingerprints,
        "languages": case["languages"], "reference_audio": str(reference) if reference else None,
        "sampling": case.get("sampling", {}), "environment": {
            k: v for k, v in case.get("environment", {}).items()
            if k.startswith("ALICE_NATIVE_TTS_") or k == "ORT_DYLIB_PATH"
        },
        "corpus": [], "corpus_errors": [], "latency": [],
    }
    resources = Resources(case.get("gpu", 0) if device != "cpu" else None)
    worker = None
    try:
        with (folder / "worker.log").open("w", encoding="utf-8") as log:
            started = time.perf_counter()
            worker = Worker(command, folder, env, log, timeout)
            resources.watch(worker.process.pid)
            ready = worker.receive()
            report["model_load_ms"] = (time.perf_counter() - started) * 1000
            rate = stream_rate(ready)
            report["model"] = ready["model"]
            if "delivery" in ready:
                report["delivery_capabilities"] = ready["delivery"]
            if "delivery" in case:
                report["requested_delivery"] = case["delivery"]
            index = 0

            def say(prompt, cancel=False):
                nonlocal index
                index += 1
                language = case.get("request_languages", {}).get(prompt["language"])
                return capture(worker, prompt, f"q{index}", language, rate, prebuffer,
                               cancel=cancel, cancel_after_ms=case.get("cancel_after_ms"),
                               delivery=case.get("delivery"))

            first = chosen[0]
            report["cold"], _ = say(first)
            report["cold"]["prompt_id"] = first["id"]
            seen = {(first["language"], first["text"])}
            for _ in range(case.get("warmups", 1)):
                say(first)
            for prompt in chosen:
                key = (prompt["language"], prompt["text"])
                first_seen = key not in seen
                seen.add(key)
                try:
                    row, pcm = say(prompt)
                except SynthesisFailed as error:
                    report["corpus_errors"].append({"id": prompt["id"], "error": str(error)})
                    continue
                wav = folder / (prompt["id"] + ".wav")
                remember_wav(wav, pcm, rate)
                report["corpus"].append({"prompt": prompt, "wav": wav.relative_to(output).as_posix(),
                                         "first_seen_text": first_seen, **row})
            print(f"{case_id}: {len(report['corpus'])}/{len(chosen)} corpus WAVs", flush=True)

            target = selected[latency_id]
            for _ in range(repeats):
                row, _ = say(target)
                report["latency"].append(row)
            report["latency_prompt"] = target["id"]
            report["latency_summary"] = summary(report["latency"])
            report["corpus_summary"] = summary(report["corpus"])
            cold_text = [row for row in report["corpus"] if row["first_seen_text"]]
            report["cold_text"] = {"count": len(cold_text), "summary": summary(cold_text)}
            report["repeat_unique_pcm_hashes"] = len({r["pcm_sha256"] for r in report["latency"]})
            if cancel_id is not None:
                target = selected[cancel_id]
                report["cancel"], _ = say(target, cancel=True)
                recovered, _ = say(first)
                report["recovered"] = recovered["terminal"] == "done"
                report["recovery_first_pcm_ms"] = recovered["first_pcm_ms"]
            worker.finish()
            cancel_completed = cancel_id is None or report["cancel"]["terminal"] == "cancelled"
            report["status"] = "passed" if not report["corpus_errors"] and cancel_completed else "partial"
    except (OSError, EOFError, ValueError, queue.Empty, StopIteration, subprocess.TimeoutExpired) as error:
        report.update(status="failed", error=str(error) or type(error).__name__)
    finally:
        if worker is not None:
            worker.close()
        report["resources"] = resources.finish()
        write_json(folder / "case.json", report)
    return report


def load_corpus(path=DEFAULT_CORPUS):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    ids = [row["id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", id) for id in ids):
        raise ValueError("corpus needs unique, filename-safe prompt IDs")
    return rows


def run(args):
    config = args.config.resolve()
    settings = json.loads(config.read_text(encoding="utf-8"))
    corpus = load_corpus(args.corpus)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = {"protocol": "mono PCM16 JSONL", "audibility_threshold_dbfs": -45,
               "playback_prebuffer_ms": args.prebuffer_ms, "config_sha256": hash_file(config),
               "corpus_sha256": hash_file(args.corpus), "cases": []}
    hashes = {}
    for case in settings["cases"]:
        print(f"Running {case['id']}", flush=True)
        try:
            report = run_case(case, corpus, config, output, args.timeout, args.prebuffer_ms, hashes)
        except (OSError, ValueError, KeyError) as error:
            report = {"id": case["id"], "status": "failed", "error": str(error)}
        results["cases"].append(report)
        write_json(output / "report.json", results)
        print(json.dumps({"case": case["id"], "status": report["status"], "error": report.get("error"),
                          "latency": report.get("latency_summary")}, ensure_ascii=False), flush=True)
    return int(not results["cases"] or any(r["status"] != "passed" for r in results["cases"]))


def normalize(text, language):
    text = unicodedata.normalize("NFKC", text).casefold()
    if language == "en":
        return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text)
    return [char for char in text if char.isalnum()]


def edits(reference, actual):
    row = list(range(len(actual) + 1))
    for i, left in enumerate(reference, 1):
        previous = row
        row = [i]
        for j, right in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
    return row[-1]


def score(args):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    def waveform(path):
        pcm, rate = sf.read(path, dtype="float32", always_2d=True)
        gcd = math.gcd(rate, 16000)
        return np.ascontiguousarray(resample_poly(pcm.mean(axis=1), 16000 // gcd, rate // gcd), dtype=np.float32)

    whisper = None
    speaker = None
    if args.whisper:
        # load_model also accepts a download name. Resolve an existing local file explicitly.
        if not args.whisper.is_file():
            raise ValueError("--whisper must point to a local checkpoint")
        import whisper as package
        whisper = package.load_model(str(args.whisper.resolve()), device=args.device)
    if args.speaker_model:
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4
        speaker = onnxruntime.InferenceSession(str(args.speaker_model.resolve()), options, providers=["CPUExecutionProvider"])

    root = args.report.resolve().parent
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = {"whisper": str(args.whisper) if whisper else None,
              "whisper_sha256": hash_file(args.whisper) if whisper else None,
              "speaker_model": str(args.speaker_model) if speaker else None,
              "speaker_model_sha256": hash_file(args.speaker_model) if speaker else None,
              "cases": []}
    for case in report["cases"]:
        if not case.get("corpus"):
            continue
        item = {"id": case["id"], "utterances": []}
        result["cases"].append(item)
        def embedding(pcm):
            return speaker.run(["sv_embedding"], {"audio": pcm[None, :]})[0].reshape(-1)
        reference = embedding(waveform(case["reference_audio"])) if speaker and case["reference_audio"] else None
        for row in case["corpus"]:
            prompt = row["prompt"]
            pcm = waveform(root / row["wav"])
            trial = {"id": prompt["id"], "language": prompt["language"], "wav": row["wav"]}
            if whisper:
                lang = prompt["language"]
                text = whisper.transcribe(pcm, language=lang, temperature=0.0,
                                          fp16=args.device.startswith("cuda"))["text"].strip()
                truth = normalize(prompt["text"], lang)
                trial.update(transcript=text, metric="WER" if lang == "en" else "CER",
                             errors=edits(truth, normalize(text, lang)), reference_units=len(truth))
            if reference is not None:
                vector = embedding(pcm)
                denominator = np.linalg.norm(reference) * np.linalg.norm(vector)
                if denominator > 0:
                    trial["speaker_cosine"] = float(np.dot(reference, vector) / denominator)
            item["utterances"].append(trial)
        write_json(root / "scores.json", result)
        print(f"Scored {case['id']}: {len(item['utterances'])} WAVs", flush=True)
    return 0


def radio_trial(command, env, fx, prompt, language, folder, timeout):
    with (folder / "worker.log").open("w", encoding="utf-8") as log:
        worker = Worker(command, folder, env, log, timeout)
        try:
            rate = stream_rate(worker.receive())
            capture(worker, prompt, "warmup", language, rate, 20)
            fx_command = [str(fx), "fx", "radio", "--sample-rate", str(rate)]
            with subprocess.Popen(fx_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as effect:
                processed = bytearray()
                output_arrivals = []
                first_input = []

                def read_pcm():
                    while block := effect.stdout.read1(8192):
                        received = time.perf_counter()
                        previous_samples = len(processed) // 2
                        processed.extend(block)
                        samples = len(processed) // 2 - previous_samples
                        if samples:
                            output_arrivals.append((received, samples))

                def feed_pcm(block, started):
                    if not first_input:
                        first_input.extend((time.perf_counter(), started))
                    effect.stdin.write(block)
                    effect.stdin.flush()

                reader = threading.Thread(target=read_pcm, daemon=True)
                reader.start()
                try:
                    source, original = capture(worker, prompt, "live", language, rate, 20, on_audio=feed_pcm)
                    effect.stdin.close()
                    exit_code = effect.wait(timeout=timeout)
                    reader.join(timeout=timeout)
                    if exit_code or reader.is_alive() or not output_arrivals or len(processed) != len(original):
                        raise ValueError("radio output did not match the live stream length")
                finally:
                    if effect.poll() is None:
                        effect.kill()
                        effect.wait()
                        reader.join()

            bypass = subprocess.run([str(fx), "fx", "off"], input=original, capture_output=True,
                                    check=True, timeout=timeout).stdout
            replay = subprocess.run(fx_command, input=original, capture_output=True,
                                    check=True, timeout=timeout).stdout
            if bypass != original or replay != processed or processed == original:
                raise ValueError("radio bypass or chunk invariance check failed")
            fx_metrics = acoustic_metrics(processed, rate)
            if fx_metrics["clipped_samples"]:
                raise ValueError("radio output clipped")
            if source["chunks"] < 2:
                raise ValueError("radio stream trial requires more than one model chunk")
            remember_wav(folder / "raw.wav", original, rate)
            remember_wav(folder / "radio.wav", processed, rate)
            worker.finish()
            arrivals = [((received - first_input[1]) * 1000, samples)
                        for received, samples in output_arrivals]
            fx_metrics.update(playback_timing(arrivals, rate, 20, fx_metrics["audible_sample"]))
            fx_metrics["arrivals_ms_and_samples"] = arrivals
            return {
                "status": "passed",
                "source": source,
                "radio": fx_metrics,
                "bypass_byte_identical": True,
                "chunking_byte_identical": True,
                "first_output_after_feed_ms": (output_arrivals[0][0] - first_input[0]) * 1000,
                "first_output_before_source_done": arrivals[0][0] < source["done_ms"],
            }
        finally:
            worker.close()


def live_radio(args):
    config = args.config.resolve()
    cases = {case["id"]: case for case in json.loads(config.read_text(encoding="utf-8"))["cases"]}
    prompt = next((p for p in load_corpus() if p["id"] == args.prompt), None)
    if prompt is None:
        raise ValueError(f"unknown corpus prompt {args.prompt}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    effect = args.effect.resolve()
    results = []
    for case_id in args.case:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", case_id):
            raise ValueError("case ID must be a simple folder name")
        folder = output / case_id
        folder.mkdir()
        case = cases[case_id]
        if prompt["language"] not in case["languages"]:
            raise ValueError(f"{case_id} does not declare support for {prompt['language']}")
        executable = (config.parent / case["executable"]).resolve()
        model = (config.parent / case["model"]).resolve()
        command, env = worker_command(case, executable, model)
        language = case.get("request_languages", {}).get(prompt["language"])
        try:
            result = radio_trial(command, env, effect, prompt, language, folder, args.timeout)
        except (OSError, EOFError, ValueError, queue.Empty, subprocess.SubprocessError) as error:
            result = {"status": "failed", "error": str(error) or type(error).__name__}
        results.append({"id": case_id, **result})
        write_json(output / "radio.json", {"prompt": prompt, "cases": results})
        print(f"{case_id}: {result['status']} {result.get('error', '')}", flush=True)
    return int(any(case["status"] != "passed" for case in results))


def blind(args):
    corpus = {prompt["id"]: prompt for prompt in load_corpus(args.corpus)}
    pairs = [(label, corpus[prompt], Path(left).resolve(strict=True), Path(right).resolve(strict=True))
             for label, prompt, left, right in args.pair]
    output = args.output.resolve()
    wavs = output / "audio"
    wavs.mkdir(parents=True, exist_ok=False)
    if args.reference_audio:
        shutil.copyfile(args.reference_audio, output / "speaker-reference.wav")
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    keys = []
    with (output / "ratings.csv").open("w", encoding="utf-8-sig", newline="") as file:
        ratings = csv.writer(file)
        ratings.writerow(["pair", "sample", "text", "naturalness_1_to_5", "emotion_fit_1_to_5",
                          "voice_similarity_1_to_5", "prosody_1_to_5", "pronunciation_1_to_5",
                          "radio_fit_1_to_5_if_relevant", "seam_or_noise_notes", "scene"])
        for index, (label, prompt, left, right) in enumerate(pairs, 1):
            pair_id = f"pair-{index:02d}"
            sources = [left, right]
            rng.shuffle(sources)
            entry = {"pair": pair_id, "label": label}
            for choice, path in zip(("A", "B"), sources):
                shutil.copyfile(path, wavs / f"{pair_id}-{choice}.wav")
                ratings.writerow([pair_id, choice, prompt["text"], "", "", "", "", "", "", "", prompt.get("scene", "")])
                entry[choice] = str(path)
            keys.append(entry)
    write_json(output / "answer-key.json", {"seed": args.seed, "pairs": keys})
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    measure = commands.add_parser("run")
    measure.add_argument("--config", type=Path, required=True)
    measure.add_argument("--output", type=Path, required=True)
    measure.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    measure.add_argument("--timeout", type=int, default=180)
    measure.add_argument("--prebuffer-ms", type=float, default=20)
    measure.set_defaults(action=run)
    compare = commands.add_parser("score")
    compare.add_argument("--report", type=Path, required=True)
    compare.add_argument("--whisper", type=Path)
    compare.add_argument("--speaker-model", type=Path)
    compare.add_argument("--device", default="cpu")
    compare.set_defaults(action=score)
    radio = commands.add_parser("radio", help="validate radio against live JSONL streams")
    radio.add_argument("--config", type=Path, required=True)
    radio.add_argument("--case", action="append", required=True)
    radio.add_argument("--effect", type=Path, required=True)
    radio.add_argument("--output", type=Path, required=True)
    radio.add_argument("--prompt", default="zh-long")
    radio.add_argument("--timeout", type=int, default=180)
    radio.set_defaults(action=live_radio)
    listen = commands.add_parser("blind", help="randomize local WAV pairs for human listening")
    listen.add_argument("--pair", nargs=4, metavar=("LABEL", "PROMPT_ID", "LEFT_WAV", "RIGHT_WAV"), action="append", required=True)
    listen.add_argument("--output", type=Path, required=True)
    listen.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    listen.add_argument("--reference-audio", type=Path, help="Optional same-voice anchor for reviewers")
    listen.add_argument("--seed", type=int, default=1234)
    listen.set_defaults(action=blind)
    args = parser.parse_args()
    if args.action == score and not (args.whisper or args.speaker_model):
        parser.error("score requires --whisper or --speaker-model")
    return args.action(args)


if __name__ == "__main__":
    sys.exit(main())
