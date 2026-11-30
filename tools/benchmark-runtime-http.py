"""Measure the Alice PCM endpoint over a reused HTTP/1.1 connection."""

import argparse
import array
import hashlib
import http.client
import json
import math
from pathlib import Path
import sys
import time
import wave
from urllib.parse import urlsplit


METRICS = ("first_pcm_ms", "audible_ms", "complete_ms", "underrun_ms", "rtf")
THRESHOLD = 32768 * 10 ** (-45 / 20)


def percentile(samples, fraction):
    ordered = sorted(samples)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def audible_sample(pcm, rate):
    window = max(1, rate // 100)
    for start in range(0, len(pcm) - window + 1, window):
        samples = pcm[start:start + window]
        rms = math.sqrt(sum(sample * sample for sample in samples) / window)
        if rms >= THRESHOLD:
            return start + next(i for i, sample in enumerate(samples) if abs(sample) >= THRESHOLD)
    raise ValueError("speech output has no active 10 ms frame at -45 dBFS")


def request(connection, route, payload, prebuffer_ms, wav_path=None):
    start = time.perf_counter()
    connection.request("POST", route, payload, {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise ValueError(f"HTTP {response.status}: {response.read().decode(errors='replace')}")
    rate = int(response.getheader("X-Sample-Rate"))
    references = response.getheader("X-Reference-Profiles")
    if not response.chunked or rate <= 0 or response.getheader("X-PCM-Format") != "s16le":
        raise ValueError("response is missing the expected chunked PCM headers")

    audio = bytearray()
    arrivals = []
    while chunk := response.read1():
        before = len(audio) // 2
        stamp = (time.perf_counter() - start) * 1000
        audio.extend(chunk)
        arrivals.append((before, len(audio) // 2, stamp))
    complete = (time.perf_counter() - start) * 1000
    if not audio or len(audio) % 2:
        raise ValueError("PCM is empty or truncated")
    pcm = array.array("h")
    pcm.frombytes(audio)
    if sys.byteorder != "little":
        pcm.byteswap()

    first = arrivals[0][2]
    audible = audible_sample(pcm, rate)
    arrival = next(t for head, tail, t in arrivals if head <= audible < tail)
    end = first + prebuffer_ms
    underrun = 0
    for head, tail, stamp in arrivals:
        if tail > head:
            underrun = max(underrun, stamp - end)
            end = max(stamp, end) + (tail - head) * 1000 / rate
    duration = len(pcm) / rate
    if wav_path is not None:
        with wave.open(str(wav_path), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(audio)
    return {
        "first_pcm_ms": first,
        "audible_ms": max(arrival, first + audible * 1000 / rate),
        "complete_ms": complete,
        "underrun_ms": underrun,
        "rtf": complete / (duration * 1000),
        "audio_seconds": duration,
        "sample_rate": rate,
        "http_reads": len(arrivals),
        "pcm_sha256": hashlib.sha256(audio).hexdigest(),
        **({"reference_profiles": references.split(",")} if references else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    parser.add_argument("--text", required=True)
    parser.add_argument("--language")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--prebuffer-ms", type=float, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wav", type=Path, help="Save PCM from the first measured response")
    args = parser.parse_args()
    if args.runs <= 0 or args.warmups < 0 or args.prebuffer_ms < 0:
        parser.error("runs must be positive and warmups and prebuffer nonnegative")
    uri = urlsplit(args.url)
    if uri.scheme not in ("http", "https") or uri.hostname is None:
        parser.error("--url must be an HTTP or HTTPS service URL")

    cls = http.client.HTTPSConnection if uri.scheme == "https" else http.client.HTTPConnection
    connection = cls(uri.hostname, uri.port, timeout=120)
    route = uri.path.rstrip("/") + "/v1/audio/speech"
    options = {"input": args.text, "stream": True}
    if args.language:
        options["language"] = args.language
    payload = json.dumps(options).encode()
    try:
        connection.request("GET", uri.path.rstrip("/") + "/health")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"service is not ready (HTTP {response.status})")
        model = json.loads(response.read())
        for _ in range(args.warmups):
            request(connection, route, payload, args.prebuffer_ms)
        rows = [request(connection, route, payload, args.prebuffer_ms, args.wav)]
        rows.extend(request(connection, route, payload, args.prebuffer_ms) for _ in range(args.runs - 1))
    finally:
        connection.close()

    summary = {name: {f"p{pct}": percentile([row[name] for row in rows], pct / 100)
                      for pct in (50, 95)} for name in METRICS}
    report = {
        "health": model, "text": args.text, "warmups": args.warmups, "runs": args.runs,
        "prebuffer_ms": args.prebuffer_ms, "metrics": summary, "requests": rows,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"active": model["active"], "metrics": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
