"""Compare fixed, automatic and experimental reference conditions over HTTP.

The JSON input contains reference_audio and cases. Each case has id, text,
language, and variants with id, expected profile, and optional expression.
The outputs include timings, WAVs and the input for benchmark-speech-quality.py score.
"""

import argparse
import http.client
import json
from pathlib import Path
import re
import runpy
from urllib.parse import urlsplit

http_bench = runpy.run_path(str(Path(__file__).with_name("benchmark-runtime-http.py")))
request = http_bench["request"]
percentile = http_bench["percentile"]
metrics = http_bench["METRICS"]


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise ValueError(f"invalid case or variant ID {value!r}")
    return value


def compare(connection, route, case, output, repeats, prebuffer):
    case_id = identifier(case["id"])
    variants = case["variants"]
    ids = [identifier(variant["id"]) for variant in variants]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("each case needs distinct variant IDs")
    audio = {}
    rows = {variant: [] for variant in ids}
    requests = {}
    for variant in variants:
        fields = {"input": case["text"], "language": case["language"], "stream": True}
        if "expression" in variant:
            fields["expression"] = variant["expression"]
        requests[variant["id"]] = json.dumps(fields).encode()

    # Warm each condition once, then reverse the order on alternate laps.
    for lap in range(-1, repeats):
        order = variants if lap % 2 == 0 else reversed(variants)
        for variant in order:
            name = variant["id"]
            wav = output / f"{case_id}-{name}.wav" if lap == 0 else None
            result = request(connection, route, requests[name], prebuffer, wav)
            if result.get("reference_profiles") != [variant["profile"]]:
                raise ValueError(f"{case_id}/{name}: unexpected selection {result.get('reference_profiles')}")
            if lap >= 0:
                rows[name].append(result)
            if wav is not None:
                audio[name] = {
                    "prompt": {key: case[key] for key in ("text", "language")} | {"id": name},
                    "wav": wav.name,
                }

    return {
        "id": case_id, "text": case["text"], "language": case["language"],
        "variants": {
            name: {
                "requests": rows[name],
                "metrics": {
                    key: {f"p{pct}": percentile([row[key] for row in rows[name]], pct / 100)
                          for pct in (50, 95)}
                    for key in (*metrics, "audio_seconds")
                },
            }
            for name in ids
        },
    }, list(audio.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--prebuffer-ms", type=float, default=20)
    args = parser.parse_args()
    if args.runs < 1 or args.prebuffer_ms < 0:
        parser.error("runs must be positive and prebuffer must be nonnegative")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    reference = args.config.parent / config["reference_audio"]
    if not reference.is_file():
        parser.error("reference_audio must point to an existing WAV")
    ids = [case["id"] for case in config["cases"]]
    if len(set(ids)) != len(ids) or not ids:
        parser.error("provide at least one case and use distinct case IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    uri = urlsplit(args.url)
    if uri.scheme not in ("http", "https") or uri.hostname is None:
        parser.error("--url must be an HTTP or HTTPS service URL")
    cls = http.client.HTTPSConnection if uri.scheme == "https" else http.client.HTTPConnection
    connection = cls(uri.hostname, uri.port, timeout=120)
    path = uri.path.rstrip("/")
    report = {"runs": args.runs, "prebuffer_ms": args.prebuffer_ms, "cases": []}
    scores = {"cases": []}
    try:
        connection.request("GET", path + "/health")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"service is not ready (HTTP {response.status})")
        report["health"] = json.loads(response.read())
        for case in config["cases"]:
            result, corpus = compare(connection, path + "/v1/audio/speech", case, args.output,
                                     args.runs, args.prebuffer_ms)
            report["cases"].append(result)
            scores["cases"].append({"id": case["id"], "reference_audio": str(reference.resolve()),
                                    "corpus": corpus})
            print(f"Captured {case['id']}", flush=True)
    finally:
        connection.close()
    for file, data in [("reference-ab.json", report), ("score-input.json", scores)]:
        (args.output / file).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    main()
