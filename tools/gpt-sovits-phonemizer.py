"""Use an existing GPT-SoVITS installation for Japanese, Korean and Cantonese G2P."""

import json
from pathlib import Path
import sys

protocol = sys.stdout
sys.stdout = sys.stderr
sys.stdin.reconfigure(encoding="utf-8")
protocol.reconfigure(encoding="utf-8")


def reply(kind, **fields):
    print(json.dumps({"type": kind, **fields}), file=protocol, flush=True)


def main():
    json.loads(sys.stdin.readline())
    sys.path.insert(0, str(Path.cwd() / "GPT_SoVITS"))
    from text.cleaner import clean_text

    warmup = {"ja": "こんにちは。", "ko": "안녕하세요.", "yue": "你好呀。"}
    for language, text in warmup.items():
        if not clean_text(text, language, "v2")[0]:
            raise ValueError(f"{language} phonemizer returned no phones during startup")
    reply("ready")

    for line in sys.stdin:
        try:
            request = json.loads(line)
            language = request["language"]
            if language not in warmup:
                raise ValueError(f"unsupported phonemizer language {language}")
            phones, _, _ = clean_text(request["text"], language, "v2")
            reply("phonemes", phones=phones)
        except Exception as error:
            reply("error", message=str(error))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        reply("error", message=str(error))
