"""Run the GPT-SoVITS preparation and fine-tuning stages for an Alice job."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac"}
LANGUAGES = {"ZH", "EN", "JA", "KO", "YUE"}
MODELS = Path("GPT_SoVITS/pretrained_models")
CONFIGS = Path("GPT_SoVITS/configs")


def write_json(path, values):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def audio_files(source, extensions):
    if source.is_file() and source.suffix.lower() in extensions:
        return [source]
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in extensions)
        if files:
            return files
    raise ValueError(f"No supported audio files in {source}")


def labels_text(rows):
    return "".join("|".join(row) + "\n" for row in rows)


def slice_audio(spec, job, stage, upstream):
    import numpy as np
    from scipy.io.wavfile import write as write_wav

    sys.path.insert(0, str(upstream))
    from tools.my_utils import load_audio
    from tools.slicer2 import Slicer

    stage("slice")
    sources = audio_files(Path(spec["source"]), AUDIO_EXTENSIONS)
    clips = job / "clips"
    clips.mkdir()
    slicer = Slicer(
        sr=32000, threshold=spec["threshold"], min_length=spec["min_length"],
        min_interval=300, hop_size=10, max_sil_kept=500,
    )
    rows = []
    for source in sources:
        audio = load_audio(str(source), 32000)
        for chunk, _, _ in slicer.slice(audio):
            # Keep each training clip inside the upstream duration limits.
            for offset in range(0, len(chunk), 30 * 32000):
                samples = chunk[offset:offset + 30 * 32000]
                if len(samples) < 19201 or not np.isfinite(samples).all():
                    continue
                peak = float(np.abs(samples).max())
                if peak < 1e-4:
                    continue
                name = f"clip-{len(rows) + 1:06}.wav"
                write_wav(str(clips / name), 32000, np.rint(samples * (29490 / peak)).astype(np.int16))
                rows.append({"file": name, "source": source.name, "seconds": len(samples) / 32000})
        print(f"Sliced {source.name}: {len(rows)} clips so far")
    if not rows:
        raise ValueError("No non-silent speech clips at least 0.6 seconds long")
    return {"audio_dir": str(clips), "clips": rows,
            "labels": labels_text((r["file"], "speaker", spec["language"], "") for r in rows)}


def transcribe(spec, job, stage, upstream):
    stage("transcribe")
    from faster_whisper import WhisperModel

    clips = Path(spec["audio_dir"])
    files = audio_files(clips, {".wav"})
    model_dir = upstream / "tools/asr/models/faster-whisper-large-v3-turbo"
    if not (model_dir / "model.bin").is_file():
        raise ValueError(f"Install the local faster-whisper large-v3-turbo model in {model_dir}")
    model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", local_files_only=True)
    rows = []
    for clip in files:
        language = None if spec["language"] == "AUTO" else spec["language"].lower()
        segments, info = model.transcribe(str(clip), language=language, beam_size=5, vad_filter=True)
        language = (language or info.language).upper()
        text = " ".join(" ".join(s.text.split()) for s in segments).strip().replace("|", " ")
        rows.append((clip.name, "speaker", language, text))
        print(f"Transcribed {len(rows)}/{len(files)}: {clip.name}")
    labels = labels_text(rows)
    path = job / "draft.list"
    path.write_text(labels, encoding="utf-8")
    return {"audio_dir": str(clips), "labels": labels, "labels_path": str(path)}


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty file: {path}")
    return path


def stage_labels(spec, job):
    import soundfile as sf

    root = Path(spec["audio_dir"]).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Audio directory required: {root}")
    staged = job / "clips"
    staged.mkdir()
    rows, seen = [], set()
    for index, raw in enumerate(spec["labels"].lstrip("\ufeff").splitlines(), 1):
        if not raw.strip():
            continue
        fields = [part.strip() for part in raw.split("|")]
        if len(fields) != 4 or not all(fields):
            raise ValueError(f"Line {index}: expected audio file|speaker|language|transcript")
        path, speaker, language, text = fields
        language = language.upper()
        if language == "JP":
            language = "JA"
        if language not in LANGUAGES or any(c in raw for c in ("\t", "\x00")):
            raise ValueError(f"Line {index}: use ZH, EN, JA, KO or YUE and avoid tab characters")
        clip = (root / path).resolve()
        # Lists imported from another machine often contain an old absolute path.
        if Path(path).is_absolute() and (root not in clip.parents or not clip.is_file()):
            clip = (root / Path(path).name).resolve()
        if root not in clip.parents or clip.suffix.lower() != ".wav" or not clip.is_file():
            raise ValueError(f"Line {index}: WAV file unavailable inside the audio directory: {path}")
        if clip in seen:
            raise ValueError(f"Line {index}: duplicate audio file: {path}")
        seen.add(clip)
        info = sf.info(str(clip))
        if not math.isfinite(info.duration) or not 0.6 < info.duration < 54:
            raise ValueError(f"Line {index}: duration must be between 0.6 and 54 seconds")
        name = f"clip-{len(rows) + 1:06}.wav"
        shutil.copyfile(clip, staged / name)
        rows.append((name, speaker, language, text))
    if len(rows) < 2:
        raise ValueError("Supply at least two different labelled WAV clips")
    path = job / "dataset.list"
    path.write_text(labels_text(rows), encoding="utf-8")
    return path, staged, rows


def command(upstream, script, *args, env=None):
    # The bundled Windows interpreter ignores PYTHONPATH. Explicitly add the
    # same source directories when launching each upstream entry point.
    launcher = (
        "import runpy, sys; "
        "upstream, entry, *args = sys.argv[1:]; "
        "sys.path[:0] = [upstream + '/GPT_SoVITS', upstream]; "
        "sys.argv = [entry, *args]; runpy.run_path(entry, run_name='__main__')"
    )
    subprocess.run(
        [sys.executable, "-B", "-s", "-X", "utf8", "-c", launcher,
         str(upstream), str(upstream / script), *map(str, args)],
        cwd=upstream, env=env, check=True,
    )


def gpu_env(spec, upstream, version):
    env = os.environ.copy()
    env.update(
        version=version, _CUDA_VISIBLE_DEVICES=str(spec["gpu"]), CUDA_VISIBLE_DEVICES=str(spec["gpu"]),
    )
    # Fail at device selection, before an upstream script silently falls back to CPU.
    subprocess.run(
        [sys.executable, "-B", "-s", "-c",
         "import torch; torch.empty(1, device='cuda'); print(torch.cuda.get_device_name(0))"],
        cwd=upstream, env=env, check=True,
    )
    return env


def model_assets(upstream, version):
    root = upstream / MODELS
    config = require_file(upstream / CONFIGS / f"s2{version}.json")
    return root, config, require_file(root / "v2Pro" / f"s2G{version}.pth")


def prepare(spec, job, stage, upstream):
    stage("validate")
    labels, clips, rows = stage_labels(spec, job)
    version = spec["family"]
    pretrained, config, generator = model_assets(upstream, version)
    hubert = require_file(pretrained / "chinese-hubert-base/config.json").parent
    bert = require_file(pretrained / "chinese-roberta-wwm-ext-large/config.json").parent
    sv = require_file(pretrained / "sv/pretrained_eres2netv2w24s4ep4.ckpt")
    env = gpu_env(spec, upstream, version)
    data = job / "dataset"
    data.mkdir()
    env.update(
        inp_text=str(labels), inp_wav_dir=str(clips), exp_name=job.name, opt_dir=str(data),
        i_part="0", all_parts="1", is_half="True", bert_pretrained_dir=str(bert),
        cnhubert_base_dir=str(hubert), sv_path=str(sv), s2config_path=str(config),
        pretrained_s2G=str(generator),
    )
    stages = [
        ("phonemes", "1-get-text.py"), ("hubert", "2-get-hubert-wav32k.py"),
        ("speaker", "2-get-sv.py"), ("semantic", "3-get-semantic.py"),
    ]
    for name, entry in stages:
        stage(name)
        command(upstream, f"GPT_SoVITS/prepare_datasets/{entry}", env=env)
    stage("verify")
    phonemes = require_file(data / "2-name2text-0.txt").read_text(encoding="utf-8")
    semantics = require_file(data / "6-name2semantic-0.tsv").read_text(encoding="utf-8")
    text_names = {r.split("\t", 1)[0] for r in phonemes.splitlines() if len(r.split("\t")) == 4}
    semantic_names = {r.split("\t", 1)[0] for r in semantics.splitlines() if "\t" in r}
    for clip, _, language, _ in rows:
        if clip not in text_names or clip not in semantic_names:
            raise ValueError(f"Prep skipped {clip}. Review the transcript and the job log.")
        require_file(data / "4-cnhubert" / f"{clip}.pt")
        require_file(data / "5-wav32k" / clip)
        require_file(data / "7-sv_cn" / f"{clip}.pt")
        if language == "ZH":
            require_file(data / "3-bert" / f"{clip}.pt")
    (data / "2-name2text.txt").write_text(phonemes, encoding="utf-8")
    (data / "6-name2semantic.tsv").write_text(f"item_name\tsemantic_audio\n{semantics}\n", encoding="utf-8")
    return {"family": version, "dataset": str(data), "clip_count": len(rows), "labels_path": str(labels)}


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    return target


def train(spec, job, stage, upstream):
    import yaml

    stage("configure")
    dataset_job = job.parent / spec["dataset_id"]
    prepared = json.loads(require_file(dataset_job / "report.json").read_text(encoding="utf-8"))
    version = prepared["family"]
    options = spec["options"]
    env = gpu_env(spec, upstream, version)
    env.update(hz="25hz", USE_LIBUV="0")
    pretrained, config, generator = model_assets(upstream, version)
    data = job / "dataset"
    shutil.copytree(dataset_job / "dataset", data, copy_function=link_or_copy)
    weights = job / "weights"
    weights.mkdir()
    mixed = options["precision"] == "mixed"
    partial = {"family": version, "weights_dir": str(weights), "sovits": [], "gpt": []}
    if options["stages"] in {"both", "sovits"}:
        stage("sovits")
        s2 = json.loads(config.read_text(encoding="utf-8"))
        (data / f"logs_s2_{version}").mkdir()
        s2["train"].update(
            batch_size=options["sovits_batch"], epochs=options["sovits_epochs"], fp16_run=mixed,
            text_low_lr_rate=0.4, pretrained_s2G=str(generator),
            pretrained_s2D=str(require_file(pretrained / "v2Pro" / f"s2D{version}.pth")),
            if_save_latest=True, if_save_every_weights=True, save_every_epoch=options["save_interval"],
            gpu_numbers=str(spec["gpu"]), grad_ckpt=False, lora_rank=32,
        )
        s2["data"]["exp_dir"] = str(data)
        s2["model"]["version"] = version
        s2.update(s2_ckpt_dir=str(data), save_weight_dir=str(weights), name=options["name"], version=version)
        out = job / "sovits.json"
        out.write_text(json.dumps(s2, indent=2), encoding="utf-8")
        command(upstream, "GPT_SoVITS/s2_train.py", "--config", out, env=env)
        partial["sovits"] = [str(p) for p in sorted(weights.glob("*.pth")) if p.stat().st_size]
        if not partial["sovits"]:
            raise ValueError("SoVITS exited without creating a voice checkpoint")
        write_json(job / "report.json", partial)

    if options["stages"] in {"both", "gpt"}:
        stage("gpt")
        s1 = yaml.safe_load(require_file(upstream / CONFIGS / "s1longer-v2.yaml").read_text(encoding="utf-8"))
        s1["train"].update(
            batch_size=options["gpt_batch"], epochs=options["gpt_epochs"],
            precision="16-mixed" if mixed else "32", save_every_n_epoch=options["save_interval"],
            if_save_every_weights=True, if_save_latest=True, if_dpo=options["dpo"],
            half_weights_save_dir=str(weights), exp_name=options["name"],
        )
        s1["data"]["num_workers"] = 2
        s1.update(
            pretrained_s1=str(require_file(pretrained / "s1v3.ckpt")),
            train_semantic_path=str(data / "6-name2semantic.tsv"),
            train_phoneme_path=str(data / "2-name2text.txt"),
            output_dir=str(job / "logs_s1"),
        )
        out = job / "gpt.yaml"
        out.write_text(yaml.safe_dump(s1, allow_unicode=False), encoding="utf-8")
        command(upstream, "GPT_SoVITS/s1_train.py", "--config_file", out, env=env)
        partial["gpt"] = [str(p) for p in sorted(weights.glob("*.ckpt")) if p.stat().st_size]
        if not partial["gpt"]:
            raise ValueError("GPT exited without creating a voice checkpoint")
    return partial


def main():
    job, upstream = (Path(arg) for arg in sys.argv[1:])
    actions = {"slice": slice_audio, "transcribe": transcribe, "prepare": prepare, "train": train}
    if sys.stdin.readline() != "\n":
        raise RuntimeError("Training supervisor closed before starting the job")
    spec = json.loads((job / "request.json").read_text(encoding="utf-8"))
    completed = []
    previous = None

    def stage(name):
        nonlocal previous
        if previous is not None:
            completed.append(previous)
        write_json(job / "progress.json", {"stage": name, "completed": completed})
        previous = name
        print(f"\n[alice-training] {name}", flush=True)

    try:
        report = actions[spec["action"]](spec, job, stage, upstream)
        write_json(job / "report.json", report)
        if previous is not None:
            completed.append(previous)
        write_json(job / "progress.json", {"stage": None, "completed": completed})
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
