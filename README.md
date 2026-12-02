<div align="center">

# Alice Native TTS

**Local speech synthesis for the command line and your applications.**

[Download v0.2.0](https://github.com/mrickjin4698-del/alice-native-tts/releases/tag/v0.2.0) · [Quick start](#quick-start) · [Local voice training](#local-voice-training) · [Integration](#integration) · [Benchmarks](#benchmarks) · [Project comparison](#project-comparison) · [简体中文](README.zh-CN.md)

</div>

Alice Native TTS is a Rust speech inference runtime and a standalone `alice-tts` tool. Generate WAV files, pipe PCM to FFmpeg, or load a voice once and stream speech to a desktop app, agent, or game.

The native v2Pro and v2ProPlus paths read original GPT-SoVITS `.ckpt` and `.pth` files with shared frontend assets. FP32 is the default, and CUDA FP16 is opt-in. On Windows x64, v2ProPlus can run all inference stages on TensorRT. v3, v4, V5 Turbo, and V5 Dev use prepared ABI-2 packs. [Model setup](docs/standalone.md) · [v2ProPlus TensorRT](docs/native-v2proplus-tensorrt.md)

Applications can use HTTP, incremental WebSocket, a persistent JSONL subprocess, or Rust PCM callbacks. Tagged reference selection, reference feature caching, and per-utterance delivery controls are available for supported voices. [Runtime API](docs/runtime-api.md) · [Speech direction](docs/speech-runtime-r1-r2.md#r2-表达控制) · [Reference library](docs/reference-intelligence.md)

Both Windows v0.2.0 editions include the local training UI for v2Pro and v2ProPlus. They also include Kokoro v1.1 for Mandarin, English and mixed-language speech with preset voices. [Local voice training](#local-voice-training) · [Kokoro quick start](#kokoro-v11)

## Quick start

### Install

**Windows x64 · v0.2.0** · [CPU ZIP](https://github.com/mrickjin4698-del/alice-native-tts/releases/download/v0.2.0/alice-tts-v0.2.0-windows-x64-cpu.zip) · [CUDA 13 ZIP](https://github.com/mrickjin4698-del/alice-native-tts/releases/download/v0.2.0/alice-tts-v0.2.0-windows-x64-cuda13.zip) · [SHA256SUMS.txt](https://github.com/mrickjin4698-del/alice-native-tts/releases/download/v0.2.0/SHA256SUMS.txt)

Choose the CPU ZIP for CPU inference or the CUDA 13 ZIP for inference on a compatible NVIDIA GPU. Both require the x64 Visual C++ runtime. GPU inference also requires a compatible NVIDIA driver and the CUDA 13 and cuDNN 9 runtime DLLs on `PATH`. [Release notes](https://github.com/mrickjin4698-del/alice-native-tts/releases/tag/v0.2.0) · [Windows prerequisites](docs/standalone.md)

Compare the downloaded ZIP’s SHA256 with its entry in `SHA256SUMS.txt`. Extract the entire ZIP, keep the DLLs beside `alice-tts.exe`, and open PowerShell in that directory. The version command should print `alice-tts 0.2.0`.

```powershell
$Alice = '.\alice-tts.exe'
& $Alice --version
```

<details>
<summary>Build from source on Windows</summary>

Install stable Rust and the Windows MSVC build tools. This command builds the checkpoint CLI, server and training UI. For a build with Kokoro, follow the sherpa-onnx library setup and add the `kokoro` feature. [Kokoro build instructions](docs/kokoro.md)

```powershell
git clone https://github.com/mrickjin4698-del/alice-native-tts.git
cd alice-native-tts
cargo build --locked --release --bin alice-tts --features raw-checkpoint,server,pack-tools
$Alice = './target/release/alice-tts.exe'
```

</details>

### Kokoro v1.1

Download the bilingual FP32 model bundle separately and extract the entire `kokoro-multi-lang-v1_1` directory beside `alice-tts.exe`. Keep its voice and language files together. [Download the Kokoro v1.1 model](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2)

Save this as `kokoro.json` in the same directory as the executable. `model_dir` is relative to the JSON file, and `speaker` selects a preset voice.

```json
{
  "schema_version": 1,
  "family": "kokoro",
  "model_dir": "./kokoro-multi-lang-v1_1",
  "model_file": "model.onnx",
  "speaker": 0
}
```

```powershell
.\alice-tts.exe synthesize .\kokoro.json --text '你好，this is Alice.' --output .\kokoro.wav
```

Play `kokoro.wav` to hear the result. Both Windows editions run Kokoro on CPU and write 24 kHz mono audio. [Voice and thread settings](docs/kokoro.md)

### Synthesize a WAV

Create `voice.json` and replace the paths and transcript with your own model files and a 3–10 second reference WAV. Paths are relative to the manifest. Provide compatible shared frontend assets in `native_assets`. An existing ABI-1 v2Pro pack can supply those assets. [Checkpoint fields and required assets](docs/standalone.md#v2pro-和-v2proplus-原始权重直读)

```json
{
  "schema_version": 1,
  "family": "v2Pro",
  "gpt": "./weights/s1v3.ckpt",
  "sovits": "./weights/s2Gv2Pro.pth",
  "native_assets": "./shared-v2pro-assets",
  "reference_audio": "./reference.wav",
  "reference_text": "Hello, this is the voice I want to use for local speech synthesis.",
  "reference_language": "en"
}
```

```powershell
& $Alice inspect ./voice.json
& $Alice synthesize ./voice.json --text 'Hello from Alice.' --output ./speech.wav
```

For v2ProPlus, set `family` to `v2ProPlus` and point `sovits` to the matching v2ProPlus weights. A compatible directory containing `pack.json` can also be passed as the model argument. [ABI-1 packing](docs/standalone.md#原生-abi-1-打包) · [ABI-2 export](docs/native-diffusion.md)

<details>
<summary>CUDA build on Windows x64</summary>

For the CUDA source build, set `ORT_DYLIB_PATH` to a CUDA-enabled ONNX Runtime DLL and add the matching CUDA and cuDNN DLL directories to `PATH`. For the CUDA release archive, use the supplied ONNX Runtime DLL and choose `--device cuda`. Set `"native_precision": "fp16"` in the manifest to opt into mixed-precision inference. [CUDA setup](docs/standalone.md#cuda-直读)

```powershell
cargo build --locked --release --bin alice-tts --features raw-checkpoint,r1-cuda-ep,server,pack-tools
& $Alice synthesize ./voice.json --device cuda --text 'Hello from Alice.' --output ./speech-cuda.wav
```

</details>

### Native TensorRT 11 GPT (Windows x64)

Configure `ALICE_TRT_HOME`, `ALICE_CUDA_HOME`, `ALICE_CUDA_NVCC_HOME`, `ORT_DYLIB_PATH` and the runtime DLL paths before building. With a v2ProPlus checkpoint manifest, `tensor_rt_native` binds tensors from the original checkpoints and builds engines in memory. For V5, follow the guide for the prepared ABI-2 package and engine files. [SDK and DLL setup](docs/native-v2proplus-tensorrt.md#构建和启动) · [ABI-2 TensorRT engines](docs/performance-native-diffusion-tensorrt.md)

```powershell
cargo build --locked --release --bin alice-tts --features raw-checkpoint,server,r2-trt-native-cuda-vits
& $Alice serve ./voice-v2proplus.json --device tensor_rt_native
```

## Local voice training

Open PowerShell in the directory containing the extracted `alice-tts.exe`. Both ZIPs include `train-ui`. Training uses a local GPT-SoVITS installation with the matching v2Pro or v2ProPlus pretrained weights, CUDA-enabled PyTorch, and FFmpeg. Replace the two paths below with the GPT-SoVITS installation and a writable training output directory. Alice uses `runtime/python.exe` in the installation by default. Pass `--python` to select another local training interpreter.

```powershell
.\alice-tts.exe train-ui --gpt-sovits-root 'D:\GPT-SoVITS' --training-root 'D:\Alice-Training'
```

Keep the process running and open the local address printed in PowerShell. The default port is 8091. The task monitor shows progress, logs and output paths. You can switch steps without losing the current form entries. [Open the training UI](http://127.0.0.1:8091/)

1. **Slice audio (音频切片).** Enter a recording or folder path and start slicing. Click **标注切片** in the completed task to listen to individual clips. With existing WAV files, go straight to data preparation.
2. **Prepare data (数据准备).** Import a UTF-8 GPT-SoVITS `.list` or enter one `filename|speaker|language|transcript` line per WAV. With the local faster-whisper model installed, you can also generate transcripts and correct them in the UI. Select the model family and GPU, then prepare the dataset.
3. **Train the model (模型训练).** Click **配置模型训练** in the completed preparation task to select its dataset in the training form. Choose SoVITS, GPT, or both, then set epochs and batch sizes. Training defaults to mixed FP16 and also supports FP32.

Each training job writes its checkpoints under `weights` in its own job directory. Set `gpt` to the trained `.ckpt` and `sovits` to the matching `.pth` in your voice manifest. Supply a reference WAV, its transcript, and the shared frontend assets. Rust reads the original checkpoints directly and defaults to FP32 inference. A six-clip smoke test completed both training stages for each family and produced 32 kHz audio through Rust CUDA. [Training guide](docs/local-training.md) · [Checkpoint manifest](docs/standalone.md#v2pro-和-v2proplus-原始权重直读)

## Integration

| Entry point | Use |
| --- | --- |
| `alice-tts synthesize MODEL` | Write a WAV or pipe binary WAV or PCM. `--text-file -` reads UTF-8 through EOF. |
| `alice-tts worker MODEL` | Keep the model loaded in a JSONL subprocess. Read PCM events and cancel by request ID. |
| `alice-tts serve MODEL` | Serve WAV, streaming PCM, incremental text over WebSocket, and model or voice discovery. |
| `alice_native_tts::session` | Load a Rust `Session` and receive mono PCM16 in a callback. |

### Pipe PCM to FFmpeg

PowerShell 7.4 and later preserve binary data in native pipelines. The example uses the 32 kHz output of v2Pro or v2ProPlus. Use the model's reported sample rate when switching models. Diagnostics go to stderr when stdout carries audio. [Pipe examples](docs/standalone.md#命令行管道)

```powershell
& $Alice synthesize ./voice.json --text-file ./input.txt --output - --format s16le |
  ffmpeg -f s16le -ar 32000 -ac 1 -i pipe:0 ./speech.flac
```

### Serve speech over HTTP

Both v0.2.0 Windows packages include the HTTP and incremental WebSocket server. Supported voices also accept per-request `delivery` controls.

Start the service in one terminal. Its loopback web UI can play audio and download WAV. [Open the local UI](http://127.0.0.1:8090/)

```powershell
& $Alice serve ./voice.json --bind 127.0.0.1:8090
```

In another terminal, request a WAV.

```powershell
'{"input":"Hello from Alice.","response_format":"wav"}' | Set-Content -Encoding ascii ./request.json
curl.exe -sS --fail -H 'Content-Type: application/json' --data-binary '@request.json' http://127.0.0.1:8090/v1/audio/speech --output ./http.wav
```

Set `"stream":true` for mono signed 16-bit little-endian PCM. Read `X-Sample-Rate` for playback. `GET /health` reports the active voice and `/tts` accepts GPT-SoVITS-style requests. [Endpoints and formats](docs/runtime-api.md#http-speech)

<details>
<summary>JSONL, incremental WebSocket, and Python client</summary>

Run `& $Alice worker ./voice.json` and send one JSON object per line to stdin. The first `ready` event reports the sample rate and supported `delivery` controls. A synthesis emits base64 PCM in `audio` events and finishes with a terminal event. [JSONL contract](docs/standalone.md#jsonl-协议)

```jsonl
{"op":"synthesize","request_id":"hello","text":"Hello from Alice.","language":"en"}
```

Connect to `ws://127.0.0.1:8090/v1/audio/sessions/ws` for incremental text. Send these JSON messages in order and receive binary PCM as clauses become ready. [WebSocket contract](docs/runtime-api.md#incremental-text-over-websocket)

```jsonl
{"op":"start","request_id":"conversation-1"}
{"op":"append","text":"Hello from Alice."}
{"op":"finish"}
```

The Python client can call the same server.

```powershell
python -m pip install ./clients/python
```

```python
from pathlib import Path
from alice_tts import Client

with Client("http://127.0.0.1:8090") as client:
    Path("client.wav").write_bytes(client.synthesize("Hello from Alice."))
```

</details>

## Benchmarks

### V5 Turbo convolution settings on ORT CUDA

On Windows 11 with an RTX 5070 Ti and ONNX Runtime 1.30.0, both workers used the same V5 Turbo pack, reference WAV, Mandarin short text, and seed 1234. Full synthesis used four FP16 diffusion steps. After three warmups per worker, request order alternated across 30 pairs. Times are in milliseconds. Audible onset and playback gaps are estimates with 20 ms of prebuffering.

| Convolution setting | First PCM P50 / P95 | Audible P50 / P95 | Total P50 / P95 | Playback gap P95 |
| --- | ---: | ---: | ---: | ---: |
| Default (exhaustive search) | 897.8 / 1,721.6 | 1,117.8 / 1,941.6 | 1,899.5 / 3,244.9 | 160.9 |
| `decode_default` (feature extractor and vocoder) | 594.7 / 1,376.1 | 814.7 / 1,596.1 | 1,448.8 / 2,640.0 | 0.0 |

To opt in, set `$env:ALICE_NATIVE_TTS_DIFFUSION_CUDA_CONV = 'decode_default'` in PowerShell before starting the CUDA worker. Median first PCM fell 33.8% and median total time fell 23.7%. Chunk lengths matched on all three quality prompts. Relative waveform L2 differences ranged from 3.77% to 5.25%. Listening quality still needs a human comparison. [V5 convolution audit](docs/performance-v5-cuda-convolution.md)

### Kokoro v1.1 on CPU

On a Core Ultra 9 285K running Windows 11, a sherpa-onnx 2.0.3 JSONL worker repeated the same Mandarin short text 30 times per configuration after three warmups. All runs used preset voice 0, speed 1.0, and one sentence per chunk. Times are in milliseconds. Audible onset and playback gaps use the same 20 ms prebuffer estimate.

| CPU configuration | First PCM P50 / P95 | Audible P50 / P95 | Total P50 / P95 | Playback gap P95 | Sampled peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32, 2 threads | 762.5 / 777.0 | 832.5 / 847.0 | 762.6 / 777.1 | 0.0 | 683 |
| FP32, 8 threads | 329.7 / 364.0 | 399.7 / 434.0 | 329.9 / 364.2 | 0.0 | 684 |
| INT8, 8 threads | 1,239.5 / 1,397.1 | 1,309.5 / 1,467.1 | 1,239.6 / 1,397.2 | 0.0 | 499 |

With the same FP32 weights, eight threads cut median total time by 56.7% and reduced median RTF from 0.365 to 0.158. The default uses up to eight available logical processors. Set `threads` in the Kokoro manifest to tune it for your CPU. INT8 used less memory and took longer to synthesize on this machine. Whisper transcribed both FP32 configurations’ short Mandarin and long English samples correctly. On the long Mandarin sample, Whisper counted 14 edits in 41 characters, including simplified/traditional character differences. [Kokoro measurements and audio checks](docs/kokoro.md#性能实测)

### R1 warmed JSONL baseline

Windows 11, Core Ultra 9 285K, RTX 5070 Ti 16 GB, ORT 1.30.0 with CUDA 13, and TensorRT 11.2.1. After warmup, each configuration processed the same short Mandarin request 30 times with seed 1234. Within a V5 model, the full and prefix modes used the same pack and reference. Latencies start at request submission. Audible onset and cumulative playback gaps use a 20 ms prebuffer. RTF is wall time divided by output audio duration. [R1 protocol, cold starts, cancellation, and quality metrics](docs/speech-runtime-r1-r2.md#r1-质量基线)

| Model and runtime | First PCM P50 / P95 (ms) | Audible P50 (ms) | Total P50 / P95 (ms) | RTF P50 | Playback gap P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2Pro · ORT CUDA FP32 | 275.1 / 357.3 | 315.1 | 1,084.4 / 1,250.6 | 0.277 | 0.0 |
| v2ProPlus · ORT CUDA FP32 | 255.1 / 341.0 | 295.1 | 1,037.1 / 1,170.1 | 0.266 | 0.0 |
| v2ProPlus · TensorRT FP32 | 101.7 / 136.5 | 141.7 | 435.4 / 509.6 | 0.112 | 0.0 |
| V5 Turbo · ORT CUDA, full | 876.5 / 1,179.8 | 1,096.5 | 1,830.2 / 2,481.8 | 0.526 | 0.0 |
| V5 Turbo · ORT CUDA, prefix | 683.5 / 714.8 | 723.5 | 1,444.2 / 1,485.6 | 0.438 | 65.3 |
| V5 Dev · ORT CUDA, full | 1,903.8 / 4,477.7 | 2,123.8 | 3,840.3 / 8,047.4 | 1.104 | 2,430.2 |
| V5 Dev · ORT CUDA, prefix | 1,916.5 / 3,757.3 | 1,946.5 | 4,896.2 / 6,970.0 | 1.484 | 2,197.0 |
| V5 Turbo · TensorRT, full | 268.2 / 398.5 | 488.2 | 606.4 / 749.4 | 0.174 | 0.0 |
| V5 Turbo · TensorRT, prefix | 155.5 / 212.0 | 195.5 | 613.8 / 748.1 | 0.186 | 0.0 |
| V5 Dev · TensorRT, full | 294.6 / 310.6 | 514.6 | 609.6 / 632.6 | 0.175 | 0.0 |
| V5 Dev · TensorRT, prefix | 284.4 / 315.8 | 314.4 | 821.5 / 869.2 | 0.249 | 0.0 |

V5 Turbo's ORT CUDA prefix reduced first PCM P50 from 876.5 to 683.5 ms and recorded a 65.3 ms playback gap P95. Both TensorRT prefix cases had a 0 ms gap P95 on this short input. The long-text corpus still exposed playback gaps. Listener ratings remain unverified. [V5 continuity and listening-test scope](docs/speech-runtime-r1-r2.md#转写音色和连续性)

The full-stage v2ProPlus TensorRT path builds engines at startup. With parallel building enabled, a single five-reference FP32 comparison measured 102.00 s to readiness with an empty reference cache and 70.05 s when all reference features were cached. [Reference cache measurements](docs/reference-intelligence.md#缓存与接口验证)

### Same-input HTTP comparison with GPT-SoVITS

This separate run used the same original v2ProPlus checkpoints, reference WAV, Mandarin text, and seed on one RTX 5070 Ti. Each row uses 30 warmed requests over a reused HTTP/1.1 connection. The Python backend retains its sampler and acoustic settings. [Reproduction and output comparisons](docs/native-v2proplus-tensorrt.md#windows-实测)

| v2ProPlus backend | First PCM P50 / P95 (ms) | Audible P50 / P95 (ms) | Total P50 / P95 (ms) |
| --- | ---: | ---: | ---: |
| Alice · full-stage TensorRT FP32 | 84.92 / 97.25 | 105.08 / 117.40 | 354.33 / 367.13 |
| Alice · full-stage TensorRT FP16 | 73.71 / 91.78 | 93.87 / 111.93 | 265.82 / 311.08 |
| Alice · ORT CUDA FP32 | 222.79 / 305.36 | 242.95 / 325.52 | 910.72 / 1,163.61 |
| Alice · ORT CUDA FP16 | 226.97 / 344.10 | 247.13 / 364.25 | 968.46 / 1,241.62 |
| GPT-SoVITS · Python CUDA | 297.87 / 347.57 | 428.12 / 477.82 | 914.52 / 1,023.14 |

<details>
<summary>Earlier v2Pro CUDA and FP16 VITS measurements</summary>

Each row reports medians across eight JSONL requests with the same four Mandarin texts. The VITS experiment reran the old and optimized FP16 binaries in the same campaign. [Archived inputs and CUDA trace results](https://github.com/mrickjin4698-del/alice-native-tts/blob/6d6f60ef69456a0b3094af8431198a174e051cbf/README.md#benchmarks)

| Run | Backend | First PCM (ms) | Short total (ms) | Medium total (ms) | Overall total (ms) | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Initial CUDA run | Rust CUDA FP32 | 399 | 715 | 1,810 | 1,175 | 0.270 |
| Initial CUDA run | Python CUDA FP16 | 602 | 863 | 1,906 | 1,400 | 0.302 |
| Initial FP16 run | Rust CUDA FP32 | 342 | 666 | 1,685 | 1,125 | 0.253 |
| Initial FP16 run | Rust CUDA FP16 | 607 | 1,356 | 3,012 | 2,128 | 0.471 |
| Initial FP16 run | Python CUDA FP16 | 446 | 716 | 1,357 | 1,074 | 0.236 |
| VITS comparison | Rust CUDA FP16 (before) | 749 | 1,598 | 3,308 | 2,432 | 0.534 |
| VITS comparison | Rust CUDA FP16 (optimized) | 390 | 733 | 2,017 | 1,318 | 0.277 |
| VITS comparison | Rust CUDA FP32 | 413 | 747 | 1,843 | 1,287 | 0.278 |
| VITS comparison | Python CUDA FP16 | 616 | 916 | 1,926 | 1,461 | 0.303 |

</details>

For a local HTTP run against an active server, use the same manifest, text, backend, and warmup settings across comparisons.

```powershell
python tools/benchmark-runtime-http.py --url http://127.0.0.1:8090 --text "我知道了，接下来交给我。" --runs 30 --output ./http-benchmark.json
```

## Project comparison

| Project | Scope |
| --- | --- |
| Alice Native TTS | Rust checkpoint inference and a standalone integration surface with CLI pipes, JSONL, HTTP, and incremental WebSocket. |
| GPT-SoVITS | Upstream model training, checkpoint preparation, voice cloning, and Python inference. [Project and API](https://github.com/RVC-Boss/GPT-SoVITS) |
| AnifLive-TTS | Speech service for v2ProPlus and V5 Turbo with GPU acceleration and a WebUI and Studio. [v1.5.0 release](https://github.com/Hiruynk/AnifLive-TTS/releases/tag/v1.5.0) |
| audio.cpp | A C++/ggml runtime for multiple audio tasks. Alice integrates it as the Drama 3 Q2 backend. [audio.cpp](https://github.com/0xShug0/audio.cpp) · [Alice adapter](docs/performance-drama3-q2.md) |

AnifLive-TTS v1.5.0 reports the following keep-alive HTTP PCM results on RTX 5070 Ti, with 1,000 measured requests per row. Its text, reference, and session workload differ from Alice's JSONL baseline. Use the matched-input HTTP table above for the local Rust and Python comparison. [Published AnifLive-TTS benchmark](https://github.com/Hiruynk/AnifLive-TTS/blob/v1.5.0/docs/BENCHMARKS.md#v15-http-measurements)

| AnifLive-TTS backend | First PCM P50 / P95 (ms) | Audible P50 / P95 (ms) | Total P50 / P95 (ms) | RTF P50 |
| --- | ---: | ---: | ---: | ---: |
| v2ProPlus · TensorRT 11 FP16 | 65.70 / 89.37 | 75.70 / 99.37 | 189.27 / 238.13 | 0.09483 |
| V5 Turbo · TensorRT 11 / Triton FP16 | 66.89 / 70.29 | 80.93 / 84.33 | 75.98 / 79.93 | 0.04728 |

## Models and runtimes

| Input | Execution | Delivery |
| --- | --- | --- |
| Original v2Pro / v2ProPlus checkpoints | Rust with shared frontend assets, ORT CPU or CUDA. Full-stage native TensorRT for v2ProPlus. | 32 kHz, semantic-token chunks |
| ABI-1 v2Pro ONNX pack | Rust and ONNX Runtime, with optional GPU backends for compatible packs. | 32 kHz, token streaming with the matching graph |
| ABI-2 v3 / v4 / V5 Turbo / V5 Dev packs | Rust schedules GPT, diffusion, and the vocoder. | 24 kHz for v3 and 48 kHz for the others. V5 supports optional prefix streaming. |
| Kokoro v1.1 bilingual ONNX model | Optional `kokoro` feature with sherpa-onnx on CPU, FP32 or INT8 weights, and preset voices. | 24 kHz mono, delivered by sentence group through the CLI, JSONL, HTTP, and WebSocket. |
| GPT-SoVITS checkpoints through the Python adapter | A local GPT-SoVITS installation. | Varies by model family |
| Irodori-TTS v4.1 Small / Drama 3 Q2 | Local Irodori runtime or audio.cpp, respectively. | Japanese utterances for Irodori and streaming 44.1 kHz PCM for Drama 3 |

The native frontend covers Mandarin, English and Cantonese. A local dictionary enables the optional Rust Japanese frontend. Korean uses the local GPT-SoVITS phonemizer with Rust inference. [Language setup](docs/runtime-api.md#cantonese-japanese-and-korean)

[Standalone guide](docs/standalone.md) · [Runtime API](docs/runtime-api.md) · [R1 / R2 quality and delivery](docs/speech-runtime-r1-r2.md) · [R3 reference cache](docs/reference-intelligence.md)

## License

Apache-2.0. Supply model weights, frontend assets and reference audio with their applicable licenses. Record pack provenance in `LICENSES.txt`. [License](LICENSE) · [Third-party notices](NOTICE.md)
