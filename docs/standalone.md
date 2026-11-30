# Alice TTS 独立使用

构建 Rust 库和命令行程序。

```powershell
cargo build --locked --release --bin alice-tts
cargo install --locked --path . --bin alice-tts
```

Windows x64 Release 提供 CPU 和 CUDA 13 两个 ZIP。两个版本都包含 `alice-tts.exe`，
支持 `pack`、`serve`、JSONL 和 v2Pro 原始 checkpoint 直读。解压后使用
`./alice-tts.exe --help` 查看命令。系统需要 Microsoft Visual C++ v14 x64 运行时。
CPU 包还使用 Windows 的 DirectML。CUDA 包包含 ONNX Runtime，系统需另外安装
CUDA 13 与 cuDNN 9 的运行库。模型权重、共享前端和参考音频由调用方提供。
[DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/dml) · [VC++ 运行时](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist#latest-supported-redistributable-version)

| 模型 | 推理路径 | 流式输出 |
| --- | --- | --- |
| ABI-1 v2Pro ONNX | Rust + ONNX Runtime，支持可选 GPU 后端 | 有匹配流式图时分 token 块输出 |
| ABI-2 v3、v4、V5 Turbo、V5 Dev ONNX | Rust + ONNX Runtime，可选原生 TensorRT GPT | 按文本片段输出，v3 为 24 kHz，其余为 48 kHz |
| GPT-SoVITS v2Pro 原始 checkpoint（`native_assets`） | Rust 直读权重 + ONNX Runtime CPU 或 CUDA | 32 kHz，按 token 块输出 |
| GPT-SoVITS v1、v2、v2Pro、v2ProPlus checkpoint | 本机 GPT-SoVITS Python 子进程 | 分 token 块输出 |
| GPT-SoVITS v3、v4 checkpoint | 本机 GPT-SoVITS Python 子进程 | 按文本片段输出 |
| GPT-SoVITS V5 Turbo、V5 Dev checkpoint | 支持 V5 的本机 GPT-SoVITS Python 子进程 | 按文本片段输出 48 kHz PCM |
| Irodori-TTS v4.1 Small checkpoint | 本机 Irodori-TTS Python 子进程，支持 CPU 和 CUDA | 整句日语 PCM |
| Drama 3 Q2 GGUF | 本机 audio.cpp 0.9.4，支持 CPU 和 CUDA | 按语义 token 分块输出 44.1 kHz PCM |

## 命令行管道

`synthesize` 接收 `--text TEXT` 或 `--text-file FILE`。令 `--text-file -`
即可从 stdin 读取 UTF-8 文本。子进程调用方写完一条文本后，关闭 stdin 以
发送 EOF，并持续读取 stdout 和 stderr。

| 选项 | 输出 |
| --- | --- |
| `--output ./speech.wav` | 写入新文件，stdout 返回一条 JSON 完成消息。 |
| `--output -` | stdout 返回完整 WAV。合成结束后填好 WAV 头，再从临时文件发送。 |
| `--output - --format s16le` | stdout 随模型逐块返回单声道小端 PCM16。 |

`--output -` 的 stdout 是音频字节。诊断走 stderr，失败时进程返回非零退出码。
`s16le` 每两个小端字节表示一个样本。原生模型的采样率见 `inspect MODEL`
的 `sample_rate`，v2Pro 直读为 32,000 Hz。需要由运行时确定采样率的模型可用
WAV 或读取 JSONL `ready.model.sample_rate`。

将 stdout 的 WAV 接入 FFmpeg。`input.txt` 使用 UTF-8 编码。

```powershell
alice-tts synthesize ./voice.json --text-file ./input.txt --output - |
  ffmpeg -i pipe:0 ./speech.flac
```

将 v2Pro 的流式 PCM 接入 FFmpeg。

```powershell
alice-tts synthesize ./voice.json --text-file ./input.txt --output - --format s16le |
  ffmpeg -f s16le -ar 32000 -ac 1 -i pipe:0 ./speech.wav
```

PowerShell 7.4 起，原生命令之间的管道保留音频字节。应用可直接打开子进程的
二进制 stdout。高频调用可使用常驻 `worker` 或 `serve`，让一次模型加载服务
多条请求。[PowerShell 二进制重定向](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_redirection#example-7-redirecting-binary-data-from-a-native-command) · [FFmpeg pipe 协议](https://ffmpeg.org/ffmpeg-protocols.html#pipe)

## 原生 ONNX 模型

沿用已有 ABI-1 包目录。包有流式图时，命令行自动启用流式接口。ABI-2 使用同一套命令和 Rust session 接口，导出及运行依赖见[原生扩散指南](native-diffusion.md)。

```powershell
alice-tts inspect ./model-pack
alice-tts synthesize ./model-pack --text '你好，今天测试本地合成。' --output ./hello.wav
alice-tts worker ./model-pack --warmup-text '今天测试本地语音。'
```

默认设备为 CPU。原生 CUDA 构建使用 `r1-cuda-ep`，原生 TensorRT GPT + CUDA VITS 构建使用 `r2-trt-native-cuda-vits`。给命令加 `--device tensor_rt_native` 即可选择已编入的原生 TensorRT 路径。原生路径的 CUDA VITS 和首段 VITS 独立会话仍通过 `ALICE_NATIVE_TTS_CUDA_VITS=1` 和 `ALICE_NATIVE_TTS_FIRST_VITS_SESSION=1` 显式启用。

## GPT-SoVITS checkpoint

准备本机 GPT-SoVITS 安装与该版本所需的基础权重、分词模型和声码器。Alice TTS 调用安装里的 `GPT_SoVITS/TTS_infer_pack/TTS.py`。Windows 优先使用安装目录的 `runtime/python.exe`，也可以通过 `--python` 指定已经安装其依赖的解释器。[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)

将模型和参考音频写进一个 JSON 清单。文件路径可以是绝对路径，也可以相对于清单所在目录。`bert` 和 `hubert` 可选，默认使用 GPT-SoVITS 安装自带的中文 BERT 与 HuBERT 目录。`family` 必须与实际加载的 SoVITS 模型一致。

```json
{
  "schema_version": 1,
  "family": "v4",
  "gpt": "./weights/s1v3.ckpt",
  "sovits": "./weights/s2Gv4.pth",
  "reference_audio": "./reference.wav",
  "reference_text": "这里填写参考音频的实际转写。",
  "reference_language": "zh",
  "default_language": "zh"
}
```

```powershell
alice-tts inspect ./voice.json
alice-tts synthesize ./voice.json --gpt-sovits-root 'D:/GPT-SoVITS' --device cuda --text '你好，今天测试本地合成。' --output ./hello-v4.wav
alice-tts worker ./voice.json --gpt-sovits-root 'D:/GPT-SoVITS' --device cuda
```

`--device cpu` 使用 PyTorch CPU。`--device cuda` 使用当前 Python 环境里的 CUDA PyTorch。v3 的典型输出为 24 kHz，v4 的典型输出为 48 kHz。调用方使用 `ready.model.sample_rate` 或 `audio.sample_rate` 确认实际采样率。

### v2Pro 和 v2ProPlus 原始权重直读

在清单中加入 `native_assets` 以选择 Rust 直读。程序从原始 `.ckpt` 和
`.pth` 读取张量，加载到内置的无权重架构中。它使用 CPU 或 CUDA 合成 32 kHz PCM，
支持中英文自动识别和 token 级流式输出。

```json
{
  "schema_version": 1,
  "family": "v2Pro",
  "gpt": "./voice.ckpt",
  "sovits": "./voice.pth",
  "reference_audio": "./reference.wav",
  "reference_text": "这里填写参考音频的实际转写。",
  "reference_language": "zh",
  "native_assets": "./shared-v2pro-assets"
}
```

`native_assets` 可以是现有 ABI-1 v2Pro 模型包目录，也可以是只包含以下共享
资源的目录。文件路径相对于清单所在目录。`config.json` 提供 v2Pro 的
音素表，BERT 和 HuBERT 由该目录提供。

```text
config.json
bert.onnx
ssl.onnx
spectrogram.onnx
sv_embedding.onnx
g2pw.onnx
cmudict.json
g2p-en.json
LICENSES.txt
```

```powershell
cargo build --locked --release --features raw-checkpoint,server --bin alice-tts
./target/release/alice-tts inspect ./voice.json
./target/release/alice-tts synthesize ./voice.json --text '你好，今天测试原始权重直读。' --output ./hello.wav
./target/release/alice-tts serve ./voice.json
```

`inspect` 和 `/healthz` 会报告 `native_checkpoint`。此模式支持标准 32 kHz
v2Pro 和 v2ProPlus 架构的 PyTorch ZIP checkpoint，包含使用 `05` 和 `06` 版本标记的 SoVITS 权重。
v2ProPlus 使用 `"family": "v2ProPlus"`，可复用相同的共享前端资源。
执行合成直接使用原文件，无需先导出声线模型或启动 Python。
`synthesize`、`worker`、HTTP 与 WebSocket 均可选择 CPU 或 CUDA。v2ProPlus 还支持 `--device tensor_rt_native`，从原始文件绑定权重并在内存中构建全部 TensorRT 推理引擎。[配置与实测](native-v2proplus-tensorrt.md)

#### CUDA 直读

启用 `r1-cuda-ep` 并选择 `--device cuda`。GPT 编码、逐 token 解码和流式
VITS 的主要算子使用 CUDA。逐 token 解码关闭 CPU 回退，编码和 VITS 的形状
辅助算子可以在 CPU 上运行。文本前端默认使用 CPU。

```powershell
$env:ORT_DYLIB_PATH = 'C:/path/to/onnxruntime.dll'
$env:PATH = 'C:/path/to/ort;C:/path/to/cuda-and-cudnn;' + $env:PATH
cargo build --locked --release --features raw-checkpoint,r1-cuda-ep,server --bin alice-tts
./target/release/alice-tts serve ./voice.json --device cuda
```

默认精度为 FP32。要试用 CUDA FP16，在 `voice.json` 顶层加入
`"native_precision": "fp16"`，再用 `--device cuda` 启动。GPT 编码、逐 token
解码、KV cache 和流式 VITS 的主要计算使用 FP16。参考音频编码、共享文本前端
和 PCM 输出接口仍使用 FP32。加载器在内存中按图需要的精度读取原始权重。
FP16 可能改变生成的 token、停顿和时长。

CUDA 运行包已包含 ONNX Runtime DLL。将 CUDA 13 和 cuDNN 9 的 DLL 目录加入
`PATH`，在解压目录运行 `./alice-tts.exe serve ./voice.json --device cuda`。
Windows x64 实测使用 ONNX Runtime 1.30.0、CUDA 13 和 cuDNN 9。
[ONNX Runtime CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

### Checkpoint TensorRT

使用 `--device tensor_rt` 启用 checkpoint TensorRT 后端。所选 Python 需要 CUDA PyTorch、ONNX 和 TensorRT Python 绑定，系统需要对应的 TensorRT、CUDA 运行库。Windows 上可让 `ALICE_TRT_HOME` 指向 SDK 目录。如果 Python 绑定放在独立目录，可将目录路径赋给 `ALICE_NATIVE_TTS_TRT_PYTHON_PATH`。

```powershell
$env:ALICE_TRT_HOME = 'C:\TensorRT-11.2.1.2'
alice-tts worker ./voice.json --gpt-sovits-root 'D:/GPT-SoVITS' --device tensor_rt
```

各家族使用 TensorRT 执行 GPT Transformer 的预填充和逐 token 解码。v1、v2、v2Pro 和 v2ProPlus 同时使用 TensorRT 执行 VITS 波形生成器。v3、v4 和 V5 同时使用 TensorRT 执行 DiT Transformer 块与声码器。文本和参考音频处理、GPT 采样、VITS 编码和扩散调度由本机 GPT-SoVITS 运行时执行。V5 的 `tensor_rt` 路径使用完整 DiT 块栈，并保留 Turbo 4 步和 Dev 32 步的采样设置。

首次加载时会从当前权重导出并构建引擎。构建时间计入首次启动，后续启动会复用与权重、GPU 和 TensorRT 版本匹配的引擎。默认缓存目录在 Windows 上为 `%LOCALAPPDATA%/alice-native-tts/tensorrt`。可通过 `ALICE_NATIVE_TTS_CHECKPOINT_TRT_CACHE_DIR` 指定缓存目录。引擎面向单请求合成，GPT 预填充最多支持 2,048 token，解码输入缓存最多支持 4,096 token，波形生成器最多支持 4,096 帧。

## GPT-SoVITS V5

V5 清单的 `family` 取值为 `v5turbo` 或 `v5dev`，分别对应 `s2Gv5turbo.pth` 和 `s2Gv5dev.pth`。GPT 路径可指向官方 `s1v3.ckpt`。将 V5 声码器放在 V5 安装的 `GPT_SoVITS/pretrained_models/gsv-v5-pretrained/vocoder.pth`，并把 `--gpt-sovits-root` 指向支持 V5 的 GPT-SoVITS 安装。[V5 权重](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/gsv-v5-pretrained) · [GPT-SoVITS V5 说明](https://github.com/RVC-Boss/GPT-SoVITS#v5-release-notes)

```powershell
alice-tts worker ./voice-v5turbo.json --gpt-sovits-root 'D:/GPT-SoVITS-V5' --device cuda
alice-tts synthesize ./voice-v5dev.json --gpt-sovits-root 'D:/GPT-SoVITS-V5' --device cuda --text '你好，今天测试 V5。' --output ./hello-v5.wav
```

两种 V5 模型均输出 48 kHz PCM，按上游的文本片段接口交付音频。Turbo 使用上游的 4 步采样默认值，Dev 使用 32 步采样默认值。运行时加载后会核对清单里的家族与实际权重。

## HTTP 与 WebSocket

模型目录、HTTP PCM 和增量会话见 [运行时 API](runtime-api.md)。

启用 `server` feature 后，`serve` 使用和 JSONL worker 相同的模型会话。

```powershell
cargo build --locked --release --features server --bin alice-tts
./target/release/alice-tts serve ./model-pack --bind 127.0.0.1:8090
```

默认监听 `127.0.0.1:8090`。`--device` 和 `--warmup-text` 也可用于服务模式。
原生 ABI-1 和 ABI-2 包，以及指定 `native_assets` 的 v2Pro 清单，都直接由 Rust
加载。Python 兼容模式使用本机的 GPT-SoVITS 安装和解释器。

| 接口 | 用法 |
| --- | --- |
| `GET /healthz` | 返回模型信息 `model`、`device`、`protocol_version` 和 `max_text_chars`。 |
| `POST /v1/tts` | 接收 JSON，返回 `audio/wav`，内含单声道 PCM16 和实际采样率。 |
| `GET /v1/tts/ws` | 升级为 WebSocket，逐块返回单声道小端 PCM16。 |

两个合成接口都接收 `{"text":"你好。","language":"auto"}`。`language` 可省略，
支持的值见 `/healthz` 中的 `model.languages`。JSON 最大 16 KiB，文本长度
以 `/healthz` 中的 `max_text_chars` 为准。ABI-1 原生模型上限为 180 字，服务的
通用上限为 4,096 字。HTTP 音频数据上限为 32 MiB，长音频可经 WebSocket
逐块接收。模型会话一次运行一个合成请求，繁忙时 HTTP 返回 503，WebSocket
返回 `code: "busy"` 的错误事件。

```powershell
$request = @{ text = '你好，我是 Alice。' } | ConvertTo-Json -Compress
Invoke-WebRequest -Uri http://127.0.0.1:8090/v1/tts -Method Post `
  -ContentType 'application/json; charset=utf-8' -Body $request -OutFile ./hello.wav
```

WebSocket 建连后发送一个 JSON 文本帧。服务先发送 `{"type":"start",...}`，
其中包含 `sample_rate`、`channels`、`pcm_format` 和 `streaming`。随后每个
二进制帧都是 PCM 样本，帧长随模型的输出块变化。成功时发送
`{"type":"done","samples":...}` 再关闭连接。发送 `{"op":"cancel"}` 可取消
当前合成，服务返回 `cancelled`。断开 WebSocket 也会触发协作式取消。
失败时会发送带有 `code` 和 `message` 的 `error` 事件。

用 Node.js 客户端接收原始 PCM 的示例。

```javascript
import { appendFileSync, writeFileSync } from "node:fs";

writeFileSync("hello.pcm", Buffer.alloc(0));
const socket = new WebSocket("ws://127.0.0.1:8090/v1/tts/ws");
socket.binaryType = "arraybuffer";
socket.onopen = () => socket.send(JSON.stringify({ text: "你好，我是 Alice。" }));
socket.onmessage = ({ data }) => {
  if (typeof data === "string") console.log(JSON.parse(data));
  else appendFileSync("hello.pcm", Buffer.from(data));
};
```

## 原生 ABI-1 打包

`pack` 读取已经导出的 v2Pro ONNX 图，用 Rust 转换 CMUdict 文本和
g2p_en 的 `checkpoint20.npz`。也可以直接传入现有的 `cmudict.json` 和
`g2p-en.json`。模型、参考音频及前端数据的来源和授权由 `--licenses` 指定。

```powershell
cargo build --locked --release --features pack-tools --bin alice-tts
./target/release/alice-tts pack `
  --exports ./exports --g2pw ./assets/g2pW.onnx `
  --cmudict ./assets/cmudict --g2p-en ./assets/checkpoint20.npz `
  --licenses ./assets/LICENSES.txt --reference ./voice.wav `
  --transcript '这里填写参考音频的实际转写。' --output ./model-pack
```

`--output` 指向新目录。需要 token 级流式合成时，传入
`--streaming-graph ./exports/sovits_stream.onnx`。打包器校验同目录下的
`sovits_stream.validation.json`，核对图的 SHA-256 及音频、潜变量的误差记录。
原始 Python 打包脚本和 PyTorch 模型导出脚本仍可使用。

## Irodori-TTS

在本机准备 Irodori-TTS 源码和依赖。下面按上游的 Windows CUDA 安装方式配置
本次使用的源码版本。CPU 环境将 `--extra cu128` 改为 `--extra cpu`。
[上游安装说明](https://github.com/Aratako/Irodori-TTS/blob/f01c08cd40c0afa62a862439a5de12f6dcf62054/README.md)

```powershell
git clone https://github.com/Aratako/Irodori-TTS.git
git -C ./Irodori-TTS checkout f01c08cd40c0afa62a862439a5de12f6dcf62054
uv sync --project ./Irodori-TTS --python 3.11 --extra cu128
```

下载 checkpoint 和 codec 权重，在 `irodori.json` 中填写路径。将模型仓库的
`tokenizer/` 一并放在 `model.safetensors` 旁边。相对路径以清单所在目录为准。
省略 `codec_weights` 时由上游使用默认的 DACVAE Hub 模型。首次启动还会缓存上游
的 SilentCipher 音频水印权重。
[v4.1 Small 权重](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) ·
[日语 DACVAE 权重](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)

```json
{
  "schema_version": 1,
  "family": "irodori",
  "runtime_root": "./Irodori-TTS",
  "checkpoint": "./irodori-model/model.safetensors",
  "codec_weights": "./irodori-codec/weights.pth",
  "caption": "落ち着いた自然な声",
  "seed": 1234
}
```

风格描述 `caption` 和随机种子 `seed` 都可省略。可添加
`"reference_audio": "./reference.wav"` 使用本机参考音频，也可同时提供参考与
风格描述。程序优先使用 `runtime_root` 中的 `.venv`，可用 `--python` 指定
其他已配置的解释器。

```powershell
alice-tts inspect ./irodori.json
alice-tts synthesize ./irodori.json --device cuda --language ja --text 'こんにちは。今日は音声合成のテストです。' --output ./irodori.wav
alice-tts worker ./irodori.json --device cuda
```

worker 复用已加载的推理模型，`ready.model.streaming` 为 `utterance`。每次
合成返回一个单声道 PCM16 音频块，采样率由 codec 决定。支持 `ja` 和
`auto`。取消会结束本次 Python 子进程，下一次请求重新加载运行时。

### Irodori-TTS TensorRT 去噪与解码

可为 CUDA 清单添加 `"denoiser_plan": "./irodori-fp16.plan"`。它使用 TensorRT
执行 RF-DiT 前向，沿用官方时长预测、40 步采样、CFG、DACVAE 和 SilentCipher。
时长预测和采样复用同一次条件编码，常驻 worker 还可复用相同风格描述的编码。
有效条件的 K/V 在每次合成中打包复用。超出引擎形状范围的步骤走 PyTorch，
并在 stderr 记录回退。输出仍为整句 PCM。FP16 与 FP32 的引擎都可能产生
浮点舍入差异。

在目标 GPU 上用与运行时匹配的 TensorRT SDK 构建引擎。安装 SDK 对应的 Python
wheel，并将 SDK 与 CUDA 依赖的 DLL 目录加入 PATH。本机验证使用 TensorRT
11.2.1.2。导出时将 ONNX 依赖安装到单独目录，供导出命令通过 `PYTHONPATH`
加载，以保留 Irodori 音频依赖所需的 protobuf 版本。

```powershell
$exportDeps = Join-Path (Get-Location) 'irodori-export-deps'
python -m pip install --target $exportDeps onnx onnxscript
$previousPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = $exportDeps
python tools/prepare-irodori-tensorrt.py --runtime-root ./Irodori-TTS --checkpoint ./irodori-model/model.safetensors --trtexec ./TensorRT/bin/trtexec.exe --output ./irodori-fp16.plan --precision fp16
$env:PYTHONPATH = $previousPythonPath
```

上面的 `python` 使用 Irodori 环境中的解释器。生成的 `.plan` 与同名 `.json`
需放在一起，并使用导出时的 checkpoint。选择 `--precision fp32` 会构建禁用
TF32 的 FP32 引擎。设置 `ALICE_IRODORI_PROFILE=1` 可查看阶段耗时及两种后端
各自执行的步数。

要用 TensorRT 解码，在同一 CUDA 清单加入 `"decoder_plan": "./dacvae-decoder.plan"`，
并提供构建该引擎的本地 `codec_weights`。去噪和解码均使用 TensorRT 时，RF
采样复用 GPU 上的时间步与步长，并批量检查尾部裁剪窗口。参考音频编码和
SilentCipher 水印使用官方实现。

```powershell
$env:PYTHONPATH = $exportDeps
python tools/prepare-irodori-codec.py --runtime-root ./Irodori-TTS --codec-weights ./irodori-codec/weights.pth --trtexec ./TensorRT/bin/trtexec.exe --output ./dacvae-decoder.plan
$env:PYTHONPATH = $previousPythonPath
```

解码引擎构建时会执行多个帧长度的实机测试，成功后写入 `.plan` 与同名
`.json`。本地显存较紧时可用 `--max-latent-frames` 缩小 profile，超出
解码 profile 的输入会由 PyTorch 解码。分项日志的 `codec_backend` 字段
记录实际使用的后端。

## Drama 3 Q2

准备 audio.cpp 的可执行文件及其随附的库，并在 PATH 中提供 Python 3。
`runtime_root` 指向含 `audiocpp_server.exe` 的目录，`checkpoint` 指向兼容的本地
Drama 3 GGUF。启动器在随机本机回环端口加载模型，并将它的流式 PCM 转为 JSONL。
[audio.cpp v0.9.4 运行包](https://github.com/0xShug0/audio.cpp/releases/tag/v0.9.4) ·
[Drama 3 模型与运行选项](https://github.com/0xShug0/audio.cpp/blob/v0.9.4/docs/models/fish_drama3.md)

```json
{
  "schema_version": 1,
  "family": "drama3",
  "runtime_root": "./audio.cpp",
  "checkpoint": "./models/drama-3-backbone-8bit-experts-Q2_K.gguf"
}
```

```powershell
alice-tts inspect ./drama3.json
alice-tts synthesize ./drama3.json --device cuda --text '你好，欢迎收听。' --output ./drama3.wav
alice-tts worker ./drama3.json --device cuda
```

显式语言参数使用 `auto`。使用参考音色时，填写 `reference_audio` 和对应的
`reference_text` 转写。参考文件和模型路径均可相对清单填写。
`--python` 可指定 Python 解释器路径。

清单默认使用 8 个 CPU 线程、24 个 CPU 专家层和 2048 的上下文容量。
`session_options` 与 `request_options` 的值使用字符串。设定 `threads: 6`，
并添加下列 `session_options` 可以启用本次 RTX 5070 Ti 的 CUDA 调优配置。

```json
{
  "fish_drama3.cpu_expert_layers": "16",
  "fish_drama3.perf_mode": "cuda_perf"
}
```

这个配置增加 GPU 驻留专家数量，启用 audio.cpp 的融合 MoE 和设备采样，
可能改变同一种子的输出波形。应用与桌面共享显存。使用默认专家层数可以为其他
应用腾出显存，再按机器的显存余量调整。

## JSONL 协议

在 stdin 发送 UTF-8 JSON，每行一个对象。stdout 只输出 JSONL，运行日志走 stderr。模型加载成功且可选预热完成后，程序发送 `ready`。`ready` 包含 `protocol_version`、`device`、`pcm_format`、`channels`、`model` 和当前声音的 `delivery` 能力。

```jsonl
{"op":"synthesize","request_id":"one","text":"你好，今天测试本地合成。","language":"auto"}
{"op":"cancel","request_id":"one"}
{"op":"shutdown"}
```

- `synthesize` 接受非空 `request_id` 和 `text`，以及可选的 `language`。`delivery` 与 `expression` 可二选一。表达对象可传入 `{"profile":"gentle"}`，也可以使用 `{"auto":true,"emotion":"calm"}` 按当前声音的参考标签逐句选择。[参考库与缓存配置](runtime-api.md#automatic-reference-selection)
- `audio` 包含 `request_id`、`sample_rate` 和 `pcm`。`pcm` 是 Base64 编码的单声道小端 PCM16 样本。
- 每个已接受的请求以一个 `done`、`cancelled` 或 `error` 结束。`done.samples` 为总样本数。繁忙时新请求收到 `rejected`。
- `cancel` 针对当前 `request_id`。GPT-SoVITS checkpoint 和 Irodori 结束 Python 子进程，并在下一次合成时重新加载模型。Drama 3 关闭当前音频流并保留 audio.cpp 会话。原生 ONNX 模式在推理边界响应取消。
- stdin 到达 EOF 时，程序会处理完已接收的请求。`shutdown` 取消仍在进行的请求。

Rust 调用方使用 `alice_native_tts::session::{Model, Session, SessionOptions}`。读取 `Session::info()` 获取采样率，再由 `Session::synthesize()` 接收 `&[i16]`。回调里的样本属于当前调用。

### 按句指定说法

匹配语气、语速和风格标签时，发送 `delivery`。例如配置了英语 `calm-slow` 参考，标签分别为 `calm`、`slightly_slow` 和 `reassuring`，就可以这样请求。

```jsonl
{"op":"synthesize","request_id":"guide","text":"Take your time. I can wait.","language":"en","delivery":{"emotion":"calm","pace":"slightly_slow","style":"reassuring","intensity":0.35}}
```

- `ready.delivery.mode` 为 `reference_conditioning` 的声音提供备选参考。`controls`、`profiles` 和 `intensity_range` 列出实际可用项。`mode: "unsupported"` 表示当前会话没有可供调节的备选参考。
- 标签同时匹配，使用当前语种和 R3 的参考质量规则。`reference` 可显式指定已配置的 ID。如果同时提供标签，该参考必须符合全部标签。显式指定参考可跨语言。
- `intensity` 默认 `1`，表示使用选定参考。`0` 使用默认参考。介于 0 和 1 时使用选定参考的语义提示并混合默认与选定的声学条件。中间强度需要一个备选参考。`pace` 是参考标签，表达变化取决于当前模型与参考素材。
- 有效请求在 `done.applied_delivery` 返回实际参考与强度。无匹配标签、条件冲突或当前模型缺少相应能力时，`error.code` 为 `unsupported_delivery`，该请求不发送音频。省略 `delivery` 时沿用原协议和合成入口。已有 `expression` 请求继续按它原有的参考选择规则执行。

Rust 调用方可以先读取 `Session::delivery_capabilities()`，再用 `Session::synthesize_with_delivery()` 获取样本数和实际生效的 `AppliedDelivery`。参考条件在模型推理时应用。[R1、R2 实测](speech-runtime-r1-r2.md)

## 实机验收

`tools/check-standalone.py` 从独立 Python 进程启动命令行程序，使用本机的真实模型和参考音频检查 PCM、分块、采样率、取消、恢复及 WAV 输出。可以指定 `--families` 选择本机已准备权重的家族。

```powershell
python tools/check-standalone.py --executable ./target/release/alice-tts.exe --native-pack ./model-pack --gpt-sovits-root 'D:/GPT-SoVITS' --output ./output/acceptance
```

使用 Drama 3 清单独立检查流式 PCM、取消、下一次请求和 WAV。

```powershell
python tools/check-standalone.py --executable ./target/release/alice-tts.exe --drama3-manifest ./drama3.json --checkpoint-device cuda --output ./output/drama3-acceptance
```


## 实验性 Radio 音效

单声道 `s16le` 可以通过 `alice-tts fx radio --sample-rate HZ` 实时处理。`HZ` 使用模型的实际输出采样率。Rust 应用可以通过 `audio_fx::Radio` 在已有 PCM 回调中启用效果。完整命令、旁路验证和性能结果见 [Speech Runtime 首轮实验](speech-runtime-experiments.md#r4-radio)。
