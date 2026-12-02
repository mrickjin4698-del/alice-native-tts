<div align="center">

# Alice Native TTS

**供命令行和应用集成的本地语音合成引擎**

[下载 v0.2.0](https://github.com/mrickjin4698-del/alice-native-tts/releases/tag/v0.2.0) · [快速开始](#快速开始) · [本地训练](#本地音色训练) · [应用集成](#应用集成) · [性能实测](#性能实测) · [其它项目](#其它项目) · [English](README.md)

</div>

Alice Native TTS 提供 Rust 语音推理库和独立的 `alice-tts` 命令行工具。它可以生成 WAV、将 PCM 接入 FFmpeg，也可以常驻一个音色，为桌面应用、Agent 或游戏流式合成语音。

原生 v2Pro 和 v2ProPlus 使用共享前端资源，直接读取 GPT-SoVITS 的原始 `.ckpt` 和 `.pth`。默认 FP32，CUDA FP16 可选。Windows x64 上的 v2ProPlus 还支持全阶段 TensorRT。v3、v4、V5 Turbo 和 V5 Dev 使用已准备的 ABI-2 模型包。[模型配置](docs/standalone.md) · [v2ProPlus TensorRT](docs/native-v2proplus-tensorrt.md)

应用可以通过 HTTP、增量 WebSocket、常驻 JSONL 子进程或 Rust PCM 回调接入。支持的音色还可以使用参考标签、参考特征缓存和逐句表达控制。[运行时 API](docs/runtime-api.md) · [逐句表达](docs/speech-runtime-r1-r2.md#r2-表达控制) · [参考库](docs/reference-intelligence.md)

v0.2.0 的两个 Windows 包均内置本地训练页，可完成 v2Pro 和 v2ProPlus 的数据准备与微调。也可用 Kokoro 预置音色合成普通话、英语和中英混读语音。[本地音色训练](#本地音色训练) · [使用 Kokoro 合成语音](#使用-kokoro-合成语音)

## 快速开始

### 安装

**Windows x64 · v0.2.0** · [CPU ZIP](https://github.com/mrickjin4698-del/alice-native-tts/releases/download/v0.2.0/alice-tts-v0.2.0-windows-x64-cpu.zip) · [CUDA 13 ZIP](https://github.com/mrickjin4698-del/alice-native-tts/releases/download/v0.2.0/alice-tts-v0.2.0-windows-x64-cuda13.zip) · [SHA256SUMS.txt](https://github.com/mrickjin4698-del/alice-native-tts/releases/download/v0.2.0/SHA256SUMS.txt)

在 CPU 上推理请选择 CPU 版。使用兼容的 NVIDIA 显卡进行 GPU 推理时，选择 CUDA 13 版，安装对应驱动，并将 CUDA 13 和 cuDNN 9 运行库加入 `PATH`。两版都需要 x64 Visual C++ 运行库。[v0.2.0 发布说明](https://github.com/mrickjin4698-del/alice-native-tts/releases/tag/v0.2.0)

下载后，可用 `Get-FileHash -Algorithm SHA256` 将 ZIP 的哈希与 `SHA256SUMS.txt` 中同名文件对照。解压整个 ZIP，让 EXE 和 DLL 保持在同一目录。在该目录打开 PowerShell，运行以下命令应显示 `alice-tts 0.2.0`。

```powershell
$Alice = '.\alice-tts.exe'
& $Alice --version
```

<details>
<summary>从源码构建</summary>

源码构建需要稳定版 Rust 和 Windows MSVC 构建工具。下面的命令启用原始权重直读、训练页和打包工具。如需在源码构建中加入 Kokoro，请按指南配置 sherpa-onnx 并启用 `kokoro` 功能。[Kokoro 源码构建](docs/kokoro.md#windows-构建)

```powershell
git clone https://github.com/mrickjin4698-del/alice-native-tts.git
cd alice-native-tts
cargo build --locked --release --bin alice-tts --features raw-checkpoint,server,pack-tools
$Alice = './target/release/alice-tts.exe'
```

</details>

### 使用 Kokoro 合成语音

CPU 和 CUDA 13 两版都在 CPU 上运行 Kokoro。另行下载 sherpa-onnx 的中英双语 FP32 模型包，将其完整解压到程序旁，使 `kokoro-multi-lang-v1_1/model.onnx`、音色和词典文件保持原目录结构。[下载 Kokoro v1.1 FP32 模型包](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_1.tar.bz2)

在 `alice-tts.exe` 所在目录新建 `kokoro.json`，填入以下内容。`model_dir` 相对于该 JSON，`speaker` 为预置音色编号。

```json
{
  "schema_version": 1,
  "family": "kokoro",
  "model_dir": "./kokoro-multi-lang-v1_1",
  "model_file": "model.onnx",
  "speaker": 0
}
```

在同一目录运行以下命令，即可得到 24 kHz 单声道文件 `kokoro.wav`。[音色、线程与 INT8 配置](docs/kokoro.md)

```powershell
.\alice-tts.exe synthesize .\kokoro.json --text '你好，this is Alice.' --output .\kokoro.wav
```

### 合成 WAV

创建 `voice.json`，将权重路径、3–10 秒的参考 WAV 和实际转录替换为自己的素材。路径相对于清单。`native_assets` 提供匹配的共享前端资源，也可指向已有的 ABI-1 v2Pro 模型包。[清单字段与共享资源](docs/standalone.md#v2pro-和-v2proplus-原始权重直读)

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

使用 v2ProPlus 时，将 `family` 设置为 `v2ProPlus`，并让 `sovits` 指向相应权重。命令也接受含有 `pack.json` 的兼容模型包目录。[ABI-1 打包](docs/standalone.md#原生-abi-1-打包) · [ABI-2 导出](docs/native-diffusion.md)

<details>
<summary>Windows x64 的 CUDA 构建</summary>

CUDA 源码构建需要将 `ORT_DYLIB_PATH` 指向支持 CUDA 的 ONNX Runtime DLL，并将对应的 CUDA、cuDNN DLL 目录加入 `PATH`。CUDA 发布包可以使用随包提供的 ONNX Runtime DLL，运行时指定 `--device cuda`。在清单中设置 `"native_precision": "fp16"` 可启用混合精度。[CUDA 配置](docs/standalone.md#cuda-直读)

```powershell
cargo build --locked --release --bin alice-tts --features raw-checkpoint,r1-cuda-ep,server,pack-tools
& $Alice synthesize ./voice.json --device cuda --text 'Hello from Alice.' --output ./speech-cuda.wav
```

</details>

### Windows x64 原生 TensorRT 11 源码构建

构建前设置 `ALICE_TRT_HOME`、`ALICE_CUDA_HOME`、`ALICE_CUDA_NVCC_HOME`、`ORT_DYLIB_PATH` 及运行库路径。对 v2ProPlus，`tensor_rt_native` 从原始文件绑定权重，在内存中构建引擎。V5 使用指南中配套的 ABI-2 包和引擎文件。[SDK 与 DLL 配置](docs/native-v2proplus-tensorrt.md#构建和启动) · [ABI-2 TensorRT 引擎](docs/performance-native-diffusion-tensorrt.md)

```powershell
cargo build --locked --release --bin alice-tts --features raw-checkpoint,server,r2-trt-native-cuda-vits
& $Alice serve ./voice-v2proplus.json --device tensor_rt_native
```

## 本地音色训练

在任一 v0.2.0 解压目录打开 PowerShell。训练使用本机 GPT-SoVITS 安装中的预训练权重、支持 CUDA 的 PyTorch 环境和 FFmpeg。把下面两个路径分别换成 GPT-SoVITS 安装目录和可写的训练输出目录。默认使用安装目录内的 `runtime/python.exe`，也可用 `--python` 指定解释器。

```powershell
.\alice-tts.exe train-ui --gpt-sovits-root 'D:\GPT-SoVITS' --training-root 'D:\Alice-Training'
```

在同一台机器的浏览器打开程序打印的地址，默认为 `http://127.0.0.1:8091`。每个训练目录同时运行一个任务，关闭浏览器后可以回来查看进度、日志和权重路径。[打开训练页](http://127.0.0.1:8091)

1. **音频切片**。输入录音路径开始切片，完成后点「标注切片」逐段试听。已有 WAV 可直接进入数据准备。
2. **数据准备**。导入 UTF-8 `.list`，或按 `文件名|说话人|语言|转写文本` 每行填写一段 WAV。安装本地 faster-whisper 模型后也可自动生成转写。校对标注，选好 v2Pro 或 v2ProPlus 和 GPU 后提取训练特征。
3. **模型训练**。在准备好的任务上点「配置模型训练」即可带入数据集。SoVITS 和 GPT 可以一起训练，也可分别运行。训练默认混合 FP16，原始权重推理默认 FP32。

完成后，将任务 `weights` 目录中的 GPT `.ckpt` 和 SoVITS `.pth` 填入匹配家族的音色清单，配上参考音频、转写和共享前端资源，即可由 Rust 直接读取。端到端验证使用六段测试录音，v2Pro 和 v2ProPlus 各完成一轮双阶段训练，两组权重均已通过 Rust CUDA 合成 32 kHz 单声道音频。[本地训练指南](docs/local-training.md) · [原始权重清单示例](docs/standalone.md#v2pro-和-v2proplus-原始权重直读)

## 应用集成

| 入口 | 用途 |
| --- | --- |
| `alice-tts synthesize MODEL` | 写入 WAV 或输出二进制 WAV、PCM。`--text-file -` 从 stdin 读入 UTF-8 文本，直到 EOF。 |
| `alice-tts worker MODEL` | 模型常驻 JSONL 子进程，接收 PCM 事件并按请求 ID 取消。 |
| `alice-tts serve MODEL` | 提供 WAV、流式 PCM、WebSocket 增量文本，以及模型和音色查询。 |
| `alice_native_tts::session` | 在 Rust 进程中加载 `Session`，通过回调接收单声道 PCM16。 |

### 将 PCM 送入 FFmpeg

PowerShell 7.4 及以上的原生命令管道保留二进制字节。以下示例使用 v2Pro 或 v2ProPlus 的 32 kHz 输出，换模型时使用它报告的采样率。stdout 输出音频时，日志走 stderr。[管道示例](docs/standalone.md#命令行管道)

```powershell
& $Alice synthesize ./voice.json --text-file ./input.txt --output - --format s16le |
  ffmpeg -f s16le -ar 32000 -ac 1 -i pipe:0 ./speech.flac
```

### 启动 HTTP 服务

两个 v0.2.0 Windows 包均支持以下 HTTP、增量 WebSocket 和 `delivery` 示例。

在一个终端启动服务。本地网页可试听合成结果并下载 WAV。[打开本地界面](http://127.0.0.1:8090/)

```powershell
& $Alice serve ./voice.json --bind 127.0.0.1:8090
```

在另一个终端请求 WAV。

```powershell
'{"input":"Hello from Alice.","response_format":"wav"}' | Set-Content -Encoding ascii ./request.json
curl.exe -sS --fail -H 'Content-Type: application/json' --data-binary '@request.json' http://127.0.0.1:8090/v1/audio/speech --output ./http.wav
```

设置 `"stream":true` 可接收单声道有符号 16 位小端 PCM，播放采样率见 `X-Sample-Rate`。`GET /health` 返回当前音色，`/tts` 接受 GPT-SoVITS 风格的请求。[端点和数据格式](docs/runtime-api.md#http-speech)

<details>
<summary>JSONL、增量 WebSocket 与 Python 客户端</summary>

启动 `& $Alice worker ./voice.json`，向 stdin 逐行写入 JSON。`ready` 事件报告采样率与可用的 `delivery` 控制。`audio` 事件携带 Base64 PCM，合成结束时收到终态事件。[JSONL 协议](docs/standalone.md#jsonl-协议)

```jsonl
{"op":"synthesize","request_id":"hello","text":"Hello from Alice.","language":"en"}
```

增量文本使用 `ws://127.0.0.1:8090/v1/audio/sessions/ws`。依次发送以下 JSON 消息，子句可合成后接收二进制 PCM。[WebSocket 协议](docs/runtime-api.md#incremental-text-over-websocket)

```jsonl
{"op":"start","request_id":"conversation-1"}
{"op":"append","text":"Hello from Alice."}
{"op":"finish"}
```

Python 客户端可以调用同一个服务。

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

## 性能实测

### V5 Turbo 卷积策略对照

在 Windows 11、RTX 5070 Ti 16 GB、ORT 1.30.0 上测试 V5 Turbo 的整段模式。两组使用相同的 ABI-2 包、参考音频和中文短句，种子 1234，采用 FP16 运行 4 个扩散步。每个 JSONL worker 预热 3 次，再逐对交替测量，每组 30 次。下表单位为毫秒，可听延迟和断流按 20 ms 播放预缓冲估算。

| ORT CUDA 卷积策略 | 首包 P50 / P95 | 可听 P50 / P95 | 整段 P50 / P95 | 断流 P95 |
| --- | ---: | ---: | ---: | ---: |
| 默认穷举搜索 | 897.8 / 1,721.6 | 1,117.8 / 1,941.6 | 1,899.5 / 3,244.9 | 160.9 |
| 特征提取与声码器固定算法 | 594.7 / 1,376.1 | 814.7 / 1,596.1 | 1,448.8 / 2,640.0 | 0.0 |

可在启动 worker 前设置 `$env:ALICE_NATIVE_TTS_DIFFUSION_CUDA_CONV = 'decode_default'` 启用第二行配置。本轮首包 P50 下降 33.8%，整段 P50 下降 23.7%。三个音频样本的分块长度一致，波形相对 L2 差异为 3.77%–5.25%，听感差异尚待验证。[V5 卷积策略与音频对照](docs/performance-v5-cuda-convolution.md)

### Kokoro v1.1 CPU 对照

Windows 11、Core Ultra 9 285K、sherpa-onnx 2.0.3。固定音色 0、语速 1.0、每包 1 句，用中文短句「我知道了，接下来交给我。」预热 3 次，每组计时 30 次。两组 FP32 使用同一份权重。以下延迟单位为毫秒，可听延迟和断流按 20 ms 预缓冲估算。

| CPU 配置 | 首包 P50 / P95 | 可听 P50 / P95 | 整段 P50 / P95 | 断流 P95 | 采样峰值内存（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 · 2 线程 | 762.5 / 777.0 | 832.5 / 847.0 | 762.6 / 777.1 | 0.0 | 683 |
| FP32 · 8 线程 | 329.7 / 364.0 | 399.7 / 434.0 | 329.9 / 364.2 | 0.0 | 684 |
| INT8 · 8 线程 | 1,239.5 / 1,397.1 | 1,309.5 / 1,467.1 | 1,239.6 / 1,397.2 | 0.0 | 499 |

FP32 从 2 线程调到 8 线程，整段 P50 下降 56.7%，RTF 中位数从 0.365 降至 0.158。默认使用最多 8 个可用逻辑处理器，可在清单中用 `threads` 覆盖。INT8 在这台机器上占用的内存更少，合成耗时更长。Whisper 复核两组 FP32 的音频时，普通话短句和英语长句均转写正确。普通话长句的 41 个字符有 14 处编辑，包含简繁字形差异。[Kokoro 测量方法与音频复核](docs/kokoro.md#性能实测)

### R1 历史 JSONL 热测基线

Windows 11、Core Ultra 9 285K、RTX 5070 Ti 16 GB、ONNX Runtime 1.30.0、CUDA 13 和 TensorRT 11.2.1。每组预热后用同一条中文短句测 30 次，种子为 1234。V5 同一模型的整段与首窗使用相同包和参考。延迟从请求发出计时，可听延迟和累计断流按 20 ms 预缓冲估算。RTF 为整段耗时除以生成的音频时长。[R1 测量方法、冷启动、取消与音质指标](docs/speech-runtime-r1-r2.md#r1-质量基线)

| 模型与后端 | 首包 P50 / P95（ms） | 可听 P50（ms） | 整段 P50 / P95（ms） | RTF P50 | 断流 P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2Pro · ORT CUDA FP32 | 275.1 / 357.3 | 315.1 | 1,084.4 / 1,250.6 | 0.277 | 0.0 |
| v2ProPlus · ORT CUDA FP32 | 255.1 / 341.0 | 295.1 | 1,037.1 / 1,170.1 | 0.266 | 0.0 |
| v2ProPlus · TensorRT FP32 | 101.7 / 136.5 | 141.7 | 435.4 / 509.6 | 0.112 | 0.0 |
| V5 Turbo · ORT CUDA 整段 | 876.5 / 1,179.8 | 1,096.5 | 1,830.2 / 2,481.8 | 0.526 | 0.0 |
| V5 Turbo · ORT CUDA 首窗 | 683.5 / 714.8 | 723.5 | 1,444.2 / 1,485.6 | 0.438 | 65.3 |
| V5 Dev · ORT CUDA 整段 | 1,903.8 / 4,477.7 | 2,123.8 | 3,840.3 / 8,047.4 | 1.104 | 2,430.2 |
| V5 Dev · ORT CUDA 首窗 | 1,916.5 / 3,757.3 | 1,946.5 | 4,896.2 / 6,970.0 | 1.484 | 2,197.0 |
| V5 Turbo · TensorRT 整段 | 268.2 / 398.5 | 488.2 | 606.4 / 749.4 | 0.174 | 0.0 |
| V5 Turbo · TensorRT 首窗 | 155.5 / 212.0 | 195.5 | 613.8 / 748.1 | 0.186 | 0.0 |
| V5 Dev · TensorRT 整段 | 294.6 / 310.6 | 514.6 | 609.6 / 632.6 | 0.175 | 0.0 |
| V5 Dev · TensorRT 首窗 | 284.4 / 315.8 | 314.4 | 821.5 / 869.2 | 0.249 | 0.0 |

V5 Turbo 的 ORT CUDA 首窗将首包 P50 从 876.5 ms 降到 683.5 ms，断流 P95 为 65.3 ms。两组 TensorRT 首窗的短句断流 P95 都是 0 ms，长句语料仍出现缺口。人工听感仍标为未验证。[首窗连续性与盲听范围](docs/speech-runtime-r1-r2.md#转写音色和连续性)

v2ProPlus 全阶段 TensorRT 在启动时构建引擎。启用并行构建后，FP32 加载五份参考的单次对照中，参考缓存为空时就绪用时 102.00 秒，全命中时为 70.05 秒。[参考缓存实测](docs/reference-intelligence.md#缓存与接口验证)

### 同输入对照 GPT-SoVITS

另一轮 HTTP 试验在同一张 RTX 5070 Ti 上固定 v2ProPlus 原始权重、参考 WAV、中文短句和种子。每组预热后在同一个 HTTP/1.1 连接中串行测 30 次。Python 后端沿用其采样器与声学设置。[复测方法与音频对照](docs/native-v2proplus-tensorrt.md#windows-实测)

| v2ProPlus 后端 | 首包 P50 / P95（ms） | 可听 P50 / P95（ms） | 整段 P50 / P95（ms） |
| --- | ---: | ---: | ---: |
| Alice · 全阶段 TensorRT FP32 | 84.92 / 97.25 | 105.08 / 117.40 | 354.33 / 367.13 |
| Alice · 全阶段 TensorRT FP16 | 73.71 / 91.78 | 93.87 / 111.93 | 265.82 / 311.08 |
| Alice · ORT CUDA FP32 | 222.79 / 305.36 | 242.95 / 325.52 | 910.72 / 1,163.61 |
| Alice · ORT CUDA FP16 | 226.97 / 344.10 | 247.13 / 364.25 | 968.46 / 1,241.62 |
| GPT-SoVITS · Python CUDA | 297.87 / 347.57 | 428.12 / 477.82 | 914.52 / 1,023.14 |

<details>
<summary>早期 v2Pro CUDA 与 FP16 VITS 实测</summary>

各行是四条相同中文输入的八次请求中位数。VITS 优化对照在同一轮重测了旧版与优化版 FP16。下表延迟均为毫秒。[归档输入与 CUDA trace](https://github.com/mrickjin4698-del/alice-native-tts/blob/6d6f60ef69456a0b3094af8431198a174e051cbf/README.md#benchmarks)

| 轮次 | 后端 | 首包（ms） | 短句全段（ms） | 中句全段（ms） | 全部全段（ms） | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 首次 CUDA 直读 | Rust CUDA FP32 | 399 | 715 | 1,810 | 1,175 | 0.270 |
| 首次 CUDA 直读 | Python CUDA FP16 | 602 | 863 | 1,906 | 1,400 | 0.302 |
| 首次 FP16 | Rust CUDA FP32 | 342 | 666 | 1,685 | 1,125 | 0.253 |
| 首次 FP16 | Rust CUDA FP16 | 607 | 1,356 | 3,012 | 2,128 | 0.471 |
| 首次 FP16 | Python CUDA FP16 | 446 | 716 | 1,357 | 1,074 | 0.236 |
| VITS 优化对照 | Rust CUDA FP16（优化前） | 749 | 1,598 | 3,308 | 2,432 | 0.534 |
| VITS 优化对照 | Rust CUDA FP16（优化后） | 390 | 733 | 2,017 | 1,318 | 0.277 |
| VITS 优化对照 | Rust CUDA FP32 | 413 | 747 | 1,843 | 1,287 | 0.278 |
| VITS 优化对照 | Python CUDA FP16 | 616 | 916 | 1,926 | 1,461 | 0.303 |

</details>

复测 HTTP 时，在不同后端中固定清单、文本和预热条件，然后运行。

```powershell
python tools/benchmark-runtime-http.py --url http://127.0.0.1:8090 --text "我知道了，接下来交给我。" --runs 30 --output ./http-benchmark.json
```

## 其它项目

| 项目 | 侧重 |
| --- | --- |
| Alice Native TTS | Rust 权重直读与应用集成，提供 CLI 管道、JSONL、HTTP 和增量 WebSocket。 |
| GPT-SoVITS | 上游模型训练、权重制作、音色克隆与 Python 推理。[项目与 API](https://github.com/RVC-Boss/GPT-SoVITS) |
| AnifLive-TTS | 提供 v2ProPlus 和 V5 Turbo GPU 加速服务，同时提供 WebUI 和 Studio。[v1.5.0 说明](https://github.com/Hiruynk/AnifLive-TTS/releases/tag/v1.5.0) |
| audio.cpp | 基于 C++ 和 ggml 的多任务音频推理引擎，Alice 通过它接入 Drama 3 Q2。[audio.cpp](https://github.com/0xShug0/audio.cpp) · [Alice 适配](docs/performance-drama3-q2.md) |

AnifLive-TTS v1.5.0 在 RTX 5070 Ti 上公布了以下 HTTP 长连接 PCM 数据，每行 1,000 次请求。其文本、参考和会话设置与 Alice 的 JSONL 基线不同。上面的同输入 HTTP 表用于查看本机 Rust 与 Python 对照。[AnifLive-TTS 原始基准](https://github.com/Hiruynk/AnifLive-TTS/blob/v1.5.0/docs/BENCHMARKS.md#v15-http-measurements)

| AnifLive-TTS 后端 | 首包 P50 / P95（ms） | 可听 P50 / P95（ms） | 整段 P50 / P95（ms） | RTF P50 |
| --- | ---: | ---: | ---: | ---: |
| v2ProPlus · TensorRT 11 FP16 | 65.70 / 89.37 | 75.70 / 99.37 | 189.27 / 238.13 | 0.09483 |
| V5 Turbo · TensorRT 11 / Triton FP16 | 66.89 / 70.29 | 80.93 / 84.33 | 75.98 / 79.93 | 0.04728 |

## 模型与运行时

| 输入 | 推理路径 | 交付 |
| --- | --- | --- |
| v2Pro / v2ProPlus 原始 checkpoint | Rust 使用共享前端资产，通过 ORT CPU 或 CUDA 执行。v2ProPlus 可用全阶段原生 TensorRT。 | 32 kHz，按语义 token 块交付 |
| ABI-1 v2Pro ONNX 包 | Rust 与 ONNX Runtime，兼容模型包可选择 GPU 后端。 | 32 kHz，有匹配图时按 token 流式 |
| ABI-2 v3 / v4 / V5 Turbo / V5 Dev 包 | Rust 调度 GPT、扩散和声码器。 | v3 为 24 kHz，其余为 48 kHz。V5 可选语义首窗。 |
| Kokoro v1.1 中英双语 ONNX 包 | 可选 `kokoro` 功能通过 sherpa-onnx 在 CPU 运行，支持 FP32 和 INT8、预置音色。 | 24 kHz 单声道，按句组交付，支持 WAV、JSONL、HTTP 和 WebSocket。[配置与模型](docs/kokoro.md) |
| 通过 Python 适配器加载的 GPT-SoVITS checkpoint | 本机 GPT-SoVITS 运行时。 | 依模型家族而定 |
| Irodori-TTS v4.1 Small / Drama 3 Q2 | 分别使用本机 Irodori 运行时或 audio.cpp。 | Irodori 整句日语，Drama 3 流式 44.1 kHz PCM |

原生前端支持普通话、英语和粤语。日语可选带本地词典的 Rust 前端，韩语使用本机 GPT-SoVITS 分词，推理仍由 Rust 完成。[语言配置](docs/runtime-api.md#cantonese-japanese-and-korean)

[独立工具指南](docs/standalone.md) · [运行时 API](docs/runtime-api.md) · [R1 / R2 音质与表达](docs/speech-runtime-r1-r2.md) · [R3 参考库与缓存](docs/reference-intelligence.md)

## 许可证

Apache-2.0。模型权重、前端资源与参考音频沿用各自的许可，模型包的来源记录在 `LICENSES.txt` 中。[许可证](LICENSE) · [第三方署名](NOTICE.md)
