# v2ProPlus 原始 checkpoint 的全阶段 TensorRT

Windows x64 的 `tensor_rt_native` 支持 v2ProPlus 原始 `.ckpt` 与 `.pth`。Rust 校验架构、张量形状与储存范围，将原始文件中的张量交给 TensorRT ONNX 解析器。内置模板只描述算子和参数位置。加载时构建并反序列化内存中的引擎，启动时需要驱动支持的 CUDA 与 TensorRT 11。 [TensorRT ONNX 解析器](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/c-api/classnvonnxparser_1_1_i_parser.html)

| 阶段 | TensorRT 执行证明 |
| --- | --- |
| 多音字、文本 BERT | `g2pw`、`bert` |
| 参考特征、提示码本、频谱、说话人嵌入 | `ssl`、`vq_encoder`、`spectrogram`、`sv_embedding` |
| GPT 预填充和逐 token 解码 | `gpt_encoder`、`gpt_step` |
| VITS | `sovits_features`、`sovits_decode` |

VITS 的动态尾窗让完整 ONNX 图触发 TensorRT 11.2.1 的编译错误。现将 VITS 的特征和波形计算交给两个引擎。Rust 裁剪尾窗并按原图的正弦与余弦公式融合相邻窗口，继续使用同一套流式分块和 PCM 拼接。参考音频重采样、文本规范化、采样和传输仍由 Rust 负责。GPT 的 KV 仍保留在显存。

## 构建和启动

```powershell
$env:ALICE_TRT_HOME = 'C:/SDK/TensorRT-11.2.1.2'
$env:ALICE_CUDA_HOME = 'C:/SDK/cuda_cudart-windows-x86_64-13.3.29-archive'
$env:ALICE_CUDA_NVCC_HOME = 'C:/SDK/cuda_crt-windows-x86_64-13.3.33-archive'
$env:PATH = "$env:ALICE_TRT_HOME/bin;$env:ALICE_CUDA_HOME/bin;$env:PATH"
$env:ORT_DYLIB_PATH = 'C:/SDK/onnxruntime/onnxruntime.dll'

cargo build --locked --release --features raw-checkpoint,server,r2-trt-native-cuda-vits --bin alice-tts
alice-tts serve ./voice-v2proplus.json --device tensor_rt_native --warmup-text "重庆银行今天营业。"
```

`voice-v2proplus.json` 继续使用 `"family":"v2ProPlus"`、`gpt`、`sovits` 和 `native_assets`。可沿用已有的共享 ONNX 前端资产。默认 FP32。设置 `"native_precision":"fp16"` 后，GPT 和 VITS 使用混合精度图，共享前端与参考图沿用 FP32。使用 `ALICE_NATIVE_TTS_TRT_TRACE_STAGES=1` 可记录每个引擎首次执行。启动时构建引擎，语音权重文件保持原格式。

## 复测

```powershell
python tools/benchmark-v2proplus-tensorrt.py --executable ./target/release/alice-tts.exe --manifest ./voice-v2proplus.json --gpt-sovits-root D:/GPT-SoVITS --runs 30 --output ./output/v2proplus-tensorrt
```

脚本按顺序启动各后端，固定原始权重、参考音频、文本和种子 1234。每组用同一个 HTTP/1.1 连接串行计时，保存首个正式请求的 WAV、分位数、输入哈希与 TensorRT 阶段日志。Python CUDA 保持其现有采样器和声学设置。断流按 20 ms 预缓冲估算，可听延迟用 −45 dBFS 的 10 ms 窗估算。

## Windows 实测

RTX 5070 Ti、TensorRT 11.2.1.2、ONNX Runtime 1.30.0。使用官方 v2ProPlus 权重和同一参考 WAV。各路径使用同一条“我知道了，接下来交给我。”及种子 1234。先预热 3 次，再用同一个 HTTP 连接串行测 30 次。原始 GPT、SoVITS 和参考 WAV 的 SHA-256 在测前测后相同。TensorRT 两组的日志覆盖全部十个执行图。

| 后端 | 首包 P50 / P95（ms） | 可听 P50 / P95（ms） | 整段 P50 / P95（ms） | 断流 P95（ms） | 到服务就绪（s） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust 全阶段 TensorRT FP16 | 73.71 / 91.78 | 93.87 / 111.93 | 265.82 / 311.08 | 0.00 | 146.61 |
| Rust 全阶段 TensorRT FP32 | 84.92 / 97.25 | 105.08 / 117.40 | 354.33 / 367.13 | 0.00 | 130.88 |
| Rust ORT CUDA FP32 | 222.79 / 305.36 | 242.95 / 325.52 | 910.72 / 1163.61 | 0.00 | 8.67 |
| Rust ORT CUDA FP16 | 226.97 / 344.10 | 247.13 / 364.25 | 968.46 / 1241.62 | 0.00 | 8.29 |
| Python CUDA | 297.87 / 347.57 | 428.12 / 477.82 | 914.52 / 1023.14 | 0.00 | 14.85 |

到服务就绪包含权重读取、TensorRT 构建（适用时）和服务预热。计时表里的首包、可听与整段均从正式请求开始。这轮短句的五组断流 P95 都为 0 ms。

## 冷启动与首请求诊断

基线使用四个全新进程测试原始 v2ProPlus FP32。每轮都创建新的 CUDA 上下文，Windows 文件缓存自然保留。参考音频、短句“我知道了，接下来交给我。”和种子 1234 与上面的实验相同。启动命令省略 `--warmup-text`，因此首请求包含会话的首次执行。测试前后对照 GPT、SoVITS 和参考 WAV 的 SHA-256。

首次就绪的 P50 为 127.30 秒。十个引擎的 `buildSerializedNetwork` 合计中位数为 102.65 秒。ONNX 解析约 2.76 秒，原始权重张量读取约 0.58 秒，引擎反序列化与创建执行上下文合计约 1.27 秒。

| 引擎 | 构建均值（s） |
| --- | ---: |
| 文本 BERT `bert` | 11.31 |
| 多音字 `g2pw` | 8.50 |
| 参考 SSL `ssl` | 9.96 |
| 提示码本 `vq_encoder` | 3.11 |
| 参考频谱 `spectrogram` | 2.86 |
| 说话人嵌入 `sv_embedding` | 14.81 |
| GPT 编码 `gpt_encoder` | 12.08 |
| GPT 解码 `gpt_step` | 9.20 |
| VITS 特征 `sovits_features` | 13.80 |
| VITS 波形解码 `sovits_decode` | 16.84 |

基线第 1、3 轮已通过就绪检查，并开始处理首请求。日志显示前端、GPT 和 VITS 特征阶段正常完成，`sovits_decode` 完成绑定与形状推断后，在 `enqueueV3` 内以 Windows `0xc0000005` 退出。客户端因此收到 `WinError 10054`。实验修复只把 FP32 波形解码图的 TensorRT 构建级别调至 0，规避动态内核的生成。该阶段仍由 TensorRT 执行。TensorRT 的计时选择可能让两次构建采用不同的内核。现有日志将故障定位到提交阶段，具体触发的 tactic 仍待确认。 [NVIDIA 构建优化级别](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html#builder-optimization-level)

```powershell
python tools/benchmark-v2proplus-cold-start.py --executable ./target/release/alice-tts.exe --manifest ./voice-v2proplus.json --starts 4 --followups 3 --output ./output/v2proplus-cold-starts
```

脚本为每次运行保存完整 stderr 日志、首个请求的 PCM WAV、就绪时间、退出码和阶段耗时。`ALICE_NATIVE_TTS_LOAD_TRACE=1` 记录初始化，`ALICE_NATIVE_TTS_TRT_TRACE_STAGES=1` 记录各阶段的首次调用与首个 HTTP 合成请求。

可选的两路构建让两个独立引擎同时编译。单个构建仍有独立的上下文和配置。实验另对照了算子计时缓存，文件合计约 22 KB。两路构建单独运行时已达到与缓存原型相近的就绪时间。运行时的加速配置采用两路构建，引擎在内存中构建。 [NVIDIA 并行构建说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html#threading)

```powershell
$env:ALICE_NATIVE_TTS_CHECKPOINT_TRT_PARALLEL_BUILD = '1'
alice-tts serve ./voice-v2proplus.json --device tensor_rt_native
```

修复版的串行日志还记录到，释放十个构建器及相关临时对象合计约 19.89 秒。以下每轮均使用原始 checkpoint 和默认 FP32。就绪时间包含所有启动，音频延迟基于完成首请求的轮次。

| 配置 | 冷启动次数 | 首请求重置 | 就绪 P50 / P95（s） | 首包 P50 / P95（ms） | 整段 P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原构建配置 | 4 | 2 | 127.30 / 129.24 | 166.02 / 170.16 | 503.49 / 517.81 |
| 修复后默认串行 | 3 | 0 | 129.03 / 130.56 | 165.73 / 167.27 | 460.91 / 491.45 |
| 并行与计时缓存原型，首次构建 | 1 | 0 | 107.43 | 176.97 | 513.61 |
| 并行与计时缓存原型，复用计时 | 4 | 0 | 103.41 / 106.24 | 162.61 / 173.10 | 492.33 / 504.73 |
| 修复后两路构建 | 3 | 0 | 102.90 / 103.28 | 161.05 / 197.65 | 485.03 / 564.99 |

两路构建组包含一次关闭缓存的控制试验与最终实现的两次复测。和基线相比，就绪 P50 缩短 24.40 秒，首包与整段的 P95 在这组小样本中上升。已验证的首请求 WAV 均为 124,820 个样本。相对基线第 2 轮，修复版各样本的最大波形相对 L2 小于 0.005%。

## 音频对照

从各组首个正式请求保存 32 kHz PCM16。五段都无满幅采样，用本机 Whisper small 转写得到同一句普通话。

| 后端 | 音频长度（s） |
| --- | ---: |
| Rust 全阶段 TensorRT FP16 | 3.5494 |
| Rust 全阶段 TensorRT FP32 | 3.9006 |
| Rust ORT CUDA FP32 | 3.9006 |
| Rust ORT CUDA FP16 | 3.8486 |
| Python CUDA | 3.1600 |

TensorRT FP32 与 ORT CUDA FP32 的时长相同，最佳波形对齐偏移为 0，波形余弦为 0.9999999，说话人嵌入余弦为 0.999991。样本值有微小数值差异。TensorRT FP16 相较同精度 ORT CUDA 缩短约 299 ms，说话人嵌入余弦为 0.940。两套 FP16 音频的节奏和波形有变化。Python CUDA 沿用原运行时的采样器和声学解码，音频对照观察了完整输出差异。
