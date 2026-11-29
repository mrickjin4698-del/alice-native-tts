# Alice TTS 与 AnifLive-TTS v1.5.0 对照

本次整合 Alice 的原始权重直读、HTTP 与命令行管道，以及 V5 首窗连续播放实验。对照对象是 2026 年 11 月发布的 AnifLive-TTS v1.5.0。[AnifLive-TTS v1.5.0](https://github.com/Hiruynk/AnifLive-TTS/releases/tag/v1.5.0)

| 能力 | Alice 实验分支 | 仍有差距 |
| --- | --- | --- |
| v2ProPlus | Rust 读取原始 `.ckpt` 和 `.pth`。Windows CPU 和 CUDA 通过实际出音测试。FP32 默认，CUDA FP16 可选 | 现已加入 [全阶段 TensorRT](native-v2proplus-tensorrt.md)。内存构建引擎仍需等待，延迟对照见新报告 |
| V5 | Turbo 和 Dev 使用 ABI-2。Turbo 的 TensorRT 首窗和 ORT CUDA 均通过 HTTP 端到端测试 | V5 ORT CUDA 的整段耗时和播放连续性 |
| 五种语言 | 普通话、英语、粤语、日语、韩语均在直读 v2ProPlus 和原生 V5 Turbo 上实际合成。可选的 GPT-SoVITS 分词提供粤语、日语、韩语 | 三种语言的纯 Rust 分词、直读模型三种语言的参考转写 |
| HTTP、增量合成与集成 | WAV、HTTP PCM、模型/声音发现、切换和回滚、按请求 ID 取消、WebSocket 追加/刷新/结束/取消。同步和异步 Python 客户端与本地试听页 | 更完整的第三方接口兼容和流式策略 |
| 声音与表达 | 预配置的声音目录。直读 v2Pro 与 v2ProPlus 可以预加载参考表达、整句使用或按分句切换 | 在线参考管理、表达强度、V5 表达控制 |
| 平台与训练 | Windows x64 CPU、CUDA 及适用模型的原生 TensorRT。已有 CLI 和管道适合应用嵌入 | Linux Docker 交付、Apple Silicon MLX/Metal、Studio 的数据集与训练流程 |

[接入文档](runtime-api.md) · [V5 首窗实验](performance-v5-prefix-continuity.md) · [AnifLive-TTS SDK](https://github.com/Hiruynk/AnifLive-TTS/blob/main/docs/SDK_EN.md)

## Alice 本机 HTTP 基准

Windows x64、RTX 5070 Ti、CUDA 13、ONNX Runtime 1.30.0、TensorRT 11.2.1。请求使用 `zh-dialogue` 的“我知道了，接下来交给我。”。每组 3 次请求预热，再用同一个 HTTP/1.1 连接串行测量 30 次。v2ProPlus 各行使用同一组官方原始 GPT 和 SoVITS 权重及同一参考音频。V5 各行使用同一个 Turbo 包和默认种子 1234。

首包取首个 PCM 字节到达时间。首个可听样本在 RMS 达到 −45 dBFS 的 10 ms 帧中取样，同时考虑音频到达时间。整段取 HTTP 响应读完，RTF 为整段耗时除以产出音频长度。断流统计使用 20 ms 播放预缓冲。

| 本机配置 | 首包 P50 / P95（ms） | 可听 P50 / P95（ms） | 整段 P50 / P95（ms） | 断流 P95（ms） | RTF P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2ProPlus Rust CUDA FP32 | 225.89 / 295.36 | 246.05 / 315.51 | 902.77 / 1063.28 | 0.00 | 0.23144 |
| v2ProPlus Rust CUDA FP32，独立首窗 VITS | 175.60 / 235.83 | 195.76 / 255.98 | 877.02 / 1018.58 | 0.00 | 0.22484 |
| v2ProPlus Rust CUDA FP16 | 225.84 / 290.75 | 245.99 / 310.91 | 938.57 / 1084.66 | 0.00 | 0.24387 |
| v2ProPlus Python CUDA | 275.39 / 329.66 | 405.64 / 459.91 | 876.76 / 965.91 | 0.00 | 0.27745 |
| V5 Turbo TensorRT 首窗 | 59.62 / 73.50 | 81.56 / 95.43 | 241.29 / 294.90 | 0.00 | 0.07312 |
| V5 Turbo ORT CUDA 首窗，串行 | 591.31 / 601.05 | 613.31 / 623.05 | 1904.11 / 1919.17 | 178.14 | 0.57700 |
| V5 Turbo ORT CUDA 首窗，预取 | 626.95 / 636.86 | 648.95 / 658.86 | 1310.16 / 1333.03 | 19.33 | 0.39702 |

v2ProPlus 的独立首窗 VITS 将首包 P50 从 225.89 ms 降到 175.60 ms。该选项保持 FP32 并额外加载一个声码器会话。FP16 本轮首包接近默认 FP32，整段 P50 略高。CUDA Graph 验证在 gpt_step 的 CUDA 节点划分阶段失败。

V5 Turbo ORT CUDA 的预取将整段 P50 从 1,904.11 ms 降到 1,310.16 ms，断流 P95 从 178.14 ms 降到 19.33 ms。TensorRT 的断流 P95 为 0 ms。

## 上游公开基准

AnifLive-TTS 在 RTX 5070 Ti 上测得的 keep-alive PCM 结果来自其自有参考音频、文本和十组会话。本机上表采用一条文本重复测量。各列用于观察量级和差距。[上游测量方法和原始结果](https://github.com/Hiruynk/AnifLive-TTS/blob/main/docs/BENCHMARKS.md#v15-http-measurements)

| AnifLive-TTS v1.5.0 | PCM 首包 P50 / P95（ms） | 可听 P50 / P95（ms） | 整段 P50 / P95（ms） | RTF P50 |
| --- | ---: | ---: | ---: | ---: |
| v2ProPlus TensorRT 11 | 65.70 / 89.37 | 75.70 / 99.37 | 189.27 / 238.13 | 0.09483 |
| V5 Turbo TensorRT 11 / Triton | 66.89 / 70.29 | 80.93 / 84.33 | 75.98 / 79.93 | 0.04728 |

## 复测

```powershell
alice-tts serve ./voice.json --device cuda --warmup-text "我知道了，接下来交给我。"
python tools/benchmark-runtime-http.py --text "我知道了，接下来交给我。" --runs 30 --output http-benchmark.json
```

CUDA 首窗独立 VITS 会话使用 `ALICE_NATIVE_TTS_FIRST_VITS_SESSION=1`。它多加载一个声码器会话。V5 Turbo 首窗使用 `ALICE_NATIVE_TTS_V5_FIRST_PCM_TOKENS=16`。启用 V5 ORT CUDA 首窗时默认使用预取。设置 `ALICE_NATIVE_TTS_V5_GPT_PREFETCH=0` 可测串行对照。TensorRT 声学引擎及参考配置见 [V5 连续播放实验](performance-v5-prefix-continuity.md)。
