# Alice TTS 与 AnifLive-TTS v1.5.0 对照

此清单跟踪 Alice 的原始权重直读、语言前端、表达和流式集成。当前实验集中在 Windows 推理与应用接入。对照对象是 2026 年 11 月发布的 AnifLive-TTS v1.5.0。[AnifLive-TTS v1.5.0](https://github.com/Hiruynk/AnifLive-TTS/releases/tag/v1.5.0)

| 能力 | Alice 实验分支 | 仍有差距 |
| --- | --- | --- |
| v2ProPlus | Rust 读取原始 `.ckpt` 和 `.pth`。Windows CPU 和 CUDA 通过实际出音测试。FP32 默认，CUDA FP16 可选 | 已加入全阶段 TensorRT 和可选的并行构建。初次构建内存引擎仍占主要耗时。[冷启动复测](native-v2proplus-tensorrt.md#冷启动与首请求诊断) |
| V5 | Turbo 和 Dev 使用 ABI-2。Turbo 的 TensorRT 首窗和 ORT CUDA 均通过 HTTP 端到端测试 | 整段预取已降低 Dev 的估算断流，低延迟首窗的稳定性与 32 步去噪仍有差距 |
| 五种语言 | 普通话、英语和粤语可由 Rust 分词。日语可选 Rust 前端和 NAIST-JDIC。原始 checkpoint 支持粤语、日语、韩语参考转写。韩语由本机 GPT-SoVITS 分词，Rust 运行推理 | 韩语的纯 Rust 分词 |
| HTTP、增量合成与集成 | OpenAI 风格 WAV/PCM，GPT-SoVITS 风格 `/tts` GET/POST。WebSocket 可按标点自动提交或手动刷新。Python 同步和异步客户端支持参考管理和表达强度 | 第三方接口的采样参数、语速和额外分块策略 |
| 声音与表达 | v2Pro/v2ProPlus 与 V5 Turbo/Dev 支持按标签逐句选参考并允许显式覆盖。直读 checkpoint 支持在线 WAV 录入、重启后的参考特征复用和显式声学混合。[R3 实验](reference-intelligence.md) | V5 在线 WAV 预处理，更多声音的表达听评 |
| 平台与训练 | Windows x64 CPU、CUDA 及适用模型的原生 TensorRT。已有 CLI 和管道适合应用嵌入 | Linux Docker、Apple Silicon 和 Studio 训练暂缓 |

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

## V5 整段预取

ORT CUDA 支持在完整文本片段模式下提前运行下一段的前端和 GPT。设 `ALICE_NATIVE_TTS_V5_GPT_PREFETCH=1`，并留空首窗 token 配置。保留相同的 Turbo 或 Dev ABI-2 图、参考音频、种子 1234 和上表短句。每组预热 3 次后记录 15 次 HTTP PCM。断流统计取每次请求的最大播放缺口，再计算 P95。

| 模型 | 模式 | 首包 P50 / P95（ms） | 可听 P50 / P95（ms） | 整段 P50 / P95（ms） | 断流 P95（ms） |
| --- | --- | ---: | ---: | ---: | ---: |
| Turbo | 整段串行 | 772.62 / 803.52 | 972.62 / 1003.52 | 1604.90 / 1703.66 | 0.00 |
| Turbo | 整段预取 | 818.72 / 859.45 | 1018.72 / 1059.45 | 1273.68 / 1325.40 | 0.00 |
| Dev | 整段串行 | 1842.17 / 1914.41 | 2042.17 / 2114.41 | 3740.92 / 3817.96 | 294.17 |
| Dev | 整段预取 | 1807.13 / 1961.53 | 2007.13 / 2161.53 | 3297.45 / 3439.81 | 0.00 |

Turbo 整段 P50 下降 20.6%，首包 P50 增加 46.11 ms。Dev 整段 P50 下降 11.9%，本组 15 次请求的估算断流均为 0 ms。各组首个留存 WAV 的长度为 167,040 个样本，串行和预取波形的相对 L2 分别为 Turbo 0.107% 和 Dev 0.153%。

另测 CUDA GPT 后，Turbo 首窗整段 P50 从 1351.15 ms 增至 1450.64 ms，Dev 从 4616.44 ms 增至 4658.60 ms。整段预取使用 CPU GPT，完整片段模式通过配置开启预取。

## v2ProPlus TensorRT 冷启动复核

Windows RTX 5070 Ti 使用同一组原始权重、参考和短句。FP32 构建级别 0 从进程启动到 HTTP 就绪耗时 126.40 秒。级别 1 的复测为 130.28 秒，首包和整段 P50 分别为 95.83 ms 和 396.93 ms。级别 0 的首包和整段 P50 为 136.49 ms 和 559.34 ms。级别 1 首次测试在就绪后的首个请求遇到连接重置。带阶段日志的复测完成 3 次预热和 15 次测量。新一轮复测定位到 FP32 波形解码的原生访问冲突，并记录了每个引擎的构建和释放耗时。[诊断、修复与启动对照](native-v2proplus-tensorrt.md#冷启动与首请求诊断)

## 表达与语言验证

原始 v2ProPlus 权重在 CUDA 上通过在线录入、重启恢复、删除与重复 ID 检查。使用粤语、日语和韩语转写录入参考后均完成合成。原始 v2Pro 权重的 Windows CPU 路径也通过参考录入、0.35 强度合成和删除测试。关闭 Python 分词辅助后，粤语和配置了本地 NAIST-JDIC 的日语分别通过目标文本和默认参考转写验证。

Turbo 和 Dev 均使用同一家族同一组权重制备的参考条件验证 ORT CUDA 与 TensorRT。强度 0 使用默认参考。相对再次合成默认请求，归一化 PCM 的重复误差在 ORT CUDA 小于 0.00022，两个 TensorRT 样本逐样本相同。四种后端组合的 0.35 与 1 强度输出都有可测波形变化。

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

CUDA 首窗独立 VITS 会话使用 `ALICE_NATIVE_TTS_FIRST_VITS_SESSION=1`。它多加载一个声码器会话。V5 Turbo 首窗使用 `ALICE_NATIVE_TTS_V5_FIRST_PCM_TOKENS=16`。启用 V5 ORT CUDA 首窗时默认使用预取。设置 `ALICE_NATIVE_TTS_V5_GPT_PREFETCH=0` 可测串行对照。留空首窗 token 配置并设置 `ALICE_NATIVE_TTS_V5_GPT_PREFETCH=1` 可复测整段预取。TensorRT 声学引擎及参考配置见 [V5 连续播放实验](performance-v5-prefix-continuity.md)。
