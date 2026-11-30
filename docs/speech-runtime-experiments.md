# Speech Runtime 首轮实验

当前实验工作树的 R1 复测与 R2 表达接口见 [R1 / R2 实测](speech-runtime-r1-r2.md)。

2026 年 11 月 28 日，本轮在 `exp/speech-runtime-r1-r4` 上实现 R1 质量基准和 R4 Radio。实验以发布版 `6d6f60e` 为基础，使用参考分支快照 `5615ae5` 运行 Drama 3、V5、Irodori、v3 和 v4 相关实验。13 个完成的配置交付 176 条原始 WAV 和客观评分，固定场景合计计时 390 次。原始 WAV 和报告保存在本地实验目录，复现时请使用你有权使用的参考录音和模型。

## R1 质量基准

测试机为 Windows 11、Core Ultra 9 285K、RTX 5070 Ti 16 GB，NVIDIA 驱动 610.88。原生 CUDA 测试使用 ONNX Runtime 1.30.0 CUDA 13。语料有中、英、日语各 12 条，覆盖短回应、长叙述、数字与名称、疑问、情感和混合语言。前三组 v2Pro 使用同一对 `.ckpt/.pth`、同一英语参考 WAV 和 seed 1234。三份清单沿用之前的混合语言参考选项。Rust FP32/FP16 都直读原始权重，流式步长为 24 token，声码器噪声为 0。Python 使用 GPT-SoVITS v2Pro 的 FP16 CUDA 路径，batch size 1 和 `cut5`。Drama 3 使用参考分支的 audio.cpp v0.9.4 CUDA 13.3 适配器、Q2 权重、16 个 CPU 专家层、6 个线程、同一参考 WAV 和 seed 1234。四组各生成 24 条 WAV。

计时从发出 JSONL 请求开始，到首个 `audio` 事件或 `done`。每组加载后的第一条请求单列，随后预热，最后把同一条中文短句 `zh-dialogue` 在常驻 worker 上重复 30 次。每条语料首次输入的时序、PCM 分块和输出哈希也单独保存。可听起点和断流由到包时间、20 ms 预缓冲和 10 ms、−45 dBFS RMS 窗口估算。设备播放耗时需另测。

| CUDA 配置 | 首包 P50 / P95 ms | 整句 P50 / P95 ms | RTF P50 / P95 | 可听起点估算 P50 / P95 ms | 加载 / 冷首包 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2Pro Rust FP32 | 242.9 / 285.1 | 677.8 / 786.0 | 0.265 / 0.308 | 692.9 / 735.1 | 7,965 / 962 |
| v2Pro Rust FP16 | 231.3 / 287.0 | 650.8 / 746.0 | 0.255 / 0.292 | 681.3 / 737.0 | 6,515 / 1,025 |
| v2Pro PyTorch FP16 | 325.1 / 391.4 | 883.1 / 997.4 | 0.223 / 0.252 | 925.1 / 991.4 | 21,300 / 4,624 |
| Drama 3 Q2 | 333.9 / 358.5 | 1,603.4 / 1,675.8 | 0.539 / 0.564 | 553.9 / 578.5 | 13,150 / 975 |

四组的 96 条语料估算断流均为 0 ms，均未检测到满幅样本。四组在长句首包后的取消均返回 `cancelled`，同一会话下一请求成功。固定短句的 30 次 PCM 哈希计数依次为 30、1、1、1。FP32 的比特级差异需要按实际波形和听感判断。FP32 和 FP16 的短句输出约 2.56 秒，PyTorch 约 3.96 秒。PyTorch 整句时间更长，RTF 仍更低，因为它生成的音频更长。

| CUDA 配置 | 整卡采样显存峰值 MiB | GPU 峰值 | 进程树 CPU 峰值 | 进程树 RSS 峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| v2Pro Rust FP32 | 4,408 | 49% | 50.9% | 4,245 |
| v2Pro Rust FP16 | 3,634 | 58% | 46.8% | 3,913 |
| v2Pro PyTorch FP16 | 5,722 | 38% | 52.8% | 4,211 |
| Drama 3 Q2 | 14,983 | 100% | 26.6% | 20,411 |

资源采样约每 150 ms 一次。WDDM 显存读数涵盖整张卡，CPU 以全机逻辑处理器数归一化。这里是单 worker 请求，LLM 和 TTS 同卡常驻的场景留待单独测量。

### 客观音频指标

本地 Whisper Small 用语料指定的语言转写。CER/WER 以归一化后的总编辑数除以总参考单位，先用 NFKC 统一字符宽度，统一大小写，再移除标点。数字写法和中文繁简仍会影响结果。说话人分数使用同一 v2Pro `sv_embedding.onnx` 对参考和生成音频的 16 kHz 特征计算余弦，各语言报告中位数。这是同一参考下的诊断量，跨模型与跨语言的分数缺少听感校准。自然度、情感、音色保持、韵律、发音与拼接听感保留人工评分。

| CUDA 配置 | 中文 CER | 英文 WER | 说话人余弦中位数 中文 / 英文 | 最长句中低电平段 |
| --- | ---: | ---: | ---: | ---: |
| v2Pro Rust FP32 | 33.9%（85/251） | 8.5%（11/129） | 0.616 / 0.795 | 2,400 ms |
| v2Pro Rust FP16 | 35.9%（90/251） | 7.0%（9/129） | 0.622 / 0.799 | 2,300 ms |
| v2Pro PyTorch FP16 | 29.1%（73/251） | 8.5%（11/129） | 0.660 / 0.816 | 1,110 ms |
| Drama 3 Q2 | 26.7%（67/251） | 5.4%（7/129） | 0.451 / 0.678 | 610 ms |

长句停顿是这批数据中值得优先听测的样本。低电平段也可能是自然停顿，`report.json` 保留每句话的起止静音、最长句中低电平段和削波样本计数。

### V5 整段与语义首窗

在 `5615ae5` 的同一个可执行文件中进行 A/B。每个家族使用同一个本地 ABI-2 包、同一参考 WAV、同一个 GPT checkpoint、同一套官方 SoVITS 权重和 seed 1234。使用 ORT CUDA 路径，GPT 在 CPU，声学图在 CUDA。V5 声学图由参考分支的导出工具用上游 GPT-SoVITS `6d51ffc` 生成 FP16。Turbo 每窗 4 步，首窗 16 token。Dev 每窗 32 步、guidance 1.30，首窗 28 token。各模式生成 8 条中英文 WAV，并在 `zh-dialogue` 上预热后测 30 次。 [V5 官方权重](https://huggingface.co/lj1995/GPT-SoVITS/tree/8f88575/gsv-v5-pretrained)

| V5 模式 | 首包 P50 / P95 ms | 整句 P50 / P95 ms | RTF P50 / P95 | 可听起点 P50 ms（估算） | 断流 P95 ms（估算） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turbo 整段 | 775.8 / 784.9 | 1,613.4 / 1,628.6 | 0.464 / 0.468 | 995.8 | 0.0 |
| Turbo 首窗 | 600.3 / 608.7 | 1,942.4 / 1,966.0 | 0.589 / 0.596 | 640.3 | 189.8 |
| Dev 整段 | 1,929.9 / 2,134.2 | 3,974.2 / 4,274.2 | 1.142 / 1.228 | 2,149.9 | 544.6 |
| Dev 首窗 | 1,848.9 / 1,965.1 | 5,350.0 / 5,471.5 | 1.621 / 1.658 | 1,878.9 | 2,165.4 |

首窗让 Turbo 和 Dev 的首包中位数分别提前 175.5 ms 和 81.0 ms，整句耗时分别增加 329.0 ms 和 1,375.9 ms。`zh-dialogue` 从 3.48 秒变为 3.30 秒。四组都通过长句取消及复用，32 条 WAV 均未检测到满幅样本。八条语料中的最大估算断流分别达到 Turbo 首窗 646.9 ms 和 Dev 首窗 2,619.8 ms，适合把这两组放入拼接和连续播放的优先听测。

四组的加载时间约为 6.22、5.91、8.49、8.06 秒，冷首包约为 1.54、1.25、2.57、2.49 秒。整卡采样显存峰值为 3,977、3,950、4,098、3,950 MiB。原始报告包含每个 PCM 事件的时间和样本数，以及两侧相邻样本最大跳变。PCM 比较和设备上实际播放仍需听测确认。

参考分支的 11 月 25 日实验使用 TensorRT 11.2 声学 plan 和混合 FP16 GPT，标准句首包 P50 为 Turbo 185.2 → 57.9 ms、Dev 418.6 → 262.1 ms，估算断流 P95 均为 0 ms。该实验使用不同文本和每组 6 次计时。 [参考分支 V5 实验](https://github.com/mrickjin4698-del/alice-native-tts/blob/5615ae56cb4323c07b8cb2525f8ce8023abbc4d9/docs/performance-v5-first-pcm.md)

复测时在参考分支使用 `r1-cuda-ep` 构建 `alice-tts`，选择 `--device cuda`。按该分支的 ABI-2 导出指南准备同一包的 GPT、SoVITS 与参考。复制用例，只在首窗用例的 `environment` 中写入 `"ALICE_NATIVE_TTS_V5_FIRST_PCM_TOKENS": "16"`（Turbo）或 `"28"`（Dev）。整段用例省略环境变量。 [参考分支 ABI-2 导出指南](https://github.com/mrickjin4698-del/alice-native-tts/blob/5615ae56cb4323c07b8cb2525f8ce8023abbc4d9/docs/native-diffusion.md)

| V5 模式 | 中文 CER（5 条） | 英文 WER（3 条） | 说话人余弦中位数 中文 / 英文 |
| --- | ---: | ---: | ---: |
| Turbo 整段 | 25.0%（30/120） | 2.3%（1/44） | 0.605 / 0.787 |
| Turbo 首窗 | 23.3%（28/120） | 6.8%（3/44） | 0.586 / 0.767 |
| Dev 整段 | 34.2%（41/120） | 9.1%（4/44） | 0.659 / 0.817 |
| Dev 首窗 | 34.2%（41/120） | 0.0%（0/44） | 0.641 / 0.812 |

首窗的转写差异随语言和模型变化，英文只有 44 个参考词。语音质量和拼接听感需要结合盲听。基于已测的到包节奏，当前 ORT CUDA 配置保留整段作为实时播放对照。

### 日语

v2Pro PyTorch 和 Irodori v4.1 Small 各生成 12 条日语 WAV。两者用同一条英语参考 WAV、seed 1234 和 `ja` 请求。Irodori 使用 PyTorch 2.10.0+cu128、FP32 模型与编解码器、40 步采样，以及官方 SilentCipher 水印。Irodori 单次交付整句 PCM。 [Irodori 源码版本](https://github.com/Aratako/Irodori-TTS/tree/f01c08cd40c0afa62a862439a5de12f6dcf62054) · [Irodori 模型](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small/tree/2b28324) · [DACVAE 权重](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/tree/47376ee)

| 日语 CUDA 配置 | 首包 P50 / P95 ms | 整句 P50 / P95 ms | RTF P50 / P95 | CER | 说话人余弦中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2Pro PyTorch FP16 | 287.1 / 355.2 | 1,065.6 / 1,244.4 | 0.240 / 0.280 | 5.7%（18/318） | 0.757 |
| Irodori v4.1 Small FP32 | 1,054.9 / 1,105.5 | 1,056.0 / 1,106.4 | 0.193 / 0.202 | 4.7%（15/318） | 0.649 |

固定日语短句各测 30 次。v2Pro 和 Irodori 的可听起点估算 P50 为 447.1 和 1,814.9 ms，加载为 8.19 和 13.10 秒，冷首包为 2.01 和 1.55 秒。整卡显存采样峰值分别为 4,276 和 9,124 MiB。两组均为单一重复 PCM 哈希，均无满幅样本或估算播放断流。Irodori 的整句任务在发出请求 200 ms 后取消，返回时尚未交付样本，恢复请求重新加载模型，首包约 13.7 秒。

### v2ProPlus、v3 和 v4

三组使用与 V5 相同的 8 条中英文筛选语料，每组热测 `zh-dialogue` 30 次。v2ProPlus 通过本地 GPT-SoVITS v2Pro 发行版的 PyTorch CUDA 直读官方原始 checkpoint。实验分支的 Rust 直读入口当前支持 v2Pro，首轮 v2ProPlus Rust 尝试在模型加载阶段返回了这一限制。v3 和 v4 使用参考分支的 FP16 ABI-2 声学包及 ORT CUDA，输出为 24 kHz 和 48 kHz。

| 配置 | 首包 P50 / P95 ms | 整句 P50 / P95 ms | RTF P50 / P95 | 断流 P95 ms（估算） | 中文 CER / 英文 WER | 说话人余弦 中文 / 英文 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v2ProPlus PyTorch FP16 | 237.7 / 358.9 | 814.3 / 1,012.3 | 0.258 / 0.320 | 0.0 | 21.7% / 2.3% | 0.540 / 0.714 |
| v3 ORT CUDA | 1,434.3 / 1,578.1 | 2,980.5 / 3,879.1 | 0.859 / 1.118 | 566.6 | 22.5% / 6.8% | 0.640 / 0.821 |
| v4 ORT CUDA | 1,337.0 / 1,392.5 | 2,828.9 / 2,918.4 | 0.813 / 0.839 | 0.0 | 32.5% / 2.3% | 0.632 / 0.825 |

三组取消后都可复用，整卡采样显存峰值依次为 5,476、4,326、3,942 MiB。加载依次为 8.75、7.55、6.05 秒，冷首包为 3.87、2.56、1.99 秒。v3 在 `en-long` 有两个满幅样本。v4 热测短句的估算断流 P95 为 0 ms，八条语料中的最大估算断流为 254.3 ms。

## R4 Radio

`alice-tts fx radio` 从 stdin 读取原始单声道 `s16le`，边读边向 stdout 输出同采样率的 PCM。每个流使用独立状态，按顺序应用增益、300–3400 Hz 带通、无前瞻压缩、随信号变化的窄带噪声、软饱和与峰值保护。默认值为 +3 dB、24 dB 目标信噪比、1.15 饱和驱动和 4:1 压缩。信噪比在稳态正弦回归测试中允许 ±2 dB，随语音电平变化。滤波器系数按 RBJ 双二阶公式计算。 [W3C Audio EQ Cookbook](https://www.w3.org/TR/audio-eq-cookbook/)

Rust 应用可为每次合成创建 `audio_fx::Radio`，在 PCM 块之间调用 `set_params`，参数变化按 20 ms 时间常数平滑。`process` 原地处理且不分配堆内存。取消或切换会话时丢弃对应实例，DSP 不生成额外尾音样本。`fx off` 对完整 PCM 样本逐字节透传。

```powershell
cargo build --locked --release --features raw-checkpoint,r1-cuda-ep,server,pack-tools --bin alice-tts --example radio_fx_bench
./target/release/examples/radio_fx_bench.exe
```

| 48 kHz 单声道 | 每块样本 | 计时块数 | CPU P50 ms | CPU P95 ms |
| --- | ---: | ---: | ---: | ---: |
| 10 ms | 480 | 3,000 | 0.0113 | 0.0113 |
| 20 ms | 960 | 3,000 | 0.0225 | 0.0226 |

上表只计 DSP。20 ms 块的 P95 低于 1 ms 目标。下表是使用同一个 `fx` 二进制串接两种真实模型流的单次长句验证。首块传给效果进程到读回首字节的耗时涵盖本地进程间传输。

| 后端 | 采样率 | 源 PCM 块 | 首块往返 | 原始 → Radio 低电平前导 |
| --- | ---: | ---: | ---: | ---: |
| v2Pro Rust FP32 | 32 kHz | 12 | 0.114 ms | 240 → 250 ms |
| Drama 3 Q2 | 44.1 kHz | 55 | 0.101 ms | 40 → 40 ms |

两组都在模型发出 `done` 前读到 Radio PCM。输出样本数一致，真实分块和整段重放经相同效果后逐字节一致，旁路与原始 PCM 逐字节一致，未见满幅样本。峰值幅度分别为 21,290 和 22,112，低于 16 位满幅。两组在处理前后的到包时间中，按 20 ms 预缓冲估算均无断流。分块一致性可排查 DSP 在块边界重置导致的爆音，Radio 听感仍待人工盲听。

默认路径对照用同一 v2Pro CUDA FP32 用例各测 30 次。v0.1.0 CUDA 13 包和实验版关闭 Radio 时，首包 P50 为 231.2 → 229.9 ms，整句 P50 为 634.5 → 629.0 ms，RTF P50 为 0.248 → 0.246。首包和 RTF 中位数的变化均小于 1%。

```powershell
./target/release/alice-tts.exe synthesize ./voice.json --text-file ./input.txt --output - --format s16le |
  ./target/release/alice-tts.exe fx radio --sample-rate 32000 |
  ffmpeg -f s16le -ar 32000 -ac 1 -i pipe:0 ./radio.wav
```

示例使用 PowerShell 7.4+ 的二进制管道，`--sample-rate` 与模型实际输出一致。`fx radio --sample-rate 32000 --snr-db off` 可以单独关闭噪声，其他效果仍生效。

## 复现与听测

基准使用 Python 3.11+ 和 `psutil`。评分使用本地 `openai-whisper`、PyTorch、`numpy`、`scipy`、`soundfile` 和 ONNX Runtime。Rust Radio 可直接构建使用。以下配置路径以 JSON 所在目录为基准。使用与本机构建匹配的 ONNX Runtime 及 CUDA 库，Windows 可在各用例的 `environment` 设置 `Path` 和 `ORT_DYLIB_PATH`。

```json
{
  "cases": [
    {
      "id": "v2pro-rust-fp32",
      "executable": "../release/alice-tts.exe",
      "model": "./voice.json",
      "device": "cuda",
      "languages": ["zh", "en"],
      "request_languages": {"zh": "auto", "en": "auto"},
      "sampling": {"precision": "fp32", "seed": 1234, "chunk_tokens": 24},
      "latency_repeats": 30,
      "latency_prompt": "zh-dialogue",
      "cancel_prompt": "zh-long"
    }
  ]
}
```

`sampling` 记录预先设置在模型清单中的参数。用 `options` 传递 CLI 运行时选项，用 `cancel_after_ms` 在整句后端收到首包前测试取消，用 `prompt_ids` 选小样本，用 `files` 追加需要校验的模型文件。已有 ABI-2 目录可用 `reference_audio` 指定离线评分用的原参考 WAV。

```powershell
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/experiments/cases.json --output ./target/quality
python -X utf8 tools/benchmark-speech-quality.py score --report ./target/quality/report.json --whisper ./models/small.pt --speaker-model ./models/sv_embedding.onnx --device cuda
python -X utf8 tools/benchmark-speech-quality.py radio --config ./target/experiments/cases.json --case v2pro-rust-fp32 --case drama3-q2 --effect ./target/release/alice-tts.exe --output ./target/radio-live
python -X utf8 tools/benchmark-speech-quality.py blind --output ./target/listening --seed 1234 --pair radio zh-long ./target/radio-live/v2pro-rust-fp32/raw.wav ./target/radio-live/v2pro-rust-fp32/radio.wav
```

`run` 写入原始 WAV、请求明细、权重和可执行文件哈希、资源采样峰值与 worker 日志。`radio` 写入真实流的原始和处理后 WAV。`blind` 随机化组顺序和每组 A/B 顺序，写出音频、含文本的 1–5 分量表和单独的答案文件。听测时给评审 `audio/`、`ratings.csv`，保留答案文件到评分结束。合成自然度、情感、音色保持、韵律、发音和拼接记录均待人工评审。

本次输出和本机用例 JSON 位于 `target/speech-runtime-experiment/`。复用这些配置时，输出传入一个新目录。各用例子目录保留原始 WAV 与 worker 日志。

| 目录 | 内容 |
| --- | --- |
| `quality-baseline/` | v2Pro 三种路径和 Drama 3 的 `report.json`、`scores.json` |
| `v5-and-ja/` | 两个 V5 家族的整段与首窗，以及 v2Pro 日语 |
| `irodori-eager/` | Irodori 日语、取消与恢复 |
| `additional-family-baseline/` | v3、v4 和 v2ProPlus Rust 加载日志 |
| `v2proplus-baseline/` | v2ProPlus PyTorch CUDA |
| `default-comparison/` | v0.1.0 与实验版关闭 Radio 的对照 |
| `radio-verified/` | Radio 实时串流验证，含处理前后到包时间 |
| `listening/` | 10 组中英文和 Radio 盲听，`ja/` 有 2 组日语盲听 |

默认构建通过 29 项测试。启用原始权重和 CUDA 功能的构建用本地模型包通过 36 项测试。上面的 `synthesize | fx radio | ffmpeg` 管道也生成了可解析的 32 kHz 单声道 PCM16 WAV。

## 下一步

优先盲听中英文长句的停顿、V5 首窗拼接和 Radio 的底噪。用同一说话人的短句与长句确认错误来自发音、文本归一化还是声学模型之后，再选 R2 的首个表达控制项。
