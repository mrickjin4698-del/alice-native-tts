# R1 质量基线与 R2 表达控制

2026 年 11 月 29 日在 Windows、Core Ultra 9 285K、RTX 5070 Ti 16 GB 上复测。CUDA 路径用 ONNX Runtime 1.30.0 和 CUDA 13。原生 TensorRT 路径用 TensorRT 11.2.1。测试以 JSONL worker 通过管道交付的原始单声道 PCM16 为准，推理种子为 1234。音频和生成的报告保存在本地实验目录。

## R1 质量基线

固定语料在 `tools/speech-quality-corpus.jsonl`，中文、英文、日文各 12 条。语料包含短回答、长叙述、数字和专有名词、疑问、感叹、不同情绪及混合语言。原始 checkpoint 各组走同一个英语参考，中文和日语检验跨语言克隆。V5 同一家族的整段和首窗使用相同 ABI-2 包、参考、精度与采样参数。Turbo 为 16 token、4 步，Dev 为 28 token、32 步及 guidance 1.30。日语使用本地 NAIST-JDIC。已测语种和未产出音频的请求都保留在清单中。

每个配置启动新的 worker，记录就绪及冷首句，然后预热，再把 `zh-dialogue` 重复 30 次。其余语料记录常驻 worker 首次遇到文本时的耗时。First PCM 从请求发出到接收首个 PCM 事件，整段耗时到 `done`。可听起点按 20 ms 播放预缓冲及 −45 dBFS 的 10 ms RMS 窗估算，断流取每次请求缓冲耗尽时间之和。显存峰值为 WDDM 下整卡采样值，采样间隔约 150 ms。

### 热测与冷启动

本轮新增 169 条成功 WAV 和 330 次热请求。三组 v2Pro 系列各跑 36 条，`ja-long` 在生成结束前耗尽语义预算，按失败计。V5 每种模式用相同的 8 条中英日语料。11 个配置都返回了取消结果，随后在同一 worker 成功合成。整卡显存峰值包括桌面及其它活跃 GPU 进程。

| 配置 | 成功 WAV | 首包 P50 / P95 ms | 可听 P50 / P95 ms | 整段 P50 / P95 ms | RTF P50 / P95 | 断流 P95 ms | 整卡显存峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2Pro CUDA FP32 | 35 | 275.1 / 357.3 | 315.1 / 397.3 | 1084.4 / 1250.6 | 0.277 / 0.320 | 0.0 | 5168 |
| v2ProPlus CUDA FP32 | 35 | 255.1 / 341.0 | 295.1 / 381.0 | 1037.1 / 1170.1 | 0.266 / 0.300 | 0.0 | 5050 |
| v2ProPlus TensorRT FP32 | 35 | 101.7 / 136.5 | 141.7 / 176.5 | 435.4 / 509.6 | 0.112 / 0.131 | 0.0 | 10224 |
| V5 Turbo ORT CUDA 整段 | 8 | 876.5 / 1179.8 | 1096.5 / 1399.8 | 1830.2 / 2481.8 | 0.526 / 0.713 | 0.0 | 10777 |
| V5 Turbo ORT CUDA 首窗 | 8 | 683.5 / 714.8 | 723.5 / 754.8 | 1444.2 / 1485.6 | 0.438 / 0.450 | 65.3 | 4476 |
| V5 Dev ORT CUDA 整段 | 8 | 1903.8 / 4477.7 | 2123.8 / 4697.7 | 3840.3 / 8047.4 | 1.104 / 2.312 | 2430.2 | 11603 |
| V5 Dev ORT CUDA 首窗 | 8 | 1916.5 / 3757.3 | 1946.5 / 3787.3 | 4896.2 / 6970.0 | 1.484 / 2.112 | 2197.0 | 11832 |
| V5 Turbo TensorRT 整段 | 8 | 268.2 / 398.5 | 488.2 / 618.5 | 606.4 / 749.4 | 0.174 / 0.215 | 0.0 | 11253 |
| V5 Turbo TensorRT 首窗 | 8 | 155.5 / 212.0 | 195.5 / 252.0 | 613.8 / 748.1 | 0.186 / 0.227 | 0.0 | 11087 |
| V5 Dev TensorRT 整段 | 8 | 294.6 / 310.6 | 514.6 / 530.6 | 609.6 / 632.6 | 0.175 / 0.182 | 0.0 | 11044 |
| V5 Dev TensorRT 首窗 | 8 | 284.4 / 315.8 | 314.4 / 345.8 | 821.5 / 869.2 | 0.249 / 0.263 | 0.0 | 11197 |

| 配置 | 进程到就绪 s | 冷首包 ms | 30 次热请求的 PCM 哈希数 |
| --- | ---: | ---: | ---: |
| v2Pro CUDA FP32 | 6.92 | 745.4 | 30 |
| v2ProPlus CUDA FP32 | 7.32 | 717.3 | 30 |
| v2ProPlus TensorRT FP32 | 106.94 | 149.5 | 1 |
| V5 Turbo ORT CUDA 整段 | 6.18 | 1493.3 | 30 |
| V5 Turbo ORT CUDA 首窗 | 6.57 | 1443.5 | 30 |
| V5 Dev ORT CUDA 整段 | 8.06 | 2459.0 | 30 |
| V5 Dev ORT CUDA 首窗 | 8.68 | 2667.0 | 30 |
| V5 Turbo TensorRT 整段 | 5.55 | 467.8 | 1 |
| V5 Turbo TensorRT 首窗 | 5.55 | 250.8 | 1 |
| V5 Dev TensorRT 整段 | 4.79 | 362.1 | 1 |
| V5 Dev TensorRT 首窗 | 5.71 | 745.3 | 1 |

v2ProPlus 的 TensorRT 首包 P50 为 101.7 ms，已接近路线图的短句实时目标。其就绪时间包括原始 checkpoint 的并行内存引擎构建。CUDA 两组适合就绪时间较短的常驻方案，本轮日语长句仍需调用方分句。TensorRT Turbo 首窗明显缩短可听等待，TensorRT Dev 整段更快完成。ORT CUDA Dev 保留为长耗时对照，其两种模式在本轮都有超过 2 秒的断流 P95。

### 转写、音色和连续性

R1 转写使用本机 Whisper Small，英文按词统计 WER，中文和日语按字符统计 CER。NFKC、大小写和标点会归一化。数字写法、中文繁简和日语表记差异仍可能计入错误。说话人相似度用 `sv_embedding.onnx` 的嵌入余弦作为诊断量。削波和静音用原始 PCM 检查。

| 配置 | 中文 CER | 英语 WER | 日语 CER | 说话人余弦 P50 中 / 英 / 日 |
| --- | ---: | ---: | ---: | ---: |
| v2Pro CUDA FP32 | 17.5% (44/251) | 11.6% (15/129) | 6.4% (17/265) | 0.559 / 0.661 / 0.690 |
| v2ProPlus CUDA FP32 | 15.9% (40/251) | 10.1% (13/129) | 4.9% (13/265) | 0.568 / 0.649 / 0.693 |
| v2ProPlus TensorRT FP32 | 15.9% (40/251) | 10.1% (13/129) | 4.9% (13/265) | 0.568 / 0.649 / 0.693 |
| V5 Turbo ORT CUDA 整段 | 13.4% (11/82) | 20.0% (9/45) | 16.0% (8/50) | 0.600 / 0.788 / 0.724 |
| V5 Turbo ORT CUDA 首窗 | 17.1% (14/82) | 26.7% (12/45) | 16.0% (8/50) | 0.586 / 0.769 / 0.692 |
| V5 Dev ORT CUDA 整段 | 28.0% (23/82) | 26.7% (12/45) | 16.0% (8/50) | 0.662 / 0.818 / 0.764 |
| V5 Dev ORT CUDA 首窗 | 26.8% (22/82) | 15.6% (7/45) | 16.0% (8/50) | 0.655 / 0.808 / 0.749 |
| V5 Turbo TensorRT 整段 | 14.6% (12/82) | 20.0% (9/45) | 16.0% (8/50) | 0.588 / 0.782 / 0.696 |
| V5 Turbo TensorRT 首窗 | 18.3% (15/82) | 24.4% (11/45) | 16.0% (8/50) | 0.580 / 0.767 / 0.676 |
| V5 Dev TensorRT 整段 | 26.8% (22/82) | 24.4% (11/45) | 16.0% (8/50) | 0.655 / 0.834 / 0.751 |
| V5 Dev TensorRT 首窗 | 26.8% (22/82) | 17.8% (8/45) | 16.0% (8/50) | 0.654 / 0.820 / 0.752 |

本轮 169 条成功 WAV 均有活跃语音，满幅样本计数为 0。最长句内低电平段约 1.33 s，逐句统计和原始波形随清单保留。V5 每组只有 45 个英语参考词，首窗引起的转写变化随模型而异。

统一索引也保留首轮 13 个配置的 176 条原始 WAV、390 次热请求与评分，合计 24 个配置、345 条 R1 WAV。v3、v4 的归档覆盖中英整段和长句。Drama 3 Q2 在归档中通过中英流式和取消，其中整卡采样达到 14,983 MiB。Irodori Small 在日语组是整句交付，12 条 CER 为 4.7%。各组保留当前或归档标签及实际权重、后端、采样、语言和原始报告，供按部署场景筛选。[首轮配置与结果](speech-runtime-experiments.md)

V5 的每包时间和样本数随原始 WAV 留存。连续性诊断以分块边界处的样本跳变和前后约 5 ms 邻域的步长 P99 对照，标记高于 1,024 PCM16 单位且超过邻域四倍的边界供复听。每个样本的首块可播放时长、断流估计和完整音频长度也单独记录。

| V5 对照 | 中文短句首块可播放时长 整段 → 首窗 ms | 8 条语料的最大估算断流 整段 → 首窗 ms |
| --- | ---: | ---: |
| Turbo ORT CUDA | 1,620 → 300 | 0.0 → 699.8 |
| Dev ORT CUDA | 1,620 → 780 | 2,046.5 → 2,641.0 |
| Turbo TensorRT | 1,620 → 300 | 0.0 → 105.4 |
| Dev TensorRT | 1,620 → 780 | 0.0 → 156.5 |

64 条 V5 WAV 的分块边界有 0 处命中上述跳变规则。TensorRT 两个首窗组的短句热测断流 P95 都为 0 ms，长语料仍出现估算缺口。两类证据分别描述波形拼接与到包连续性。

### 盲听

盲听包包含 25 对样本，随机化比较组和组内顺序，保留原始 WAV、同音色参考锚点、语料场景和评分表。评审按自然度、场景情绪匹配、音色保持、韵律和发音独立评分，并记录拼接或噪声位置。答案表单独保存在本机。人工评分和听感结论目前标记为 **未验证**。

## R2 表达控制

`Session::delivery_capabilities()` 和 JSONL 的 `ready.delivery` 描述当前声音的实际模式、支持的控制项和参考标签。`Session::synthesize_with_delivery()` 以及 JSONL 的 `synthesize.delivery` 按句选择模型条件。有情绪、语速、风格标签时精确匹配，命名参考可以直接指定。`intensity` 控制声学条件插值，`0` 使用默认参考。缺少可映射的条件返回 `unsupported_delivery`，成功时回传实际参考和强度。HTTP 和 WebSocket 继续使用已有的 `expression`。[JSONL 示例](standalone.md#按句指定说法)

真实对照用同一 v2ProPlus 原始 GPT / SoVITS checkpoint、英语参考库、文本、种子、CUDA FP32 模式。`calm`、`slightly_slow`、`reassuring` 同时匹配一个语速较缓的参考。分别测普通请求和强度 0.35 的表达请求。原来的合成入口继续处理省略 `delivery` 的请求。表达条件在模型内部应用。

| v2ProPlus CUDA FP32 | 首包 P50 / P95 ms | 可听 P50 / P95 ms | 整段 P50 / P95 ms | 断流 P95 ms |
| --- | ---: | ---: | ---: | ---: |
| R2 前固定参考 | 238.5 / 619.2 | 398.5 / 779.2 | 745.6 / 1,677.1 | 0.0 |
| R2 固定参考 | 227.4 / 294.1 | 387.4 / 454.1 | 713.9 / 861.8 | 0.0 |
| R2 `delivery` 强度 0.35 | 259.7 / 309.9 | 599.7 / 649.9 | 932.3 / 1,043.0 | 0.0 |

每组预热后测 30 次相同英语句子。旧版与新版固定参考的两条语料样本数一致，PCM 相对 L2 差异低于 `4.4e-6`。默认请求继续从原入口合成。标签选择、直接选择参考 ID 与已有 `expression` 在相同强度下的 PCM 相对 L2 差异不超过 `5.1e-6`。强度 0 复现默认音频，强度 1 也产出完整 WAV。

两条英语的转写用本机 Whisper Medium。有效语音跨度取首尾活跃帧之间的长度，保留句内停顿。

| 文本 | 有效语音跨度 固定 → 0.35 s | 识别错误数 固定 → 0.35 | 音色余弦 固定 → 0.35 |
| --- | ---: | ---: | ---: |
| When you are ready, we can take the next step together. | 2.51 → 3.01 | 2 → 0 / 11 词 | 0.6947 → 0.7044 |
| I can stay with you until everything is ready. | 2.36 → 2.49 | 0 → 0 / 9 词 | 0.7268 → 0.7123 |

0.35 条件在两句中都延长了有效语音跨度，首句的前导停顿也更长。第二句音色余弦略降。留存同一声音的固定、0.35 和 1 强度 WAV，情绪匹配和自然度留待盲听评分。

请求带 `delivery` 和 `expression` 时被拒绝。不存在的标签、标签与指定参考不一致及单独给 0.35 强度都返回 `unsupported_delivery`，出错后普通请求仍成功。实际加载 Irodori Small 时能力为 `unsupported`，附带情绪标签的请求在发出 PCM 前返回相同错误。

## 原始材料与复测

本机实验目录为 `target/roadmap-r1-r2/20261129-181835/`。三组 v2Pro 系列在同一条日语语料上触发了语义预算上限，因此 `run` 退出码为 1，其余组和原始 WAV 正常写出。

| 文件或目录 | 内容 |
| --- | --- |
| `r1-current-cases.json`、`r1-current/` | 本轮用例、权重指纹、JSONL 请求记录、R1 WAV 和逐句评分 |
| `r1-baseline-index.json`、`v5-continuity.json` | 新旧报告索引、冷文本统计、V5 首窗和分块边界数据 |
| `r2-cases.json`、`r2-corpus.jsonl`、`r2-measured/` | R2 两条文本、90 次热请求、WAV 和评分 |
| `r2-verification.json`、`r2-strength-*.wav` | 实际映射、默认路径、强度端点和不支持的模型验证 |
| `reviewer.zip` | 25 对盲听样本及评分表，答案存于本机 `blind-review/answer-key.json` |

```powershell
cargo build --locked --release --bin alice-tts --features raw-checkpoint,server,pack-tools,r2-trt-native-cuda-vits,native-ja
python -X utf8 tools/benchmark-speech-quality.py run --config ./r1-current-cases.json --output ./r1-current
python -X utf8 tools/benchmark-speech-quality.py score --report ./r1-current/report.json --whisper ./small.pt --speaker-model ./native-assets/sv_embedding.onnx --device cuda
python -X utf8 tools/benchmark-speech-quality.py run --config ./r2-cases.json --corpus ./r2-corpus.jsonl --output ./r2-measured
```

用相同的模型与后端配置，`environment` 填入本机 ONNX Runtime、CUDA 和 TensorRT DLL 位置。V5 整段与首窗成对配置 `ALICE_NATIVE_TTS_V5_FIRST_PCM_TOKENS`。日语原生前端需 `native-ja` 和 `ALICE_NATIVE_TTS_JA_DICTIONARY`。R2 配置给需要测试表达的用例增加与 JSONL 相同的 `delivery` 对象。复测前准备具备使用权的模型和参考 WAV。早期归档的配置和结果见 [Speech Runtime 首轮实验](speech-runtime-experiments.md)。
