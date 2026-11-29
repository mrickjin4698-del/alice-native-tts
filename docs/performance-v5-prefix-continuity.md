# V5 首窗断流验证

本实验在 `exp/v5-prefix-continuity` 上针对参考版本 `5615ae5` 复测。硬件为 Core Ultra 9 285K、RTX 5070 Ti 16 GB、Windows 11、驱动 610.88。ORT CUDA 使用 ONNX Runtime 1.30.0，GPT 在 CPU 执行。原生 TensorRT 使用 11.2.1.2、共享的混合 FP16 GPT opt5 引擎和各自的 V5 声学引擎。两条路线使用同一 GPT checkpoint、同一 Turbo 或 Dev SoVITS checkpoint、同一英语参考 WAV、同一组文本和 seed 1234。原生 TensorRT 使用混合精度图，各后端的舍入和波形可有差异。 [NVIDIA TensorRT 下载](https://developer.nvidia.com/tensorrt/download/11x#trt_11_2_1)

`zh-dialogue` 为「我知道了，接下来交给我。」，常驻 worker 预热后每组计时 30 次。完整语料中另保留 `zh-long` 和 `en-long`。Turbo 首窗为 16 token，声学窗 4 步。Dev 首窗为 28 token，声学窗 32 步，guidance 1.30。JSONL 计时从发送请求到首个 `audio` 或 `done`。断流按逐包时间和样本数模拟，在首包后预缓冲 20 ms，统计一次请求中所有缓冲耗尽区间之和。P95 取 30 次请求的分位数。

## 断流原因

旧流程在 GPT 生成达到首窗阈值时暂停，执行特征解码、扩散和声码器。首包扣除 120 ms 右侧上下文、40 ms 交叉淡化和前导低电平帧，交付的可播放长度进一步缩短。发出首包后，GPT 从刚才的 token 继续生成，声学路径随后为剩余内容再跑一个窗，继续生成声码器所需的 mel。

在 ORT CUDA 的固定短句上，Turbo 首包为 300 ms PCM，下一包间隔中位数为 508.3 ms。20 ms 预缓冲耗尽后，第二包前仍空等约 188.3 ms。Dev 首包为 780 ms PCM，下一包间隔中位数为 1,505.4 ms，第二包前空等约 705.4 ms。短句被逗号分成两个片段，Dev 还要等下一片段的声学计算，第三包前空等中位数约 1,453.0 ms。Dev 的整段模式在相同文本也出现了断流。

阶段计时显示，Turbo 首窗的两段文本总计约 889 ms GPT、449 ms 特征、240 ms 去噪、390 ms 声码器。整段约 863、323、158、241 ms。Dev 的首窗共有 96 次去噪步，热请求去噪中位数约 3.8 秒，是其计算成本的主要来源。附加的首窗让几个重阶段在同一请求中多执行了一轮。

## 实验改动

- 开启 ORT CUDA 首窗时默认启用有界预取。设置 `ALICE_NATIVE_TTS_V5_GPT_PREFETCH=0` 可复测串行路径。CPU 线程从首窗阈值继续生成语义 token，CUDA 同时执行本窗声学解码。下一文本片段的前端和 GPT 可在当前片段渲染期间工作。主线程仍按顺序输出 PCM、维护扩散种子和跨窗衔接。取消会停止生成、丢弃有界队列并等待线程退出。
- 声学图复用原有去掩码导出器。扩散窗按实际帧数执行，DiT 内部的全真注意力掩码可省去。用于固定提示区和控制状态更新的 `generation_mask` 继续参与计算。TensorRT 对照只重建 `dit_step` 引擎，复用原有目标特征、条件、声码器和 GPT 引擎。 [去掩码导出说明](performance-native-diffusion-tensorrt.md#v5-dev-去噪)

## 实测

下表是标准短句热测。当两个值用斜线连接时，顺序为 P50 / P95，时间单位均为毫秒。

| 后端 | 家族 | 模式 | 首包 优化前 → 后 | 整段 优化前 → 后 | 断流 P95 优化前 → 后 |
| --- | --- | --- | ---: | ---: | ---: |
| ORT CUDA | Turbo | 整段 | 764.0 / 803.7 → 792.5 / 1,080.2 | 1,592.3 / 1,667.8 → 1,645.2 / 2,061.6 | 0.0 → 0.0 |
| ORT CUDA | Turbo | 首窗 | 615.7 / 635.6 → 662.2 / 735.7 | 1,982.7 / 2,019.9 → 1,387.8 / 1,514.9 | 197.3 → 62.2 |
| ORT CUDA | Dev | 整段 | 2,027.4 / 2,121.3 → 1,885.1 / 3,980.6 | 4,130.6 / 4,310.2 → 3,795.7 / 7,952.0 | 602.7 → 2,516.2 |
| ORT CUDA | Dev | 首窗 | 1,926.7 / 2,130.9 → 1,780.8 / 3,855.8 | 5,595.6 / 6,082.0 → 4,601.3 / 6,867.3 | 2,541.8 → 1,713.1 |
| TensorRT | Turbo | 整段 | 123.2 / 153.5 → 118.0 / 305.0 | 270.8 / 318.8 → 261.4 / 636.1 | 0.0 → 0.0 |
| TensorRT | Turbo | 首窗 | 70.1 / 94.2 → 57.8 / 86.9 | 292.6 / 344.8 → 239.1 / 329.1 | 0.0 → 0.0 |
| TensorRT | Dev | 整段 | 508.1 / 555.8 → 293.2 / 331.1 | 1,073.4 / 1,174.2 → 619.2 / 657.8 | 0.0 → 0.0 |
| TensorRT | Dev | 首窗 | 470.0 / 503.4 → 282.2 / 305.5 | 1,379.7 / 1,442.9 → 806.9 / 840.0 | 0.0 → 0.0 |

### Dev 的 TensorRT 特征引擎

原优化级别 3 的 Dev 特征引擎在就绪后的第一条真实请求触发 Windows 访问冲突 0xc0000005。逐图跟踪定位到 `target_features.plan`。用同一 ONNX 图、原动态形状范围、优化级别 2、默认 tactic 和 2 GiB workspace 重建后，整段与首窗均通过三个真实文本。上表 Dev 的两轮 TensorRT 使用这份相同的兼容特征引擎。构建脚本已采用验证过的设置。

长句各保留一次完整计时，下表是该次请求的累计估算断流，单位为毫秒。

| 后端 | 家族 | 模式 | 中文长句 优化前 → 后 | 英文长句 优化前 → 后 |
| --- | --- | --- | ---: | ---: |
| ORT CUDA | Turbo | 整段 | 0.0 → 0.0 | 0.0 → 0.0 |
| ORT CUDA | Turbo | 首窗 | 1,015.3 → 217.5 | 1,788.8 → 206.0 |
| ORT CUDA | Dev | 整段 | 0.0 → 0.0 | 0.0 → 0.0 |
| ORT CUDA | Dev | 首窗 | 3,428.6 → 616.1 | 3,427.3 → 613.7 |
| TensorRT | Turbo | 整段 | 0.0 → 0.0 | 0.0 → 0.0 |
| TensorRT | Turbo | 首窗 | 0.0 → 0.0 | 0.0 → 0.0 |
| TensorRT | Dev | 整段 | 0.0 → 0.0 | 0.0 → 0.0 |
| TensorRT | Dev | 首窗 | 0.0 → 0.0 | 0.0 → 0.0 |

### 单独启用预取

在原 ORT 声学图上，每个家族各计时 8 次。

| 家族 | 首包 P50 / P95 ms | 整段 P50 / P95 ms | 断流 P95 ms |
| --- | ---: | ---: | ---: |
| Turbo | 667.7 / 688.4 | 1,393.1 / 1,450.8 | 40.5 |
| Dev | 1,974.8 / 2,212.7 | 5,160.0 / 5,435.3 | 1,839.1 |

单独预取的 6/6 个语料样本保持同一 PCM 分块长度，0/6 个逐样本相同。同长度波形对的最大相对 L2 为 0.113772%。

两个去掩码图在 PyTorch 的 400、592、965 帧探针中分别与原图逐值一致。CUDA 后端的同模式 WAV 保持同样的分块长度。各对齐波形的最大相对 L2 为 7.41%，自然度与拼接听感有待人工比较。TensorRT Dev 首窗的去噪中位数从 1,147 ms 降到 578 ms。原始 WAV 和按文本计算的波形差保存在本地汇总中。

### Turbo 20 token 首窗

ORT CUDA 保持预取和去掩码，首窗从 16 调至 20 token，首个可播放块的长度中位数为 460.0 ms。首包 P50 / P95 为 686.8 / 737.0 ms，整段为 1,396.7 / 1,494.5 ms，估算断流 P95 为 0.0 ms。中文和英文长句单次估算断流为 17.5 和 62.6 ms。

预取通过长句首包后取消以及 40 ms 定时的首包前取消，两个场景都可在同一会话继续合成。Cargo 的原生 CUDA 与 TensorRT 功能构建通过 26 项单元测试。

### ORT Dev 尾延迟复核

30 次主测试里，Dev 优化首窗的 P50 和断流 P95 下降，首包和整段 P95 上升。期间整卡采样显存峰值由原组的 3,596 MiB 变为优化组的 9,594 MiB。另用两个常驻 worker 交替执行同一短句，顺序在每对之间反转。每版 12 次，每次仅运行一个请求。显存采样范围为 5,093–5,159 MiB。

| ORT Dev 首窗 | 首包 P50 / P95 ms | 整段 P50 / P95 ms | 断流 P95 ms |
| --- | ---: | ---: | ---: |
| 优化前 | 1,950.0 / 2,006.9 | 5,585.1 / 5,667.6 | 2,253.9 |
| 优化后 | 1,774.1 / 1,793.6 | 4,657.5 / 4,757.4 | 1,515.3 |

## 复现

从参考版本与实验分支分别构建 CLI，ORT 用 `r1-cuda-ep`，TensorRT 用 `r2-trt-native-cuda-vits`。TensorRT 的 SDK 和计划准备见[原生扩散复现](performance-native-diffusion-tensorrt.md#复现原生-tensorrt)。原始 ABI-2 的 `pack.json` 记录权重、参考 WAV 和导出验证。本地用例还记录可执行文件和各图、引擎的 SHA-256。

去掩码图按参考分支的 `tools/export-native-diffusion-step-variant.py --variant unmasked` 导出，复用对应家族的原 checkpoint 和运行时。ORT 使用只替换 `dit_step.onnx` 的本地包副本。TensorRT 使用 `prepare-native-diffusion-tensorrt.py --step-root`，其余引擎从同一基准复制。首窗用例的 `ALICE_NATIVE_TTS_V5_FIRST_PCM_TOKENS` 设为 Turbo `16` 或 Dev `28`，整段用例省略该变量。使用 `ALICE_NATIVE_TTS_DIFFUSION_PROFILE=1` 记录阶段耗时。

本次用例文件和原始数据位于主仓库的 `target/v5-prefix-continuity/`。从主仓库运行上一轮的质量基准脚本并为每次实验选择新的输出目录。

```powershell
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/v5-prefix-continuity/ort-baseline.json --output ./target/v5-prefix-continuity/ort-rerun
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/v5-prefix-continuity/trt-baseline.json --output ./target/v5-prefix-continuity/trt-rerun
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/v5-prefix-continuity/prefetch-only.json --output ./target/v5-prefix-continuity/prefetch-rerun
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/v5-prefix-continuity/optimized-matrix.json --output ./target/v5-prefix-continuity/optimized-rerun
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/v5-prefix-continuity/trt-dev-repaired-baseline.json --output ./target/v5-prefix-continuity/dev-trt-rerun
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/v5-prefix-continuity/trt-dev-repaired-optimized.json --output ./target/v5-prefix-continuity/dev-trt-optimized-rerun
python -X utf8 tools/benchmark-speech-quality.py run --config ./target/v5-prefix-continuity/turbo-tuned.json --output ./target/v5-prefix-continuity/turbo-tuned-rerun
```

Dev 的 TensorRT 表格来自两份 repaired 配置。ORT Dev 的交替复核数据在 paired-ort-dev 目录。

各用例的 `worker.log` 和 `report.json` 保存分阶段记录、逐包时序、播放估算、取消恢复和生成文件摘要。参考录音与权重存放在本机。
