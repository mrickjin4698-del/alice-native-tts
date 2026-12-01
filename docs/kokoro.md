# Kokoro 本地中英双语

Alice 的可选 `kokoro` 功能用 sherpa-onnx 在 CPU 上运行 Kokoro v1.1。它提供 24 kHz 单声道 PCM，支持普通话、英语和中英混读。按句组交付 PCM，和其它家族使用相同的 WAV、JSONL、HTTP 和 WebSocket 接口。 [sherpa-onnx 模型说明](https://k2-fsa.github.io/sherpa/onnx/tts/all/Chinese-English/kokoro-multi-lang-v1_1.html)

## Windows 构建

解压 sherpa-onnx v2.0.3 的 `win-x64-static-MD-Release-lib` 归档，将 `SHERPA_ONNX_LIB_DIR` 指向其中的 `lib` 目录。此归档使用与标准 Rust MSVC 构建一致的运行库。模型是单独下载的运行数据，使用 sherpa-onnx 的中英双语 v1.1 完整包或 INT8 包。 [Windows 库下载](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v2.0.3) · [模型下载](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models)

```powershell
$env:SHERPA_ONNX_LIB_DIR = 'D:\SDK\sherpa-onnx-v2.0.3-win-x64-static-MD-Release-lib\lib'
cargo build --locked --release --bin alice-tts --features server,kokoro
```

## 运行

将以下清单保存为 `kokoro.json`。`model_dir` 相对于清单。使用 INT8 包时将 `model_file` 改为 `model.int8.onnx`，并填写该包的目录。`speaker` 根据模型包中的声音编号选择。线程数和每包最多包含的句子数分别由 `threads` 和 `sentences_per_chunk` 指定。

```json
{
  "schema_version": 1,
  "family": "kokoro",
  "model_dir": "./kokoro-multi-lang-v1_1",
  "model_file": "model.onnx",
  "speaker": 0,
  "sentences_per_chunk": 1
}
```

```powershell
$Alice = '.\target\release\alice-tts.exe'
& $Alice inspect ./kokoro.json
& $Alice synthesize ./kokoro.json --text '你好，this is Alice.' --output ./kokoro.wav
& $Alice serve ./kokoro.json --bind 127.0.0.1:8090
```

发送结束标点可让流式客户端更早提交句子。取消在当前句组完成后释放推理会话。每个模型清单配置一个预置音色。 [运行时 API](runtime-api.md)

## 性能实测

Windows 11、Core Ultra 9 285K。使用 sherpa-onnx 2.0.3 的 CPU 后端，预置音色 0、语速 1.0、每包 1 句。常驻 worker 预热 3 次，固定短句「我知道了，接下来交给我。」每组计时 30 次。计时单位为 ms。

| 配置 | 首包 P50 / P95 | 可听 P50 / P95 | 整段 P50 / P95 | 断流 P95 | 进程内存峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32，2 线程 | 762.5 / 777.0 | 832.5 / 847.0 | 762.6 / 777.1 | 0.0 | 683 |
| FP32，8 线程 | 329.7 / 364.0 | 399.7 / 434.0 | 329.9 / 364.2 | 0.0 | 684 |
| INT8，8 线程 | 1,239.5 / 1,397.1 | 1,309.5 / 1,467.1 | 1,239.6 / 1,397.2 | 0.0 | 499 |

FP32 同权重调整线程后，整段 P50 下降 56.7%，RTF 中位数从 0.365 降至 0.158。默认线程数为可用逻辑处理器数，最多 8，清单可设置 `threads` 覆盖。INT8 降低了模型占用和进程内存，本机合成时间较长。长句上每包 1 句与 4 句的对照耗时接近，本次保留每包 1 句。

两组 FP32 的短句各生成 30 个不同的 PCM 哈希，时长范围均为 2.077–2.099 秒。三条语料均无削波，其中英文长句的两份 WAV 长度相同，波形相对 L2 为 14.24%。同一设置的重复请求也有波形变化。HTTP 返回 24 kHz WAV，WebSocket 交付 2 块 PCM 并返回一致的样本数。

本机 Whisper small 复核时，两组 FP32 的普通话短句与英语长句无转写差错。普通话长句两组均为 14 / 41 个字符编辑，INT8 组为 6 / 41。该统计未统一简繁体，数字包含字形差异。
