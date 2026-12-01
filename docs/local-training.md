# 本地语音训练

`alice-tts train-ui` 提供 v2Pro 和 v2ProPlus 的数据准备与微调界面。Alice 管理任务、日志和产物。数据提取与优化器使用本机 GPT-SoVITS 的 PyTorch 训练环境。流程沿用 GPT-SoVITS 的切片、标注、特征准备和双阶段微调。 [GPT-SoVITS 用户文档](https://github.com/RVC-Boss/GPT-SoVITS#webui)

## 启动

在 Windows 上准备带 v2Pro 和 v2ProPlus 预训练权重的 GPT-SoVITS 安装、可运行 PyTorch CUDA 的 NVIDIA 显卡，以及 GPT-SoVITS 可调用的 FFmpeg。默认使用 GPT-SoVITS 安装目录的 `runtime/python.exe`。如使用单独安装的训练环境，用 `--python` 提供解释器的完整路径。

```powershell
cargo build --locked --release --bin alice-tts --features server,raw-checkpoint
$Alice = '.\target\release\alice-tts.exe'
& $Alice train-ui `
  --gpt-sovits-root 'D:\GPT-SoVITS' `
  --training-root 'D:\Alice-Training'
```

在浏览器打开 [本机训练页](http://127.0.0.1:8091)。需要改端口时传入 `--bind 127.0.0.1:8092`。训练服务只接受回环地址上的请求。每个训练目录同一时间运行一个任务，浏览器关闭后任务继续运行。

## 准备数据和微调

1. 在「音频切片」填入长录音或目录的绝对路径。任务完成后，在「任务监视器」点「标注切片」，即可试听片段并填写标注。已有 WAV 可点「已有 WAV，直接准备数据」。三个步骤可随时切换，本页中已填写的内容会保留。
2. 导入 GPT-SoVITS 的 UTF-8 `.list`，或填写 `文件名|说话人|语言|转写文本`。每行一个 WAV。点「生成转写」可用本地 faster-whisper 起草标注，随后在页面内校对。转写需要安装目录的 `tools/asr/models/faster-whisper-large-v3-turbo`。模型和片段均在本机处理。
3. 选择家族和 GPU 并准备数据。任务检查标注，并生成音素、BERT、HuBERT、32 kHz 语音、说话人特征和语义 token。
4. 数据准备任务完成后，点「配置模型训练」会自动选中该数据集，也可在「模型训练」手动选择。设置 GPT 和 SoVITS 的轮数、批大小与保存间隔。可以分别训练两个阶段。默认训练使用混合 FP16，页面也提供 FP32。「任务监视器」显示当前阶段、日志及权重文件路径，进行中的任务可以停止。手机上可点页顶「查看任务」跳到监视器。
5. 在任务的 `weights` 目录找到 GPT `.ckpt` 和 SoVITS `.pth`。把它们填入匹配家族的模型清单，并提供训练音色的参考 WAV、转写与共享前端资源，即可用 Rust 直接读入。[原始 checkpoint 清单](standalone.md#v2pro-和-v2proplus-原始权重直读)

训练目录同时包含可供检查的准备数据、日志和 PyTorch 的训练状态。每次重新发起训练会新建任务目录。短数据集只适合验证流程和显存用量，正式音色的效果取决于录音和标注质量。
