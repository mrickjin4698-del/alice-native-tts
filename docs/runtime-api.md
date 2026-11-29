# Alice TTS runtime API

Build the CLI with `--features raw-checkpoint,server` or add `r1-cuda-ep` for ONNX Runtime CUDA.

```powershell
alice-tts serve ./voice.json --device cuda --warmup-text "你好。"
```

Open http://127.0.0.1:8090/ to select a model and voice, listen to generated speech and download WAV. The same process serves the HTTP and WebSocket API.

## Model and voice catalog

For runtime switching, use `alice-tts serve --catalog ./catalog.json`.

```json
{
  "default_model": "gsv-v2proplus",
  "models": {
    "gsv-v2proplus": {
      "device": "cuda",
      "default_voice": "default",
      "voices": {
        "default": "voices/v2proplus.json",
        "narrator": "voices/narrator.json"
      }
    },
    "gsv-v5turbo": {
      "device": "tensor_rt_native",
      "voices": {"default": "packs/v5turbo"}
    }
  }
}
```

Each voice points to a local pack or checkpoint manifest. Relative paths are resolved from the catalog. Device defaults to the CLI option. A single-model server exposes the IDs `alice-tts` and `default`.

| Method and route | Result |
| --- | --- |
| `GET /health` | Readiness, active model and voice, sample rate and languages |
| `GET /v1/capabilities` | Protocol, stream operations, limits and active model |
| `GET /v1/models` | Catalog model IDs |
| `GET /v1/voices` | Voice IDs and their models |
| `GET /v1/expressions` | Active model's extra reference profiles |
| `POST /v1/models/activate` | Activate the requested model and optional voice |
| `POST /v1/audio/speech` | Generate complete WAV or stream PCM |
| `POST /v1/audio/cancel` | Cancel the synthesis for a request ID |
| `GET /v1/audio/sessions/ws` | Append text and receive PCM over WebSocket |

Activation accepts `{"model":"gsv-v2proplus","voice":"narrator"}`. The worker loads one voice at a time and attempts to restore the previous voice if loading fails. Active speech holds the worker until completion or cancellation. Another request or activation receives HTTP 503 while the worker is busy.

## HTTP speech

```powershell
curl.exe -sS -X POST http://127.0.0.1:8090/v1/audio/speech -H "Content-Type: application/json" --data-raw '{"model":"gsv-v2proplus","voice":"default","input":"我知道了，接下来交给我。","response_format":"wav"}' --output speech.wav
```

`model` and `voice` default to the active pair. `tts-1` and `tts-1-hd` select the active model. `text` and `voice_profile` are aliases for `input` and `voice`. `language` accepts the values returned by `/health`. Supported `speed` is 1.0.

Use `"stream":true` or `"response_format":"pcm"` for mono signed 16-bit little-endian PCM. The output uses the model's native sample rate, including 32 kHz for v2ProPlus and 48 kHz for V5. Read `X-Sample-Rate` for playback. HTTP reads can split a PCM sample or combine several model chunks. Streaming failures after HTTP headers have been sent end the response with an incomplete body.

Pass a unique `request_id` if you need to cancel before a response arrives. The response returns the ID in `X-Request-Id`. Post that ID as `{"request_id":"utterance-1"}` to the cancel route. Closing the PCM stream also cancels its work. The original `/healthz`, `/v1/tts` and `/v1/tts/ws` endpoints are available.

## Incremental text over WebSocket

Connect to `ws://127.0.0.1:8090/v1/audio/sessions/ws`. Send JSON text messages in this order.

```jsonl
{"op":"start","request_id":"conversation-1"}
{"op":"append","text":"第一句。"}
{"op":"append","text":"这部分稍后输出"}
{"op":"flush"}
{"op":"append","text":"最后一句。"}
{"op":"finish"}
```

The server's `start` event includes sample rate, channels, format and the request ID. Complete sentences begin synthesis as soon as they arrive. `flush` submits any remaining text and emits `flushed` after the corresponding PCM. `finish` ends input, drains all submitted text and emits `done`. Binary messages carry PCM16. The `samples` counts in `flushed` and `done` are cumulative mono sample counts.

`cancel` stops the session and emits `cancelled`. Dropping the socket also releases it. A session expires after 60 seconds without text operations or audio. Keep reading responses while supplying input. The worker buffers up to 16 queued fragments and reports `session_queue_full` if the sender outruns it.

## Original checkpoints and reference profiles

A direct v2ProPlus manifest uses `"family":"v2ProPlus"`, `gpt`, `sovits` and `native_assets`. The runtime binds the original checkpoint weights to built-in graph templates. FP32 is the default. Set `"native_precision":"fp16"` with CUDA if you want FP16.

An optional `reference_profiles` entry in a native v2Pro or v2ProPlus checkpoint manifest defines up to eight named reference recordings. Include the exact transcript for each reference. Alice prepares the reference data when the voice is loaded.

```json
{
  "reference_profiles": {
    "gentle": {"audio": "references/gentle.wav", "text": "Exact spoken words."},
    "bright": {"audio": "references/bright.wav", "text": "Exact spoken words."}
  }
}
```

Pass `"expression":{"profile":"gentle"}` with text or a WebSocket start message. For HTTP speech you can submit `segments` instead of `input`. Each part can choose its reference profile. End each part before another with punctuation.

```json
{
  "stream": true,
  "segments": [
    {"text": "慢慢来。", "expression": {"profile": "gentle"}},
    {"text": "准备好了！", "expression": {"profile": "bright"}}
  ]
}
```

The recorded reference determines the style. The symbolic profile has no numeric intensity setting.

## Cantonese, Japanese and Korean

The native Mandarin and English frontend works with the standalone binary. To add Cantonese, Japanese and Korean phonemization, opt in to a local GPT-SoVITS installation with these text dependencies.

```powershell
$env:ALICE_NATIVE_TTS_MULTILINGUAL_FRONTEND = "1"
alice-tts serve ./voice.json --device cuda --gpt-sovits-root D:/GPT-SoVITS
```

Select `yue`, `ja` or `ko` in the request. The helper only provides phonemes. The native runtime performs the model inference. Direct-checkpoint reference transcripts still use the native Mandarin and English frontend.

## Python client

```bash
python -m pip install ./clients/python
```

```python
from pathlib import Path
from alice_tts import Client

with Client() as client:
    Path("speech.wav").write_bytes(client.synthesize("你好。"))
    with client.speech_session() as session:
        session.append("收到。")
        session.finish()
        with Path("speech.pcm").open("wb") as output:
            while True:
                event = session.receive()
                if isinstance(event, bytes):
                    output.write(event)
                elif event["type"] == "done":
                    break
        print(session.metadata["sample_rate"])
```

Use `Client.stream_pcm(...)` to iterate HTTP audio as it arrives. `AsyncClient` provides the same operations with `async with`, `await` and `async for`. Discovery and activation are available on both clients.
