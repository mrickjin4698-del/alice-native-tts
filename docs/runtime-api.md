# Alice TTS runtime API

Build the CLI with `--features raw-checkpoint,server`. Add `r1-cuda-ep` for ONNX Runtime CUDA or `r2-trt-native-cuda-vits` for native TensorRT.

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
| `GET /v1/references` | List uploaded references and check WAV upload support |
| `POST /v1/references` | Prepare and save a reference WAV and transcript |
| `DELETE /v1/references/{id}` | Remove an uploaded reference |
| `GET` or `POST /tts` | GPT-SoVITS-style WAV or raw PCM request |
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

Use `"stream":true` or `"response_format":"pcm"` for mono signed 16-bit little-endian PCM. The output uses the model's native sample rate, including 32 kHz for v2ProPlus and 48 kHz for V5. Read `X-Sample-Rate` for playback. On V5 with ORT CUDA, set `ALICE_NATIVE_TTS_V5_GPT_PREFETCH=1` to overlap text/GPT work with the current PCM fragment even when no early window is configured. HTTP reads can split a PCM sample or combine several model chunks. Streaming failures after HTTP headers have been sent end the response with an incomplete body.

Pass a unique `request_id` if you need to cancel before a response arrives. The response returns the ID in `X-Request-Id`. Post that ID as `{"request_id":"utterance-1"}` to the cancel route. Closing the PCM stream also cancels its work. The original `/healthz`, `/v1/tts` and `/v1/tts/ws` endpoints are available.

## GPT-SoVITS-style requests

```json
{"text":"我知道了，接下来交给我。","text_lang":"zh","streaming_mode":true,"media_type":"raw","reference_id":"gentle"}
```

Send the fields as a JSON body with `POST /tts` or as URL query parameters with `GET /tts`. `text_lang` defaults to the active voice's language. `media_type` is `wav` by default and also accepts `raw` for PCM16. Set `streaming_mode` to `true` or `1` to stream as audio arrives. Streaming WAV uses a RIFF header with an unknown sample count. Request a complete WAV for readers that require an exact length in the header.

`reference_id` selects an existing profile. `ref_audio_path` is an alias that takes the same profile ID. Use this route with the active model, its built-in sampler and speed 1.0. [GPT-SoVITS API](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py)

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

The server's `start` event includes sample rate, channels, format, the request ID and the boundary policy. The default `"boundary":"clause"` starts synthesis at sentence punctuation or the per-model length limit. Set `"boundary":"manual"` in `start` to buffer all appended text until `flush` or `finish`. The `start` event reports the manual buffer's `max_pending_chars`. `flush` submits any remaining text and emits `flushed` after the corresponding PCM. `finish` ends input, drains all submitted text and emits `done`. Binary messages carry PCM16. The `samples` counts in `flushed` and `done` are cumulative mono sample counts.

`cancel` stops the session and emits `cancelled`. Dropping the socket also releases it. A session expires after 60 seconds without text operations or audio. Keep reading responses while supplying input. The worker buffers up to 16 queued fragments and reports `session_queue_full` if the sender outruns it.

## Original checkpoints and reference profiles

A direct v2ProPlus manifest uses `"family":"v2ProPlus"`, `gpt`, `sovits` and `native_assets`. The runtime binds the original checkpoint weights to built-in graph templates. FP32 is the default. Set `"native_precision":"fp16"` to use FP16 with CUDA or native TensorRT.

An optional `reference_profiles` entry in a native v2Pro or v2ProPlus checkpoint manifest defines up to eight named reference recordings. Include the exact transcript for each reference. Alice prepares the reference data when the voice is loaded.

```json
{
  "reference_profiles": {
    "gentle": {"audio": "references/gentle.wav", "text": "Exact spoken words.", "language": "en"},
    "bright": {"audio": "references/bright.wav", "text": "你好，多谢你。", "language": "yue"}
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

Set `"intensity":0.35` inside an expression on a request, segment or WebSocket start. The default `1` uses the chosen reference and `0` uses the default reference. Intermediate values keep the chosen reference's discrete semantic prompt and mix its acoustic conditioning with the default reference. Synthesis may change timing and timbre as well as style.

### Upload references while the server runs

```powershell
alice-tts serve ./voice.json --device cuda --reference-store ./references
```

Use `POST /v1/references` with `id`, `text`, `language`, `wav_base64` and optional `tags`. The WAV must be 3–10 seconds, at most 8 MiB, mono or stereo, and sampled at 8–96 kHz. The ID is case sensitive and can contain letters, digits, hyphens and underscores. Use the same language codes as for synthesis, with `auto` as the upload default.

The server prepares the WAV with the active original checkpoint model. It stores the upload by catalog model, voice and manifest path and restores it at startup or model activation. The quota of eight additional references includes both configured and uploaded profiles. Only uploads appear in `GET /v1/references` and can be deleted from that route. `GET /v1/expressions` lists both kinds for synthesis. Reference changes share the synthesis worker and return HTTP 503 while it is busy.

`--reference-store` enables uploads for direct v2Pro and v2ProPlus checkpoint sessions. The server defaults to loopback and has no built-in authentication.

### V5 Turbo and Dev expressions

For an ABI-2 V5 pack, prepare an additional reference with the same GPT and SoVITS checkpoint, backend precision and a manifest that specifies the new WAV and transcript.

```powershell
python tools/export-native-diffusion.py --reference-only --checkpoint ./v5-reference.json --runtime D:/GPT-SoVITS --precision fp16 --output ./references/gentle
```

Add `"reference_profiles":{"gentle":"../references/gentle"}` to the base pack's `pack.json`. Paths are relative to the base pack directory. The overlay contains only the prepared reference, which includes semantic tokens, BERT features, acoustic features, mel frames and speaker conditioning. The runtime checks both checkpoint digests, the family, precision and channel dimensions before loading it. Use the same HTTP and WebSocket expression fields with ORT CUDA or native TensorRT.

### Automatic reference selection

In a direct checkpoint manifest, add `"tags":{"emotion":"calm","pace":"slow","quality":0.9}` to a reference profile. WAV uploads accept the same `tags` object. For an ABI-2 V5 pack, add `"reference_tags":{"gentle":{"language":"zh","tags":{"emotion":"calm","pace":"slow","quality":0.9}}}` to the base `pack.json` alongside `reference_profiles`. Each ID must already have a prepared overlay. Use recordings of the same speaker within each voice.

`GET /v1/expressions` returns each tagged profile's language and tags. Pass an expression to request automatic selection.

```json
{
  "input": "慢慢来，我会等你。",
  "language": "zh",
  "stream": true,
  "expression": {"auto": true, "emotion": "calm", "pace": "slow"}
}
```

- All supplied `emotion`, `pace` and `style` labels must match. Use lowercase ASCII letters, digits, hyphens or underscores. Tags are optional and untagged profiles remain selectable by ID.
- The resolver prefers the synthesis language, then references labeled `auto`. It uses the request language or the manifest's configured language and can infer a language from an unambiguous script when the effective language is `auto`. Supply `yue` explicitly for Cantonese. With `allow_cross_language` and at least one style label, the resolver also considers other languages.
- A quality score from 0 to 1 can rank matching recordings. Samples scored below 0.6 are skipped by automatic selection. Ties use the profile ID. A language-only query looks for a matching neutral profile. Requests without an eligible match use the default reference.
- `profile` takes precedence over automatic selection, including for a registered WAV. `enabled:false` or `intensity:0` uses the default reference. Omit the expression to use the default reference.
- HTTP responses include `X-Reference-Profiles` in segment order. In an incremental WebSocket session, a new `append.expression` can override the start expression at a clause boundary. End the pending clause or flush it before changing the expression. The override follows the pending clause across subsequent appends.

```json
{"op":"append","text":"慢慢来。","expression":{"auto":true,"emotion":"calm"}}
```

For an isolated conditioning comparison, set `acoustic_profile` to a profile ID including `default`. The selected `profile` supplies the discrete semantic prompt and `acoustic_profile` supplies the spectrum and speaker vector on v2Pro/v2ProPlus, or the acoustic features, mel and speaker vector on V5. Intensity between 0 and 1 explicitly interpolates those acoustic features with the default profile. Validate each voice before using automatic selection or mixing in production. [R3 experiment and reproduction](reference-intelligence.md)

JSONL workers also accept a strict `delivery` request and advertise the loaded voice's controls in `ready.delivery`. HTTP and WebSocket clients use the `expression` fields above. [Speech direction in JSONL](standalone.md#按句指定说法)

### Reference feature cache

On direct checkpoint sessions, set `ALICE_NATIVE_TTS_REFERENCE_CACHE_DIR` to keep reusable v2Pro/v2ProPlus features across restarts.

```powershell
$env:ALICE_NATIVE_TTS_REFERENCE_CACHE_DIR = "$PWD/reference-cache"
alice-tts serve ./voice.json --device cuda --reference-store ./references
```

The namespace includes both original checkpoint contents, the execution mode and precision, shared preprocessing assets, and the preprocessing schema. Each entry adds the WAV bytes, exact transcript and language. Native Japanese also fingerprints its dictionary. References phonemized by the external Python helper are prepared in the current process. Cache hits restore the reference tensors and allow the reference-only graphs to stay unloaded until a miss. Corrupt entries are rebuilt. Both original checkpoints are still required for inference.

Point the variable at an application-owned writable directory. Cache files contain reference features and can be cleared between runs. The V5 overlay directory already holds the prepared features and has its own checkpoint and pack compatibility checks.

## Cantonese, Japanese and Korean

The standalone binary provides Mandarin, English and Cantonese. Select `yue` explicitly to use the Cantonese phrase lexicon and the model's Cantonese phonemes.

To run Japanese text and reference transcripts in Rust, add `native-ja` to the Cargo features. Unpack the matching NAIST-JDIC release and set `ALICE_NATIVE_TTS_JA_DICTIONARY` to the directory containing `metadata.json`. [JPreprocess 0.17.0 dictionary](https://github.com/jpreprocess/jpreprocess/releases/tag/v0.17.0)

```powershell
$env:ALICE_NATIVE_TTS_JA_DICTIONARY = "D:/dictionaries/naist-jdic"
alice-tts serve ./voice.json --device cuda
```

Korean and deployments using the existing Japanese phonemizer can enable the text frontend from a local GPT-SoVITS installation.

```powershell
$env:ALICE_NATIVE_TTS_MULTILINGUAL_FRONTEND = "1"
alice-tts serve ./voice.json --device cuda --gpt-sovits-root D:/GPT-SoVITS
```

Select `ja` or `ko` in the request. The helper supplies phonemes and Rust runs inference. An explicitly configured Japanese dictionary takes precedence for `ja`. Enabling the helper preserves its Cantonese behavior for existing deployments. Direct checkpoint manifests use `reference_language` for the default transcript and optionally `language` in each `reference_profiles` entry. The same frontend prepares uploaded transcripts.

## Python client

```bash
python -m pip install ./clients/python
```

```python
from pathlib import Path
from alice_tts import Client

with Client() as client:
    client.add_reference(
        "gentle", Path("reference.wav").read_bytes(), "Nice to meet you.",
        language="en", tags={"emotion": "calm", "quality": 0.9},
    )
    speech = client.synthesize("Take your time.", language="en",
                               expression={"auto": True, "emotion": "calm"})
    Path("speech.wav").write_bytes(speech)
    with client.speech_session(boundary="manual") as session:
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

Use `Client.stream_pcm(...)` to iterate HTTP audio as it arrives and read the selected IDs from `stream.reference_profiles`. The `expression` argument accepts either a profile ID or a selection object. `AsyncClient` provides the same operations with `async with`, `await` and `async for`. Both clients support model discovery, activation and `references()`, `add_reference(...)` and `remove_reference(...)`. The reference example requires `--reference-store`.
