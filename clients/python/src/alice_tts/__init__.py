"""Clients for Alice TTS. Audio and metadata come from the server."""

import json
from asyncio import wait_for
from base64 import b64encode
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from websockets.asyncio.client import connect as async_connect
from websockets.sync.client import connect

__all__ = [
    "AliceError", "AsyncClient", "AsyncPcmStream", "AsyncSpeechSession",
    "Client", "PcmStream", "SpeechSession",
]


class AliceError(RuntimeError):
    def __init__(self, code: str, message: str, status: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status


def _check(response: httpx.Response) -> httpx.Response:
    if response.is_success:
        return response
    try:
        error = response.json()["error"]
        code, message = error["code"], error["message"]
    except (ValueError, KeyError, TypeError):
        code, message = "http_error", response.reason_phrase
    raise AliceError(code, message, response.status_code)


def _socket_url(base_url: str) -> str:
    url = urlsplit(base_url)
    scheme = {"http": "ws", "https": "wss"}[url.scheme]
    return urlunsplit((scheme, url.netloc, url.path.rstrip("/") + "/v1/audio/sessions/ws", "", ""))


def _options(model, voice, language, request_id):
    return {key: value for key, value in {
        "model": model, "voice": voice, "language": language, "request_id": request_id,
    }.items() if value is not None}


def _expression(profile, intensity):
    if profile is None:
        if intensity is not None:
            raise ValueError("expression is required with intensity")
        return {}
    expression = dict(profile) if isinstance(profile, dict) else {"profile": profile}
    if intensity is not None:
        expression["intensity"] = intensity
    return {"expression": expression}


def _reference(id, wav, text, language, tags):
    body = {"id": id, "wav_base64": b64encode(wav).decode("ascii"),
            "text": text, "language": language}
    if tags is not None:
        body["tags"] = tags
    return body


def _input(text, segments):
    if (text is None) == (segments is None):
        raise ValueError("provide text or segments")
    return {"segments": segments} if text is None else {"input": text}


def _decode(message: str | bytes) -> dict | bytes:
    if isinstance(message, bytes):
        return message
    event = json.loads(message)
    if event.get("type") == "error":
        raise AliceError(event["code"], event["message"])
    return event


def _start(message: str | bytes) -> dict:
    event = _decode(message)
    if not isinstance(event, dict) or event.get("type") != "start":
        raise AliceError("invalid_response", "expected session start metadata")
    return event


@dataclass(frozen=True)
class PcmStream:
    sample_rate: int
    request_id: str
    chunks: Iterator[bytes]
    reference_profiles: tuple[str, ...] = ()


@dataclass(frozen=True)
class AsyncPcmStream:
    sample_rate: int
    request_id: str
    chunks: AsyncIterator[bytes]
    reference_profiles: tuple[str, ...] = ()


class SpeechSession:
    def __init__(self, socket, metadata: dict, timeout: float):
        self._socket, self.metadata, self.timeout = socket, metadata, timeout

    def _send(self, op, **fields):
        self._socket.send(json.dumps({"op": op, **fields}))

    def append(self, text: str, *, expression=None):
        self._send("append", text=text, **_expression(expression, None))

    def flush(self):
        self._send("flush")

    def finish(self):
        self._send("finish")

    def cancel(self):
        self._send("cancel")

    def receive(self) -> dict | bytes:
        return _decode(self._socket.recv(timeout=self.timeout))


class AsyncSpeechSession:
    def __init__(self, socket, metadata: dict, timeout: float):
        self._socket, self.metadata, self.timeout = socket, metadata, timeout

    async def _send(self, op, **fields):
        await self._socket.send(json.dumps({"op": op, **fields}))

    async def append(self, text: str, *, expression=None):
        await self._send("append", text=text, **_expression(expression, None))

    async def flush(self):
        await self._send("flush")

    async def finish(self):
        await self._send("finish")

    async def cancel(self):
        await self._send("cancel")

    async def receive(self) -> dict | bytes:
        return _decode(await wait_for(self._socket.recv(), self.timeout))


class Client:
    def __init__(self, base_url: str = "http://127.0.0.1:8090", *, timeout: float = 60, headers=None):
        self._http = httpx.Client(base_url=base_url, timeout=timeout, headers=headers)
        self._ws = _socket_url(base_url)
        self._headers = headers
        self._timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._http.close()

    def health(self) -> dict:
        return _check(self._http.get("/health")).json()

    def capabilities(self) -> dict:
        return _check(self._http.get("/v1/capabilities")).json()

    def models(self) -> list[dict]:
        return _check(self._http.get("/v1/models")).json()["data"]

    def voices(self) -> list[dict]:
        return _check(self._http.get("/v1/voices")).json()["data"]

    def expressions(self) -> list[dict]:
        return _check(self._http.get("/v1/expressions")).json()["data"]

    def references(self) -> dict:
        return _check(self._http.get("/v1/references")).json()

    def add_reference(self, id: str, wav: bytes, text: str, *, language: str = "auto", tags: dict | None = None) -> dict:
        return _check(self._http.post("/v1/references", json=_reference(id, wav, text, language, tags))).json()

    def remove_reference(self, id: str) -> None:
        _check(self._http.delete("/v1/references/" + quote(id, safe="")))

    def activate(self, model: str, voice: str | None = None) -> dict:
        body = _options(model, voice, None, None)
        return _check(self._http.post("/v1/models/activate", json=body)).json()

    def synthesize(self, text: str | None = None, *, segments=None, expression=None, intensity=None, model=None, voice=None, language=None, request_id=None) -> bytes:
        body = {
            **_input(text, segments),
            "response_format": "wav",
            **_expression(expression, intensity),
            **_options(model, voice, language, request_id),
        }
        return _check(self._http.post("/v1/audio/speech", json=body)).content

    @contextmanager
    def stream_pcm(self, text: str | None = None, *, segments=None, expression=None, intensity=None, model=None, voice=None, language=None, request_id=None) -> Iterator[PcmStream]:
        body = {
            **_input(text, segments),
            "stream": True,
            **_expression(expression, intensity),
            **_options(model, voice, language, request_id),
        }
        with self._http.stream("POST", "/v1/audio/speech", json=body) as response:
            if not response.is_success:
                response.read()
                _check(response)
            yield PcmStream(
                int(response.headers["x-sample-rate"]), response.headers["x-request-id"],
                response.iter_bytes(),
                tuple(filter(None, response.headers.get("x-reference-profiles", "").split(","))),
            )

    def cancel(self, request_id: str) -> dict:
        return _check(self._http.post("/v1/audio/cancel", json={"request_id": request_id})).json()

    @contextmanager
    def speech_session(self, *, expression=None, intensity=None, model=None, voice=None, language=None, request_id=None, boundary=None) -> Iterator[SpeechSession]:
        body = {"op": "start", **_expression(expression, intensity), **_options(model, voice, language, request_id)}
        if boundary is not None:
            body["boundary"] = boundary
        with connect(self._ws, open_timeout=self._timeout, additional_headers=self._headers) as socket:
            socket.send(json.dumps(body))
            yield SpeechSession(socket, _start(socket.recv(timeout=self._timeout)), self._timeout)


class AsyncClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8090", *, timeout: float = 60, headers=None):
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, headers=headers)
        self._ws = _socket_url(base_url)
        self._headers = headers
        self._timeout = timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self):
        await self._http.aclose()

    async def health(self) -> dict:
        return _check(await self._http.get("/health")).json()

    async def capabilities(self) -> dict:
        return _check(await self._http.get("/v1/capabilities")).json()

    async def models(self) -> list[dict]:
        return _check(await self._http.get("/v1/models")).json()["data"]

    async def voices(self) -> list[dict]:
        return _check(await self._http.get("/v1/voices")).json()["data"]

    async def expressions(self) -> list[dict]:
        return _check(await self._http.get("/v1/expressions")).json()["data"]

    async def references(self) -> dict:
        return _check(await self._http.get("/v1/references")).json()

    async def add_reference(self, id: str, wav: bytes, text: str, *, language: str = "auto", tags: dict | None = None) -> dict:
        return _check(await self._http.post("/v1/references", json=_reference(id, wav, text, language, tags))).json()

    async def remove_reference(self, id: str) -> None:
        _check(await self._http.delete("/v1/references/" + quote(id, safe="")))

    async def activate(self, model: str, voice: str | None = None) -> dict:
        body = _options(model, voice, None, None)
        return _check(await self._http.post("/v1/models/activate", json=body)).json()

    async def synthesize(self, text: str | None = None, *, segments=None, expression=None, intensity=None, model=None, voice=None, language=None, request_id=None) -> bytes:
        body = {
            **_input(text, segments),
            "response_format": "wav",
            **_expression(expression, intensity),
            **_options(model, voice, language, request_id),
        }
        return _check(await self._http.post("/v1/audio/speech", json=body)).content

    @asynccontextmanager
    async def stream_pcm(self, text: str | None = None, *, segments=None, expression=None, intensity=None, model=None, voice=None, language=None, request_id=None) -> AsyncIterator[AsyncPcmStream]:
        body = {
            **_input(text, segments),
            "stream": True,
            **_expression(expression, intensity),
            **_options(model, voice, language, request_id),
        }
        async with self._http.stream("POST", "/v1/audio/speech", json=body) as response:
            if not response.is_success:
                await response.aread()
                _check(response)
            yield AsyncPcmStream(
                int(response.headers["x-sample-rate"]), response.headers["x-request-id"],
                response.aiter_bytes(),
                tuple(filter(None, response.headers.get("x-reference-profiles", "").split(","))),
            )

    async def cancel(self, request_id: str) -> dict:
        return _check(await self._http.post("/v1/audio/cancel", json={"request_id": request_id})).json()

    @asynccontextmanager
    async def speech_session(self, *, expression=None, intensity=None, model=None, voice=None, language=None, request_id=None, boundary=None) -> AsyncIterator[AsyncSpeechSession]:
        body = {"op": "start", **_expression(expression, intensity), **_options(model, voice, language, request_id)}
        if boundary is not None:
            body["boundary"] = boundary
        async with async_connect(self._ws, open_timeout=self._timeout, additional_headers=self._headers) as socket:
            await socket.send(json.dumps(body))
            event = await wait_for(socket.recv(), self._timeout)
            yield AsyncSpeechSession(socket, _start(event), self._timeout)
