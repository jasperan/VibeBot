"""Speech synthesis backends: one sentence in, mono int16 PCM at `rate` out, in chunks."""

import asyncio
import hashlib
import json
import logging
import os
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol
from urllib.parse import urlencode

import httpx
import numpy as np
import websockets

from vibebot.config import VoiceSettings
from vibebot.errors import BackendError, responds

log = logging.getLogger(__name__)

KOKORO_RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"
KOKORO_FILES = {
    "kokoro-v1.0.onnx": "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
    "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}
# The first letter of a Kokoro voice name is its language.
KOKORO_LANGUAGES = {
    "a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it", "j": "ja", "p": "pt-br", "z": "cmn",
}  # fmt: skip


class Synthesiser(Protocol):
    name: str
    rate: int

    async def warm_up(self) -> None: ...
    async def is_up(self) -> bool: ...
    def synthesise(self, text: str) -> AsyncIterator[bytes]: ...
    async def close(self) -> None: ...


def create(settings: VoiceSettings) -> Synthesiser:
    return {"local": LocalKokoro, "openai": OpenAISpeech, "vibevoice": VibeVoiceTTS}[settings.tts_backend](
        settings
    )


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "vibebot"


def _download(name: str, sha256: str) -> Path:
    path = cache_dir() / f"{sha256[:8]}-{name}"  # so a new release is not mistaken for the old one
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    digest = hashlib.sha256()
    log.info("Downloading %s to %s", name, path.parent)
    with (
        httpx.stream("GET", KOKORO_RELEASE + name, follow_redirects=True, timeout=60) as response,
        partial.open("wb") as out,
    ):
        response.raise_for_status()
        for chunk in response.iter_bytes(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        partial.unlink()
        raise BackendError(f"the download of {name} is corrupt; try again")
    partial.rename(path)
    return path


class _StoppableSession:
    """An ONNX session whose current run another thread can end. Kokoro takes seconds for a long sentence,
    and after an interruption nobody wants the rest of it."""

    def __init__(self, session):
        self._session = session
        self.run_options = None

    def run(self, outputs, inputs):
        return self._session.run(outputs, inputs, self.run_options)

    def __getattr__(self, name):
        return getattr(self._session, name)


class LocalKokoro:
    """Kokoro 82M through ONNX Runtime inside this process, on one worker thread."""

    rate = 24000

    def __init__(self, settings: VoiceSettings):
        self._voice = settings.tts_voice or "af_heart"
        self._kokoro = None
        try:
            import kokoro_onnx  # noqa: F401  see Engines
        except ImportError:
            raise BackendError(
                "local speech synthesis is not installed; run: uv sync --extra local"
            ) from None
        self._thread = ThreadPoolExecutor(1, "tts")
        self.name = f"Kokoro ({self._voice})"

    def _load(self):
        if self._kokoro is None:
            import onnxruntime
            from kokoro_onnx import Kokoro

            model, voices = (str(_download(name, sha)) for name, sha in KOKORO_FILES.items())
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = min(8, os.cpu_count() or 4)  # more only get in each other's way
            session = _StoppableSession(
                onnxruntime.InferenceSession(model, options, providers=["CPUExecutionProvider"])
            )
            kokoro = Kokoro.from_session(session, voices)
            if self._voice not in kokoro.get_voices():
                raise BackendError(
                    f"voice.tts_voice {self._voice!r} is unknown; use one of: {', '.join(kokoro.get_voices())}"
                )
            self._kokoro = kokoro
        return self._kokoro

    def _create(self, text: str, run_options) -> bytes:
        language = KOKORO_LANGUAGES.get(self._voice[0], "en-us")
        kokoro = self._load()
        kokoro.sess.run_options = run_options
        samples, _ = kokoro.create(text, voice=self._voice, lang=language)
        return (np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes()

    async def synthesise(self, text: str) -> AsyncIterator[bytes]:
        from onnxruntime import RunOptions

        run_options = RunOptions()
        try:
            yield await asyncio.get_running_loop().run_in_executor(
                self._thread, self._create, text, run_options
            )
        except asyncio.CancelledError:
            run_options.terminate = True
            raise
        except BackendError:
            raise
        except Exception as e:
            raise BackendError(f"speech synthesis failed ({self.name}): {e}") from e

    async def warm_up(self) -> None:
        async for _ in self.synthesise("Ready."):
            pass

    async def is_up(self) -> bool:
        return True

    async def close(self) -> None:
        self._thread.shutdown(wait=False, cancel_futures=True)


class OpenAISpeech:
    """Any server with POST /v1/audio/speech and pcm output: Kokoro-FastAPI, Speaches, OpenAI, ..."""

    rate = 24000

    def __init__(self, settings: VoiceSettings):
        self._url = settings.tts_url.rstrip("/")
        self._request = {
            "model": settings.tts_model or "kokoro",
            "voice": settings.tts_voice or "af_heart",
            "response_format": "pcm",
        }
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5), headers=headers)
        self.name = f"{self._request['model']} at {self._url}"

    async def synthesise(self, text: str) -> AsyncIterator[bytes]:
        request = {**self._request, "input": text}
        try:
            async with self._http.stream("POST", self._url + "/audio/speech", json=request) as response:
                if response.is_error:
                    detail = (await response.aread()).decode(errors="replace")[:200]
                    raise BackendError(
                        f"speech synthesis failed at {self._url}: HTTP {response.status_code} {detail}"
                    )
                async for chunk in response.aiter_bytes():
                    yield chunk
        except httpx.HTTPError as e:
            raise BackendError(
                f"speech synthesis is not answering at {self._url} ({type(e).__name__})"
            ) from e

    async def warm_up(self) -> None:
        async for _ in self.synthesise("Ready."):
            pass

    async def is_up(self) -> bool:
        return await responds(self._http, self._url + "/models")

    async def close(self) -> None:
        await self._http.aclose()


class VibeVoiceTTS:
    """The websocket server from VibeVoice's demo/vibevoice_realtime_demo.py."""

    rate = 24000

    def __init__(self, settings: VoiceSettings):
        self._host = f"{settings.tts_host}:{settings.tts_port}"
        self._wanted_voice = settings.tts_voice or "Carter"
        self._voice: str | None = None
        self._options = {"cfg": settings.tts_cfg, "steps": settings.tts_steps}
        self.name = f"VibeVoice Realtime at {self._host}"

    async def _find_voice(self) -> str:
        """Voices are called en-Carter_man; accept "Carter" too. The server would silently use its default."""
        async with httpx.AsyncClient(timeout=5) as http:
            response = await http.get(f"http://{self._host}/config")
            response.raise_for_status()
            voices = response.json()["voices"]
        for voice in voices:
            if self._wanted_voice.lower() in (voice.lower(), voice.split("-")[-1].split("_")[0].lower()):
                return voice
        raise BackendError(f"{self.name} has no voice {self._wanted_voice!r}; it has: {', '.join(voices)}")

    async def synthesise(self, text: str) -> AsyncIterator[bytes]:
        try:
            if self._voice is None:
                self._voice = await self._find_voice()
            query = urlencode({"text": text, "voice": self._voice, **self._options})
            # The server does one request at a time and needs a moment to notice that we hung up on the last.
            for _ in range(20):
                busy = False
                try:
                    async with websockets.connect(f"ws://{self._host}/stream?{query}") as ws:
                        async for message in ws:
                            if isinstance(message, bytes):
                                yield message
                                continue
                            event = json.loads(message)
                            busy = busy or event.get("event") == "backend_busy"
                            if event.get("event") in ("generation_error", "backend_error"):
                                raise BackendError(f"{self.name}: {event['data'].get('message')}")
                except websockets.ConnectionClosedError:
                    if not busy:  # it says "busy" and then closes with an error code
                        raise
                if not busy:
                    return
                await asyncio.sleep(0.25)
            raise BackendError(f"{self.name} is busy with other requests")
        except (OSError, httpx.HTTPError, websockets.WebSocketException) as e:
            raise BackendError(f"{self.name} is not answering ({type(e).__name__})") from e

    async def warm_up(self) -> None:
        async for _ in self.synthesise("Ready."):
            pass

    async def is_up(self) -> bool:
        async with httpx.AsyncClient() as http:
            return await responds(http, f"http://{self._host}/config")

    async def close(self) -> None:
        pass
