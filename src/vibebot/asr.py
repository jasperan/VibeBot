"""Speech recognition backends: 16 kHz mono PCM in, text out ("" when nobody said anything)."""

import asyncio
import base64
import ctypes
import importlib.util
import io
import json
import os
import re
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from vibebot.config import VoiceSettings
from vibebot.errors import BackendError, responds
from vibebot.turns import RATE

TIMEOUT = httpx.Timeout(60, connect=5)


class Recogniser(Protocol):
    name: str

    async def warm_up(self) -> None: ...
    async def is_up(self) -> bool: ...
    async def transcribe(self, pcm: bytes) -> str: ...
    async def close(self) -> None: ...


def create(settings: VoiceSettings) -> Recogniser:
    return {"local": LocalWhisper, "openai": OpenAITranscriptions, "vibevoice": VibeVoiceASR}[
        settings.asr_backend
    ](settings)


def to_wav(pcm: bytes, rate: int = RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return out.getvalue()


def _load_cuda_libraries() -> None:
    """CTranslate2 looks for these on the system only; the `cuda` extra installs them in the venv."""
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(package) if importlib.util.find_spec("nvidia") else None
        for folder in spec.submodule_search_locations if spec else ():
            for library in sorted(Path(folder, "lib").glob("*.so.*")):
                ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)


class LocalWhisper:
    """faster-whisper inside this process, on one worker thread."""

    def __init__(self, settings: VoiceSettings):
        self._device = settings.asr_device
        self._model_name = settings.asr_model or ("base" if self._device == "cpu" else "small")
        self._language = None if settings.language == "auto" else settings.language
        # Whisper has never read "VibeBot". Shown it in use, it got the name right in 36 of 36 synthetic test
        # sentences instead of 23; passing it as a hotword made it drop the name altogether at times.
        # Only the names: with an English sentence in it, the small models translate other languages.
        self._prompt = " ".join(f"{n}, {n}!" for n in settings.wake_words) or None
        self._model = None
        try:
            import faster_whisper  # noqa: F401  see Engines
        except ImportError:
            raise BackendError(
                "local speech recognition is not installed; run: uv sync --extra local"
            ) from None
        self._thread = ThreadPoolExecutor(1, "asr")
        self.name = f"whisper {self._model_name} ({self._device})"

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            options = {"compute_type": "int8", "cpu_threads": min(8, os.cpu_count() or 4)}
            if self._device == "cuda":
                _load_cuda_libraries()
                options = {"compute_type": "float16"}
            self._model = WhisperModel(self._model_name, device=self._device, **options)
        return self._model

    def _transcribe(self, pcm: bytes) -> str:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        segments, _ = self._load().transcribe(
            audio,
            language=self._language,
            beam_size=1,
            condition_on_previous_text=False,
            without_timestamps=True,
            initial_prompt=self._prompt,
        )
        # Given keyboard noise Whisper invents text, wake word included, but rates it over 0.5 here;
        # quiet and clipped real speech stays under 0.3.
        kept = [s.text for s in segments if s.no_speech_prob < 0.5]
        return " ".join("".join(kept).split())

    async def _run(self, function, *args):
        try:
            return await asyncio.get_running_loop().run_in_executor(self._thread, function, *args)
        except BackendError:
            raise
        except Exception as e:
            raise BackendError(f"speech recognition failed ({self.name}): {e}") from e

    async def warm_up(self) -> None:
        await self._run(self._transcribe, bytes(RATE))

    async def is_up(self) -> bool:
        return True

    async def transcribe(self, pcm: bytes) -> str:
        return await self._run(self._transcribe, pcm)

    async def close(self) -> None:
        self._thread.shutdown(wait=False, cancel_futures=True)


class _HTTPRecogniser:
    def __init__(self, settings: VoiceSettings):
        self._url = settings.asr_url.rstrip("/")
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        self._http = httpx.AsyncClient(timeout=TIMEOUT, headers=headers)

    async def _post(self, path: str, **request) -> dict:
        try:
            response = await self._http.post(self._url + path, **request)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            detail = f"HTTP {e.response.status_code} {e.response.text[:200]}"
            raise BackendError(f"speech recognition failed at {self._url}: {detail}") from e
        except (httpx.HTTPError, ValueError) as e:
            raise BackendError(
                f"speech recognition is not answering at {self._url} ({type(e).__name__})"
            ) from e

    async def warm_up(self) -> None:
        await self.transcribe(bytes(RATE))

    async def is_up(self) -> bool:
        return await responds(self._http, self._url + "/models")

    async def close(self) -> None:
        await self._http.aclose()


class OpenAITranscriptions(_HTTPRecogniser):
    """Any server with POST /v1/audio/transcriptions: Speaches, vLLM, LocalAI, OpenAI, ..."""

    def __init__(self, settings: VoiceSettings):
        super().__init__(settings)
        self._form = {"model": settings.asr_model or "whisper-1", "response_format": "json"}
        if settings.language != "auto":
            self._form["language"] = settings.language
        self.name = f"{self._form['model']} at {self._url}"

    async def transcribe(self, pcm: bytes) -> str:
        files = {"file": ("speech.wav", to_wav(pcm), "audio/wav")}
        reply = await self._post("/audio/transcriptions", data=self._form, files=files)
        return str(reply.get("text") or "").strip()


class VibeVoiceASR(_HTTPRecogniser):
    """Microsoft VibeVoice-ASR behind its vLLM plugin."""

    def __init__(self, settings: VoiceSettings):
        super().__init__(settings)
        self._model = settings.asr_model or "vibevoice"
        self._hotwords = ", ".join(settings.wake_words)
        self.name = f"VibeVoice ASR at {self._url}"

    async def transcribe(self, pcm: bytes) -> str:
        seconds = len(pcm) / 2 / RATE
        hint = f", with extra info: {self._hotwords}\n\nPlease" if self._hotwords else ", please"
        prompt = (
            f"This is a {seconds:.2f} seconds audio{hint} transcribe it with these keys: "
            "Start time, End time, Speaker ID, Content"
        )
        audio = "data:audio/wav;base64," + base64.b64encode(to_wav(pcm)).decode()
        reply = await self._post(
            "/chat/completions",
            json={
                "model": self._model,
                "temperature": 0,
                "max_tokens": 1024,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that transcribes audio input into text "
                        "output in JSON format.",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio_url", "audio_url": {"url": audio}},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ],
            },
        )
        try:
            return transcript_text(reply["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"unexpected reply from {self.name}") from e


def transcript_text(content: str) -> str:
    """VibeVoice answers with a JSON list of segments; keep the words, drop tags such as [Silence]."""
    content = re.sub(r"^```(?:json)?|```$", "", content.strip()).strip()
    try:
        segments = json.loads(content)
    except json.JSONDecodeError:
        segments = [{"Content": content}]
    if isinstance(segments, dict):
        segments = [segments]
    words = " ".join(str(s.get("Content") or s.get("text") or "") for s in segments if isinstance(s, dict))
    return " ".join(re.sub(r"\[[^\]]*\]", " ", words).split())
