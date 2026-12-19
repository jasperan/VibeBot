"""Failures are reported in-band so the listen loop keeps running: no exceptions out of the clients.

The voice cog only catches TimeoutError from the service manager; everything else (ASR, LLM, TTS,
YouTube search) returns an empty value and logs a warning.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.llm_client import LLMResponse


def _post(response):
    """httpx post double: a canned response, or a refused connection when none is given."""
    return AsyncMock(side_effect=httpx.ConnectError("refused")) if response is None else AsyncMock(return_value=response)


async def _asr(response=None):
    from src.asr_client import ASRClient

    client = ASRClient(base_url="http://localhost:8000/v1")
    with patch.object(client._http, "post", _post(response)):
        return await client.transcribe(bytes(3200))


async def _llm(backend, response=None):
    from src.llm_client import LLMClient

    client = LLMClient("http://localhost:8010/v1", "qwen3.5:9b", 150, "system", backend=backend)
    with patch.object(client._http, "post", _post(response)):
        return await client.generate("hi", [])


async def _tts():
    from src.tts_client import TTSClient

    client = TTSClient("localhost", 3000)
    with patch("websockets.connect", side_effect=OSError("refused")):
        return [chunk async for chunk in client.synthesize("hi")]


async def _search():
    from src.cogs.music import MusicCog

    bot = MagicMock()
    bot.config = {"music": {"max_queue_size": 50, "default_volume": 0.5}}
    with patch("yt_dlp.YoutubeDL", side_effect=RuntimeError("extractor broke")):
        return await MusicCog(bot)._search_youtube("some song")


ERROR_JSON = httpx.Response(200, json={"error": "model not loaded"})

CASES = {
    "asr-unreachable": (lambda: _asr(), None),
    "asr-200-without-choices": (lambda: _asr(ERROR_JSON), None),
    "llm-openai-unreachable": (lambda: _llm("openai"), LLMResponse()),
    "llm-openai-200-without-choices": (lambda: _llm("openai", ERROR_JSON), LLMResponse()),
    "llm-ollama-unreachable": (lambda: _llm("ollama"), LLMResponse()),
    "llm-ollama-500": (lambda: _llm("ollama", httpx.Response(500, text="boom")), LLMResponse()),
    "tts-unreachable": (_tts, []),
    "youtube-extractor-error": (_search, None),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", CASES)
async def test_failure_is_returned_in_band_instead_of_raised(case):
    attempt, in_band_value = CASES[case]
    assert await attempt() == in_band_value


@pytest.mark.asyncio
async def test_unhealthy_service_surfaces_as_timeout_error_which_listen_handles():
    from src.service_manager import ServiceManager

    manager = ServiceManager({"services": {
        "asr": {"command": "true", "health_url": "http://localhost:8000/v1/models", "startup_timeout": 4},
    }})

    with patch("subprocess.Popen", return_value=MagicMock(pid=4242)), \
         patch("src.service_manager.probe_health", new=AsyncMock(return_value=False)), \
         patch("src.service_manager.asyncio.sleep", new=AsyncMock()):
        with pytest.raises(TimeoutError, match="asr"):
            await manager.ensure_running()

    assert manager.is_running is False
