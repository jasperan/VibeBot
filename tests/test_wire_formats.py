"""Formats exchanged with Discord, VibeVoice ASR and the two LLM backends."""
import base64
import io
import json
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
import pytest

LLM_TOOLS = [{"type": "function", "function": {"name": "play_music"}}]


# ── ASR ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_asr_receives_the_utterance_as_16khz_mono_16bit_wav():
    from src.asr_client import ASRClient

    pcm = (np.arange(1600, dtype=np.int16) * 7).tobytes()
    client = ASRClient(base_url="http://localhost:8000/v1")
    reply = httpx.Response(200, json={"choices": [{"message": {"content": '{"text": "hi"}'}}]})
    post = AsyncMock(return_value=reply)

    with patch.object(client._http, "post", post):
        assert await client.transcribe(pcm) == "hi"

    assert post.await_args.args[0] == "http://localhost:8000/v1/chat/completions"
    parts = post.await_args.kwargs["json"]["messages"][0]["content"]
    (audio,) = [p["audio_url"]["url"] for p in parts if p["type"] == "audio_url"]
    prefix, encoded = audio.split(",", 1)
    assert prefix == "data:audio/wav;base64"
    with wave.open(io.BytesIO(base64.b64decode(encoded))) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        assert wav.readframes(wav.getnframes()) == pcm


# ── Discord -> VAD ──────────────────────────────────────────────────────────

def test_thirty_ms_of_discord_audio_is_exactly_one_valid_vad_frame():
    import webrtcvad

    from src.cogs.voice import VAD_FRAME_BYTES, AudioSink

    discord_30ms = np.zeros(1440 * 2, dtype=np.int16).tobytes()  # 48 kHz, stereo, 16-bit
    sink = AudioSink()
    sink.write(None, discord_30ms)

    assert len(sink.buffer) == VAD_FRAME_BYTES
    for aggressiveness in range(4):  # webrtcvad raises on frame sizes other than 10/20/30 ms
        assert webrtcvad.Vad(aggressiveness).is_speech(bytes(sink.buffer), 16000) is False


def test_audio_sink_accepts_voice_data_packets_as_well_as_raw_pcm():
    from src.cogs.voice import AudioSink

    pcm = np.zeros(960 * 2, dtype=np.int16).tobytes()
    sink = AudioSink()
    sink.write(None, SimpleNamespace(pcm=pcm))
    sink.write(None, pcm)

    assert len(sink.buffer) == 2 * 640  # 20 ms at 16 kHz mono int16, twice


# ── LLM backends ────────────────────────────────────────────────────────────

def _llm(backend, base_url="http://localhost:8010/v1"):
    from src.llm_client import LLMClient

    return LLMClient(base_url=base_url, model="qwen3.5:9b", max_tokens=150,
                     system_prompt="SYSTEM", backend=backend)


@pytest.mark.asyncio
async def test_openai_backend_posts_system_context_then_user_with_thinking_disabled():
    client = _llm("openai")
    post = AsyncMock(return_value=httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}))
    context = [{"role": "user", "content": "before"}, {"role": "assistant", "content": "reply"}]

    with patch.object(client._http, "post", post):
        await client.generate("now", context)

    assert post.await_args.args[0] == "http://localhost:8010/v1/chat/completions"
    payload = post.await_args.kwargs["json"]
    assert [(m["role"], m["content"]) for m in payload["messages"]] == [
        ("system", "SYSTEM"), ("user", "before"), ("assistant", "reply"), ("user", "now"),
    ]
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["max_tokens"] == 150
    assert "tools" not in payload and "tool_choice" not in payload


@pytest.mark.asyncio
async def test_ollama_backend_uses_the_native_chat_api_with_thinking_off():
    client = _llm("ollama", base_url="http://localhost:11434/v1")
    post = AsyncMock(return_value=httpx.Response(200, json={"message": {"content": "hi"}}))

    with patch.object(client._http, "post", post):
        result = await client.generate("hello", [], tools=LLM_TOOLS)

    assert post.await_args.args[0] == "http://localhost:11434/api/chat"  # the OpenAI-compat /v1 is dropped
    payload = post.await_args.kwargs["json"]
    assert payload["think"] is False
    assert payload["stream"] is False
    assert payload["options"] == {"num_predict": 150}
    assert payload["tools"] == LLM_TOOLS
    assert (result.text, result.tool_calls) == ("hi", [])


@pytest.mark.asyncio
async def test_ollama_tool_calls_are_normalised_so_the_voice_cog_can_run_them():
    """Ollama returns arguments as a dict; the voice cog json.loads() a string, as the OpenAI API sends it."""
    from tests.support import make_cogs

    client = _llm("ollama", base_url="http://localhost:11434/v1")
    body = {"message": {"content": "", "tool_calls": [
        {"function": {"name": "play_music", "arguments": {"query": "jazz"}}},
        {"function": {"name": "skip_song", "arguments": {}}},
    ]}}
    post = AsyncMock(return_value=httpx.Response(200, json=body))

    with patch.object(client._http, "post", post):
        result = await client.generate("play jazz", [], tools=LLM_TOOLS)

    first, second = result.tool_calls
    assert result.text is None
    assert (first["type"], first["function"]["name"]) == ("function", "play_music")
    assert json.loads(first["function"]["arguments"]) == {"query": "jazz"}
    assert first["id"] != second["id"]

    bot, voice, music = make_cogs()
    await voice._execute_tool(first)
    assert len(voice._pending_actions) == 1
