"""VoicePipeline rules: bounded conversation memory, failed turns leave no trace, Discord-ready audio."""
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.llm_client import LLMResponse
from src.voice_pipeline import VoicePipeline

PCM_16K = np.zeros(16000, dtype=np.int16).tobytes()


def _pipeline(*, context_window=5, tts_chunks=(b"\x00\x00" * 240,)):
    asr, llm, tts = AsyncMock(), AsyncMock(), MagicMock()

    async def synthesize(_text):
        for chunk in tts_chunks:
            yield chunk

    tts.synthesize = synthesize
    return VoicePipeline(asr, llm, tts, context_window=context_window), asr, llm


async def _turn(pipeline, asr, llm, heard, reply):
    asr.transcribe.return_value = heard
    llm.generate.return_value = reply
    return [chunk async for chunk in pipeline.process_utterance(PCM_16K)]


@pytest.mark.asyncio
async def test_context_keeps_only_the_last_context_window_turns():
    pipeline, asr, llm = _pipeline(context_window=2)

    for i in range(5):
        await _turn(pipeline, asr, llm, f"q{i}", LLMResponse(text=f"a{i}"))

    assert [m["content"] for m in pipeline.context] == ["q3", "a3", "q4", "a4"]


@pytest.mark.asyncio
async def test_a_failed_llm_call_leaves_no_unanswered_message_in_the_context():
    pipeline, asr, llm = _pipeline()

    assert await _turn(pipeline, asr, llm, "lost question", LLMResponse()) == []
    assert pipeline.context == []

    await _turn(pipeline, asr, llm, "retry", LLMResponse(text="ok"))
    assert pipeline.context == [
        {"role": "user", "content": "retry"},
        {"role": "assistant", "content": "ok"},
    ]


@pytest.mark.asyncio
async def test_a_failing_tool_executor_does_not_silence_the_reply():
    pipeline, asr, llm = _pipeline()
    pipeline.tool_executor = AsyncMock(side_effect=RuntimeError("music cog exploded"))
    call = {"function": {"name": "play_music", "arguments": '{"query": "jazz"}'}}

    chunks = await _turn(pipeline, asr, llm, "play jazz", LLMResponse(text="Sure!", tool_calls=[call]))

    pipeline.tool_executor.assert_awaited_once_with(call)
    assert chunks, "the spoken reply must still be produced"
    assert pipeline.context[-1] == {"role": "assistant", "content": "Sure!"}


@pytest.mark.asyncio
async def test_tts_audio_reaches_discord_as_48khz_stereo():
    """TTS speaks 24 kHz mono int16; Discord plays 48 kHz stereo int16 (4x the bytes, same sound in both ears)."""
    tts_chunk = (np.arange(240, dtype=np.int16) * 50).tobytes()
    pipeline, asr, llm = _pipeline(tts_chunks=(tts_chunk,))

    (out,) = await _turn(pipeline, asr, llm, "hello", LLMResponse(text="hi"))

    assert len(out) == 4 * len(tts_chunk)
    samples = np.frombuffer(out, dtype=np.int16)
    assert np.array_equal(samples[0::2], samples[1::2])
