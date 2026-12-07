"""Voice mode timing rules: playback starts early, music commands wait, speech interrupts, silence ends."""
import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest

from tests.support import FakeVoiceClient, make_cogs

FRAME = b"\x01\x00" * 1920  # 20 ms of 48 kHz stereo: 3840 bytes


def _tool(name, **args):
    return {"function": {"name": name, "arguments": json.dumps(args)}}


@pytest.mark.asyncio
async def test_music_tool_calls_wait_until_the_spoken_reply_has_drained():
    """Starting, skipping or stopping music while the reply plays would cut it off or strand the track."""
    events = []
    bot, voice, music = make_cogs()

    async def voice_play(guild, query):
        events.append(f"play_music:{query}")

    async def voice_skip(guild):
        events.append("skip_song")

    async def voice_stop(guild):
        events.append("stop_music")

    music.voice_play, music.voice_skip, music.voice_stop = voice_play, voice_skip, voice_stop

    async def pipeline(_pcm):
        await voice._execute_tool(_tool("play_music", query="jazz"))
        await voice._execute_tool(_tool("skip_song"))
        await voice._execute_tool(_tool("stop_music"))
        yield FRAME

    voice._pipeline.process_utterance = pipeline

    await voice._handle_utterance(b"pcm", FakeVoiceClient(events))

    assert events.count("drained") == 1
    assert events[events.index("drained") + 1:] == ["play_music:jazz", "skip_song", "stop_music"]


@pytest.mark.asyncio
async def test_every_music_tool_offered_to_the_llm_has_a_handler():
    """A tool the LLM may call but _execute_tool ignores is a voice command that silently does nothing."""
    from src.cogs.voice import MUSIC_TOOLS

    sample = {"string": "x", "number": 0.5}
    for tool in MUSIC_TOOLS:
        function = tool["function"]
        schema = function["parameters"]
        args = {name: sample[schema["properties"][name]["type"]] for name in schema.get("required", [])}
        bot, voice, music = make_cogs()
        music.set_volume = MagicMock()

        await voice._execute_tool(_tool(function["name"], **args))

        assert voice._pending_actions or music.set_volume.called, f"{function['name']} has no handler"


@pytest.mark.asyncio
async def test_playback_starts_before_the_first_tts_chunk_arrives():
    events = []
    bot, voice, music = make_cogs()

    async def pipeline(_pcm):
        events.append("pipeline-started")
        await asyncio.sleep(0)  # TTS latency
        events.append("first-chunk")
        yield FRAME

    voice._pipeline.process_utterance = pipeline
    voice_client = FakeVoiceClient(events, drain_polls=0)

    await voice._handle_utterance(b"pcm", voice_client)

    assert events.index("play") < events.index("pipeline-started") < events.index("first-chunk")
    assert voice_client.source.read() == FRAME  # the chunk was fed to the already-playing source


async def _run_listen_loop(voice, frames, vad_results, voice_client):
    """Run _listen_loop over pre-loaded 16 kHz VAD frames until the sink is drained."""
    from src.cogs import voice as voice_module

    sink = voice_module.AudioSink()
    for frame in frames:
        sink.buffer.extend(frame)
    voice._vad = MagicMock()
    voice._vad.is_speech.side_effect = list(vad_results)
    voice.is_listening = True
    with patch.object(voice_module, "AudioSink", return_value=sink):
        task = asyncio.create_task(voice._listen_loop(voice_client))
        for _ in range(200):
            if len(sink.buffer) < voice_module.VAD_FRAME_BYTES:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.03)
        voice.is_listening = False
        await asyncio.wait_for(task, 2)
    assert voice._vad.is_speech.call_count == len(frames), "the loop did not consume every frame"


@pytest.mark.asyncio
async def test_speech_while_the_bot_is_responding_interrupts_playback():
    from src.cogs.voice import VAD_FRAME_BYTES

    bot, voice, music = make_cogs()
    voice_client = FakeVoiceClient(drain_polls=10**6)
    voice_client.play(MagicMock())  # the bot is mid-reply
    voice._is_responding = True
    voice._dispatch_utterance = MagicMock()

    await _run_listen_loop(voice, [b"\x01\x00" * (VAD_FRAME_BYTES // 2)], [True], voice_client)

    assert voice_client.stops == 1
    assert voice._is_responding is False


@pytest.mark.asyncio
@pytest.mark.parametrize("silent_frames, dispatched", [(9, False), (10, True)])
async def test_utterance_ends_after_the_configured_silence(silent_frames, dispatched):
    """silence_threshold_ms=300 with 30 ms VAD frames: ten silent frames close the utterance."""
    from src.cogs.voice import VAD_FRAME_BYTES

    bot, voice, music = make_cogs()
    voice._dispatch_utterance = MagicMock()
    frames = [bytes([i + 1]) * VAD_FRAME_BYTES for i in range(3 + silent_frames)]

    await _run_listen_loop(voice, frames, [True] * 3 + [False] * silent_frames, FakeVoiceClient())

    if dispatched:
        voice._dispatch_utterance.assert_called_once()
        pcm = voice._dispatch_utterance.call_args.args[0]
        assert pcm == b"".join(frames[:3])  # speech only; trailing silence is not sent to ASR
    else:
        voice._dispatch_utterance.assert_not_called()
