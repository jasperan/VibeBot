"""Voice mode vs music mode: who may start when, and what /listen and /leave start and stop."""
from unittest.mock import AsyncMock

import pytest

from tests.support import FakeVoiceClient, fake_interaction, make_cogs, replies


@pytest.mark.asyncio
async def test_listen_is_refused_while_music_plays():
    bot, voice, music = make_cogs()
    music.is_playing = True
    bot.services.ensure_running = AsyncMock()
    interaction = fake_interaction(FakeVoiceClient())

    await voice.listen.callback(voice, interaction)

    assert voice.is_listening is False
    bot.services.ensure_running.assert_not_awaited()
    assert any("/stop" in r for r in replies(interaction))


@pytest.mark.asyncio
async def test_play_is_refused_while_listening():
    bot, voice, music = make_cogs()
    voice.is_listening = True
    music._search_youtube = AsyncMock()
    interaction = fake_interaction(FakeVoiceClient())

    await music.play.callback(music, interaction, "some song")

    music._search_youtube.assert_not_awaited()
    assert music.is_playing is False
    assert any("/listen" in r for r in replies(interaction))


@pytest.mark.asyncio
async def test_voice_commanded_music_still_works_while_listening():
    """The LLM's play_music tool runs *during* voice mode, so voice_play must not be gated by it."""
    bot, voice, music = make_cogs()
    voice.is_listening = True
    music._search_youtube = AsyncMock(
        return_value={"title": "Song", "url": "http://x", "webpage_url": "", "duration": 1}
    )
    guild = FakeVoiceClient().guild
    guild.voice_client.is_playing.return_value = True  # queue path: no ffmpeg process is spawned

    await music.voice_play(guild, "song")

    assert [t["title"] for t in music.queue] == ["Song"]


@pytest.mark.asyncio
async def test_listen_starts_the_gpu_services_lazily_then_listens():
    bot, voice, music = make_cogs()
    bot.services.is_running = False
    bot.services.ensure_running = AsyncMock()

    async def idle_loop(_voice_client):
        pass

    voice._listen_loop = idle_loop
    interaction = fake_interaction(FakeVoiceClient())

    await voice.listen.callback(voice, interaction)

    bot.services.ensure_running.assert_awaited_once()
    assert voice.is_listening is True
    await voice._listen_task


@pytest.mark.asyncio
async def test_listen_reports_a_service_startup_timeout_and_stays_idle():
    bot, voice, music = make_cogs()
    bot.services.is_running = False
    bot.services.ensure_running = AsyncMock(
        side_effect=TimeoutError("Service asr did not become healthy within 120s")
    )
    interaction = fake_interaction(FakeVoiceClient())

    await voice.listen.callback(voice, interaction)

    assert voice.is_listening is False
    assert voice._listen_task is None
    assert any("Failed to start services" in r for r in replies(interaction))


@pytest.mark.asyncio
async def test_leave_frees_the_gpu_services_and_resets_music_and_conversation():
    bot, voice, music = make_cogs()
    bot.services.is_running = True
    bot.services.shutdown = AsyncMock()
    voice.is_listening = True
    voice._pipeline._context.append({"role": "user", "content": "hi"})
    music.queue.append({"title": "next", "url": "http://x"})
    music.is_playing = True
    voice_client = FakeVoiceClient()
    interaction = fake_interaction(voice_client)

    await voice.leave.callback(voice, interaction)

    voice_client.disconnect.assert_awaited_once()
    bot.services.shutdown.assert_awaited_once()
    assert voice.is_listening is False
    assert voice._pipeline.context == []
    assert len(music.queue) == 0
    assert music.is_playing is False
