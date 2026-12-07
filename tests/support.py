"""Shared fakes for the behaviour tests: no network, no Discord, no GPU."""
from unittest.mock import AsyncMock, MagicMock


def bot_config() -> dict:
    return {
        "voice": {
            "asr_url": "http://localhost:8000/v1",
            "tts_host": "localhost",
            "tts_port": 3000,
            "tts_voice": "Carter",
            "tts_cfg": 1.5,
            "tts_steps": 5,
            "vad_aggressiveness": 2,
            "silence_threshold_ms": 300,
            "context_window": 5,
            "max_utterance_seconds": 30,
        },
        "llm": {
            "base_url": "http://localhost:8010/v1",
            "model": "qwen3.5:9b",
            "max_tokens": 150,
            "system_prompt": "You are VibeBot.",
        },
        "music": {"max_queue_size": 50, "default_volume": 0.5},
    }


def make_bot():
    """Bot double whose `get_cog` resolves names registered in `bot.registry`."""
    bot = MagicMock()
    bot.config = bot_config()
    bot.registry = {}
    bot.get_cog.side_effect = bot.registry.get
    return bot


def make_cogs():
    """Real VoiceCog and MusicCog sharing one bot double."""
    from src.cogs.music import MusicCog
    from src.cogs.voice import VoiceCog

    bot = make_bot()
    voice, music = VoiceCog(bot), MusicCog(bot)
    bot.registry.update(VoiceCog=voice, MusicCog=music)
    return bot, voice, music


class FakeVoiceClient:
    """discord.VoiceClient stand-in: records call order, plays for `drain_polls` polls."""

    def __init__(self, events=None, drain_polls=3):
        self.events = events if events is not None else []
        self.guild = MagicMock(name="guild")
        self.source = None
        self.stops = 0
        self.disconnect = AsyncMock()
        self._playing = False
        self._drain_polls = drain_polls

    def is_connected(self):
        return True

    def is_playing(self):
        if self._playing and self._drain_polls > 0:
            self._drain_polls -= 1
            self.events.append("playing")
            return True
        if self._playing:
            self._playing = False
            self.events.append("drained")
        return False

    def play(self, source, **_kwargs):
        self.events.append("play")
        self.source = source
        self._playing = True

    def stop(self):
        self.stops += 1
        self._playing = False

    def listen(self, sink):
        self.sink = sink

    def stop_listening(self):
        self.events.append("stop_listening")


def fake_interaction(voice_client=None):
    interaction = MagicMock()
    interaction.guild.voice_client = voice_client
    interaction.response.send_message = AsyncMock()
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()
    return interaction


def replies(interaction) -> list[str]:
    """Every message the command sent back, in order."""
    calls = interaction.response.send_message.await_args_list + interaction.followup.send.await_args_list
    return [c.args[0] for c in calls]
