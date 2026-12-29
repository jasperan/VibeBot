import asyncio
import wave
from pathlib import Path

import numpy as np
import pytest
import soxr
from fake_discord import FakeDiscord

from vibebot import config
from vibebot.bot import VibeBot
from vibebot.errors import BackendError

SPEECH_WAV = Path(__file__).with_name("speech.wav")  # "Hey VibeBot, are you there?", made with Kokoro


def speech_16k() -> bytes:
    with wave.open(str(SPEECH_WAV)) as wav:
        return wav.readframes(wav.getnframes())


@pytest.fixture(scope="session")
def speech() -> bytes:
    """A spoken sentence as a microphone in Discord delivers it."""
    mono = soxr.resample(np.frombuffer(speech_16k(), dtype=np.int16), 16000, 48000)
    return np.repeat(mono, 2).tobytes()


class ScriptedEngines:
    """Stands in for the three models: hears `transcripts` in order and gives `answers` in order.

    The voice is a 1 kHz tone lasting 0.1 s per word, which makes it easy to find in what the bot sends.
    """

    def __init__(self):
        self.asr = self.llm = self.tts = self
        self.name, self.rate = "scripted", 24000
        self.transcripts: list[str] = []
        self.answers: list = []
        self.heard: list[bytes] = []
        self.prompts: list[list[dict]] = []
        self.error: BackendError | None = None
        self.recognition_takes = 0.0
        self.thinking_takes = 0.0
        self.recognising = 0

    async def is_up(self):
        return self.error is None

    async def warm_up(self):
        if self.error:
            raise self.error

    async def close(self):
        pass

    async def transcribe(self, pcm):
        assert not self.recognising, "two sentences at once"
        self.recognising += 1
        self.heard.append(pcm)
        await asyncio.sleep(self.recognition_takes)
        self.recognising -= 1
        return self.transcripts.pop(0)

    async def stream(self, messages, tools=None, max_tokens=None):
        self.prompts.append(messages)
        if self.error:
            raise self.error
        answer = self.answers.pop(0)
        await asyncio.sleep(self.thinking_takes)
        for part in answer:
            await asyncio.sleep(0)
            if isinstance(part, Exception):
                raise part
            yield part

    async def complete(self, messages, max_tokens=None):
        return "A recap."

    async def synthesise(self, text):
        time = np.arange(len(text.split()) * 2400) / 24000
        yield (8000 * np.sin(2 * np.pi * 1000 * time)).astype(np.int16).tobytes()


def level(samples: np.ndarray, frequency: int) -> float:
    """How strong one frequency is in 48 kHz audio; 1.0 is a full-scale sine."""
    if len(samples) == 0:
        return 0.0
    time = np.arange(len(samples)) / 48000
    return 2 * abs(np.mean(samples / 32768 * np.exp(-2j * np.pi * frequency * time)))


def steady_level(samples: np.ndarray, frequency: int) -> float:
    """`level` of continuous sound, ignoring the hiccups a busy machine puts into real-time audio."""
    return float(
        np.median([level(samples[i : i + 4800], frequency) for i in range(0, len(samples) - 4799, 4800)])
    )


@pytest.fixture
def settings():
    return config.parse({"discord": {"token": "test"}, "voice": {"silence_threshold_ms": 300}})


@pytest.fixture
async def call(monkeypatch, settings):
    """A running bot in a fake Discord server; Ana is in the voice channel."""
    engines = ScriptedEngines()
    monkeypatch.setattr("vibebot.bot.Engines", lambda _: engines)
    server = FakeDiscord()
    server.engines = engines
    server.ana = server.add_member("Ana")
    async with server.run(monkeypatch):
        bot = server.client = VibeBot(settings)
        await bot.login("test")
        connection = asyncio.create_task(bot.connect())
        await bot.wait_until_ready()
        await server.ana.join()
        yield server
        await bot.close()
        connection.cancel()
        await asyncio.wait([connection])


async def until(condition, within: float = 5) -> None:
    async with asyncio.timeout(within):
        while not condition():
            await asyncio.sleep(0.02)
