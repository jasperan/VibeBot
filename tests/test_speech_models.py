"""The real Kokoro and Whisper. Downloads 500 MB the first time, so only on request: pytest -m models"""

import asyncio
import time
from difflib import SequenceMatcher

import numpy as np
import pytest
import soxr

from vibebot import asr, tts
from vibebot.config import VoiceSettings
from vibebot.conversation import mentions

pytestmark = pytest.mark.models


@pytest.mark.parametrize(
    "language, voice, sentence",
    [
        ("en", "af_heart", "VibeBot, what is the capital of France?"),
        ("es", "ef_dora", "VibeBot, ¿cuál es la capital de Francia?"),
        ("fr", "ff_siwis", "VibeBot, quelle est la capitale de l'Espagne ?"),
        ("it", "if_sara", "VibeBot, qual è la capitale della Francia?"),
        ("pt", "pf_dora", "VibeBot, qual é a capital da França?"),
    ],
)
async def test_what_the_voice_says_is_understood_in_its_language(language, voice, sentence):
    settings = VoiceSettings(language=language, tts_voice=voice)
    mouth, ear = tts.create(settings), asr.create(settings)
    speech = b"".join([chunk async for chunk in mouth.synthesise(sentence)])
    pcm = soxr.resample(np.frombuffer(speech, dtype=np.int16), mouth.rate, asr.RATE).tobytes()
    heard = await ear.transcribe(pcm)
    await mouth.close()
    await ear.close()
    assert mentions(heard, ["VibeBot"])
    assert SequenceMatcher(None, heard.lower(), sentence.lower()).ratio() > 0.85, heard


async def test_an_interrupted_sentence_does_not_hold_up_the_next():
    engine = tts.create(VoiceSettings())
    await engine.warm_up()

    async def say(text):
        return [chunk async for chunk in engine.synthesise(text)]

    started = time.monotonic()
    long = "Once there was an old lighthouse on a stormy cliff that nobody dared to visit, " * 3
    await say(long)
    whole = time.monotonic() - started
    task = asyncio.create_task(say(long))
    await asyncio.sleep(0.2)
    task.cancel()
    await asyncio.wait([task])
    started = time.monotonic()
    assert await say("Yes.")
    await engine.close()
    assert time.monotonic() - started < whole / 2
