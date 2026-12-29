"""Records a real conversation: the bot with the models from config.yaml, in the local Discord server the
tests use. Writes the audio of the call and what was said when.

    uv run python scripts/record_demo.py --song some-music.wav --output docs/demo

The people are Kokoro voices. YouTube search is replaced by --song; everything else is the shipped code.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest
import soxr
from aiohttp import web

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
from fake_discord import GUILD_ID, FakeDiscord

from vibebot import config, music, tts
from vibebot.bot import VibeBot
from vibebot.config import VoiceSettings

RATE = 48000

MOON = "Hey VibeBot, how far away is the moon?"
LIGHT = "And how long does light take to get here from there?"
JAZZ = "Hey VibeBot, put on some slow jazz."
CAR = "Oh, I like this one. Did you see Ben's new car?"
STORY = "VibeBot, tell us a long story about a haunted lighthouse."
QUIETER = "Hang on. Can you turn the music down a little?"


class Person:
    def __init__(self, member, voice: str):
        self.member = member
        self.engine = tts.create(VoiceSettings(tts_voice=voice))

    async def prepare(self, text: str) -> bytes:
        pcm = b"".join([chunk async for chunk in self.engine.synthesise(text)])
        return soxr.resample(np.frombuffer(pcm, dtype=np.int16), self.engine.rate, RATE).tobytes()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--song", type=Path, required=True)
    parser.add_argument("--title", default="Slow Blue Morning")
    parser.add_argument("--output", type=Path, default=Path("docs/demo"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("vibebot").setLevel(logging.DEBUG)
    settings = config.load()
    patch = pytest.MonkeyPatch()
    server = FakeDiscord()
    ana, ben = Person(server.add_member("Ana"), "af_bella"), Person(server.add_member("Ben"), "am_michael")
    events: list[dict] = []
    spoken: list[tuple[float, np.ndarray]] = []

    app = web.Application()
    app.router.add_get("/song.wav", lambda request: _file(args.song))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    url = f"http://127.0.0.1:{runner.addresses[0][1]}/song.wav"
    patch.setattr(music, "_extract", lambda query, cookies: music.Song(args.title, "", url, 180))

    async with server.run(patch):
        bot = VibeBot(settings)
        await bot.login("demo")
        connection = asyncio.create_task(bot.connect())
        await bot.wait_until_ready()
        await ana.member.join()
        texts = {ana: [MOON, LIGHT, CAR], ben: [JAZZ, STORY, QUIETER]}
        lines = {text: await person.prepare(text) for person, said in texts.items() for text in said}
        print(*await ana.member.command("listen"))
        session = bot.sessions[GUILD_ID]
        origin = time.monotonic()
        talking: list[list[float]] = []  # when the bot was speaking, as opposed to playing music

        async def watch() -> None:
            while True:
                now = time.monotonic() - origin
                if session.mixer.speaking and not session.mixer.speech_paused:
                    if talking and now - talking[-1][1] < 0.5:
                        talking[-1][1] = now
                    else:
                        talking.append([now, now])
                await asyncio.sleep(0.02)

        watcher = asyncio.create_task(watch())

        async def say(person: Person, text: str, cut_in_after: float | None = None) -> None:
            """Speak and wait for the answer, or start talking that long into the bot's next answer."""
            mono = lines[text]
            stereo = np.repeat(np.frombuffer(mono, dtype=np.int16), 2).tobytes()
            if cut_in_after is not None:
                played = session.mixer.speech_played
                async with asyncio.timeout(20):
                    while session.mixer.speech_played < played + cut_in_after * RATE * 4:
                        await asyncio.sleep(0.01)
            replied = session._reply
            started = time.monotonic()
            await person.member.speak(stereo)
            ended = started + len(mono) / 2 / RATE
            spoken.append((started - origin, np.frombuffer(mono, dtype=np.int16)))
            event = {
                "who": person.member.name,
                "said": text,
                "start": started - origin,
                "end": ended - origin,
            }
            events.append(event)
            deadline = time.monotonic() + 6
            while session._reply is replied and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            if session._reply is replied:
                return
            timing = session.last_timing
            while session.last_timing is timing and not session._reply.done():
                await asyncio.sleep(0.02)
            event["timing"] = str(session.last_timing)
            event["answered_after"] = round(session.last_timing.total, 2)

        async def finish() -> None:
            await asyncio.wait([session._reply])
            events.append(
                {"who": "VibeBot", "said": session.history._lines[-1].text, "end": time.monotonic() - origin}
            )

        await say(ana, MOON)
        await finish()
        await say(ana, LIGHT)
        await finish()
        await ben.member.join()
        await asyncio.sleep(0.5)
        await say(ben, JAZZ)
        await finish()
        await asyncio.sleep(3)
        await say(ana, CAR)
        await say(ben, STORY)
        story = session.history._lines[-1]
        await say(ben, QUIETER, cut_in_after=2.5)
        events.insert(-1, {"who": "VibeBot", "said": story.text})
        await finish()
        await asyncio.sleep(3)
        length = time.monotonic() - origin
        bot_audio = server.heard_since(origin)
        offset = max(0.0, server.recording_started - origin)
        volume = session.player.volume
        watcher.cancel()
        await bot.close()
        connection.cancel()
        await asyncio.wait([connection])
    await runner.cleanup()
    patch.undo()

    people = np.zeros(int(length * RATE) + RATE, dtype=np.int32)
    for start, samples in spoken:
        people[int(start * RATE) :][: len(samples)] += samples
    machine = np.zeros_like(people)
    machine[int(offset * RATE) :][: len(bot_audio)] += bot_audio[: len(people) - int(offset * RATE)]
    args.output.mkdir(parents=True, exist_ok=True)
    both = np.clip(np.stack([people, machine], axis=1), -32768, 32767).astype(np.int16)
    with wave.open(str(args.output / "call.wav"), "wb") as wav:  # left: people, right: the bot
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(both.tobytes())
    report = {"llm": bot.engines.llm.name, "asr": bot.engines.asr.name, "tts": bot.engines.tts.name,
              "final_volume": volume, "undecryptable": session.sink.undecryptable, "seconds": length, "talking": talking, "events": events}  # fmt: skip
    (args.output / "call.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


async def _file(path: Path) -> web.FileResponse:
    return web.FileResponse(path)


asyncio.run(main())
