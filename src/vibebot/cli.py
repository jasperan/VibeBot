"""The `vibebot` command: run the bot, check the setup, or try the voice without Discord."""

import argparse
import asyncio
import ctypes.util
import importlib.util
import logging
import shutil
import signal
import sys
import time
import wave
from difflib import SequenceMatcher
from pathlib import Path

import httpx
import numpy as np
import soxr

from vibebot import __version__, config
from vibebot.config import ConfigError, Settings
from vibebot.conversation import History, SentenceSplitter
from vibebot.errors import BackendError
from vibebot.turns import RATE

CHECK_SENTENCE = "The quick brown fox jumps over the lazy dog."


def main() -> None:
    parser = argparse.ArgumentParser(prog="vibebot", description=__doc__.replace("`", ""))
    parser.add_argument("--version", action="version", version=f"vibebot {__version__}")
    parser.add_argument("-c", "--config", default="config.yaml", help="settings file (default: %(default)s)")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="also log what is said and other details"
    )
    commands = parser.add_subparsers(dest="command", metavar="command")
    commands.add_parser("run", help="start the bot (the default)")
    commands.add_parser("check", help="test the token, the models and everything else the bot needs")
    talk = commands.add_parser("talk", help="ask one question without Discord and save the spoken answer")
    talk.add_argument("question", help="a .wav file, or the question as text")
    talk.add_argument("-o", "--output", default="answer.wav", help="where to save it (default: %(default)s)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.command in (None, "run") else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("vibebot").setLevel(logging.DEBUG if args.verbose else logging.INFO)
    for noisy in ("httpx", "discord.ext.voice_recv", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("phonemizer").setLevel(logging.ERROR)

    try:
        settings = config.load(args.config)
        if args.command == "check":
            sys.exit(asyncio.run(check(settings)))
        elif args.command == "talk":
            asyncio.run(talk_once(settings, args.question, Path(args.output)))
        else:
            asyncio.run(run(settings))
    except (ConfigError, BackendError) as e:
        sys.exit(f"vibebot: {e}")
    except KeyboardInterrupt:
        sys.exit(130)


async def run(settings: Settings) -> None:
    import discord

    from vibebot.bot import VibeBot

    token = config.require_token(settings)
    if problem := _missing_library():
        raise ConfigError(problem)
    bot = VibeBot(settings)
    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        async with bot:
            await bot.start(token)
    except asyncio.CancelledError:
        logging.getLogger("vibebot").info("Stopped")
    except discord.LoginFailure:
        raise ConfigError(
            "Discord rejected the bot token. Copy it again from the developer portal."
        ) from None


def _missing_library() -> str | None:
    if not ctypes.util.find_library("opus"):
        return "libopus is missing. Install it: apt install libopus0, or brew install opus"
    return None


# -- talk ------------------------------------------------------------------------------------------


def _read_wav(path: Path) -> bytes:
    """Any 16-bit WAV as 16 kHz mono PCM."""
    try:
        with wave.open(str(path)) as wav:
            if wav.getsampwidth() != 2:
                raise ConfigError(
                    f"{path} is not a 16-bit WAV; convert it: ffmpeg -i {path} -sample_fmt s16 out.wav"
                )
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
            mono = samples.reshape(-1, wav.getnchannels()).mean(axis=1).astype(np.int16)
            return soxr.resample(mono, wav.getframerate(), RATE).tobytes()
    except FileNotFoundError:
        raise ConfigError(f"{path} not found") from None
    except (wave.Error, EOFError) as e:
        raise ConfigError(
            f"{path} is not a WAV file ({e}); convert it: ffmpeg -i {path} question.wav"
        ) from None


async def talk_once(settings: Settings, question: str, output: Path) -> None:
    from vibebot.session import Engines

    recording = _read_wav(Path(question)) if question.lower().endswith(".wav") else None
    engines = Engines(settings)
    try:
        print("Loading the models ...", file=sys.stderr)
        await asyncio.gather(engines.llm.warm_up(), engines.tts.warm_up())
        if recording is not None:
            await engines.asr.warm_up()
            started = time.monotonic()
            question = await engines.asr.transcribe(recording)
            print(f"You:     {question or '(nothing recognised)'}   [{time.monotonic() - started:.1f} s]")
            if not question:
                return
        else:
            print(f"You:     {question}")
        history = History(settings.voice.context_window)
        history.heard("You", question)
        splitter, audio, first = SentenceSplitter(), bytearray(), None
        started = time.monotonic()

        async def say(sentences: list[str]) -> None:
            nonlocal first
            for sentence in sentences:
                async for chunk in engines.tts.synthesise(sentence):
                    first = first or time.monotonic() - started
                    audio.extend(chunk)
                print(f"VibeBot: {sentence}")

        async for part in engines.llm.stream(history.messages(settings.llm.system_prompt)):
            if isinstance(part, str):
                await say(splitter.feed(part))
        await say(splitter.finish())
        if first is None:
            raise BackendError("the language model gave an empty answer")
        with wave.open(str(output), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(engines.tts.rate)
            wav.writeframes(audio)
        seconds = len(audio) / 2 / engines.tts.rate
        print(
            f"First sound after {first:.1f} s. Saved {seconds:.1f} s of speech to {output}", file=sys.stderr
        )
    finally:
        await engines.close()


# -- check -----------------------------------------------------------------------------------------


async def check(settings: Settings) -> int:
    """Print one line per requirement and return the exit code."""
    from vibebot.session import Engines

    failures = 0

    def report(ok: bool, what: str, detail: str) -> None:
        nonlocal failures
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {what:<20} {detail}", flush=True)

    try:
        report(True, "discord token", await _token_owner(config.require_token(settings)))
    except (ConfigError, httpx.HTTPError) as e:
        report(False, "discord token", str(e) or type(e).__name__)
    problem = _missing_library()
    report(not problem, "libopus", problem or "found")
    ffmpeg = shutil.which("ffmpeg")
    report(
        bool(ffmpeg),
        "ffmpeg",
        ffmpeg or "missing, music will not play (apt install ffmpeg / brew install ffmpeg)",
    )
    deno = shutil.which("deno") or importlib.util.find_spec("deno")
    report(
        bool(deno),
        "javascript runtime",
        "deno found" if deno else "missing, YouTube will not work; run: uv sync",
    )

    engines = Engines(settings)
    try:
        await _check_models(engines, report)
    finally:
        await engines.close()
    print("\nReady: start it with  vibebot" if not failures else f"\n{failures} to fix.")
    return 1 if failures else 0


async def _token_owner(token: str) -> str:
    async with httpx.AsyncClient(timeout=10) as http:
        response = await http.get(
            "https://discord.com/api/v10/users/@me", headers={"Authorization": f"Bot {token}"}
        )
    if response.status_code == 401:
        raise ConfigError("Discord rejected it. Copy it again from the developer portal.")
    response.raise_for_status()
    return f"works, the bot is {response.json()['username']}"


async def _check_models(engines, report) -> None:
    async def timed(what: str, engine, work) -> object:
        """Load the model first, so the time shown is what a conversation would see."""
        try:
            await engine.warm_up()
            started = time.monotonic()
            result = await work()
        except BackendError as e:
            report(False, what, str(e))
            return None
        report(True, what, f"{engine.name}, {time.monotonic() - started:.1f} s")
        return result

    async def speak() -> bytes:
        return b"".join([chunk async for chunk in engines.tts.synthesise(CHECK_SENTENCE)])

    await timed(
        "language model",
        engines.llm,
        lambda: engines.llm.complete([{"role": "user", "content": "Say hi."}], 10),
    )
    speech = await timed("speech synthesis", engines.tts, speak)
    if not speech:  # nothing to recognise; still find out whether the recogniser loads
        await timed("speech recognition", engines.asr, lambda: engines.asr.transcribe(bytes(RATE)))
        return
    samples = np.frombuffer(speech[: len(speech) // 2 * 2], dtype=np.int16)
    pcm = soxr.resample(samples, engines.tts.rate, RATE).tobytes()
    text = await timed("speech recognition", engines.asr, lambda: engines.asr.transcribe(pcm))
    if text is not None:
        same = SequenceMatcher(None, text.lower(), CHECK_SENTENCE.lower()).ratio() > 0.8
        report(same, "round trip", f"said “{CHECK_SENTENCE}”, heard “{text}”")
