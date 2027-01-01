"""The `vibebot` command: run the bot, check the setup, or try the voice without Discord."""

import argparse
import asyncio
import ctypes.util
import importlib.util
import logging
import os
import shutil
import signal
import subprocess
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
from vibebot.services import Services
from vibebot.turns import RATE

# Said by the voice and then given to the recogniser
CHECK_SENTENCES = {
    "en": "The quick brown fox jumps over the lazy dog.",
    "es": "Baja un poco la música, por favor.",
    "fr": "Demain nous allons manger une glace à la plage.",
    "it": "Domani andiamo a mangiare un gelato in spiaggia.",
    "pt": "Amanhã vamos comer um sorvete na praia.",
}
NO_MUSIC = "You cannot play music in this conversation; say so if somebody asks for it."


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="vibebot", description="A Discord bot you can talk to in a voice channel."
    )
    parser.add_argument("--version", action="version", version=f"vibebot {__version__}")
    parser.add_argument("-c", "--config", default="config.yaml", help="settings file (default: %(default)s)")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="also log what is said and other details"
    )
    commands = parser.add_subparsers(dest="command", metavar="command")
    commands.add_parser("run", help="start the bot (the default)")
    commands.add_parser("check", help="test the token, the models and everything else the bot needs")
    talk = commands.add_parser("talk", help="ask one question without Discord and save the spoken answer")
    talk.add_argument("question", help="the question as text, or an audio file")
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
    except BrokenPipeError:  # vibebot check | head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)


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


AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm"}


def read_audio(path: Path) -> bytes:
    """Any audio file as 16 kHz mono PCM."""
    if not path.is_file():
        raise ConfigError(f"{path} not found")
    command = ["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True)
    except FileNotFoundError:
        raise ConfigError("ffmpeg is missing (apt install ffmpeg / brew install ffmpeg)") from None
    if result.returncode or not result.stdout:
        raise ConfigError(f"{path} is not audio that FFmpeg can read")
    return result.stdout


def _require_writable(path: Path) -> None:
    """Checked first, so that an answer is not made and then lost."""
    if path.is_dir() or not os.access(path.parent, os.W_OK):
        raise ConfigError(f"cannot write {path}")


async def talk_once(settings: Settings, question: str, output: Path) -> None:
    from vibebot.session import Engines

    is_file = Path(question).suffix.lower() in AUDIO_SUFFIXES
    recording = read_audio(Path(question)) if is_file else None
    _require_writable(output)
    engines, services = Engines(settings), Services(settings.services)
    try:
        print("Loading the models ...", file=sys.stderr)
        await services.start()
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
        history = History(settings.voice.context_window, settings.voice.language)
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

        async for part in engines.llm.stream(history.messages(settings.llm.system_prompt, NO_MUSIC)):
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
        await services.stop()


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

    services = Services(settings.services)
    try:
        engines = Engines(settings)
        if settings.services:
            try:
                await services.start()
                report(True, "services", ", ".join(settings.services))
            except BackendError as e:
                report(False, "services", str(e))
        await _check_models(engines, settings, report)
        await engines.close()
    except BackendError as e:
        report(False, "speech", str(e))
    finally:
        await services.stop()
    print("\nReady: start it with  uv run vibebot" if not failures else f"\n{failures} to fix.")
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


async def _check_models(engines, settings: Settings, report) -> None:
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

    language = "en" if settings.voice.language == "auto" else settings.voice.language
    sentence = CHECK_SENTENCES.get(language, CHECK_SENTENCES["en"])

    async def speak() -> bytes:
        return b"".join([chunk async for chunk in engines.tts.synthesise(sentence)])

    await timed(
        "language model",
        engines.llm,
        lambda: engines.llm.complete(
            [{"role": "user", "content": "Say hi."}], max_tokens=settings.llm.token_budget(10)
        ),
    )
    speech = await timed("speech synthesis", engines.tts, speak)
    if not speech:  # nothing to recognise; still find out whether the recogniser loads
        await timed("speech recognition", engines.asr, lambda: engines.asr.transcribe(bytes(RATE)))
        return
    samples = np.frombuffer(speech[: len(speech) // 2 * 2], dtype=np.int16)
    pcm = soxr.resample(samples, engines.tts.rate, RATE).tobytes()
    text = await timed("speech recognition", engines.asr, lambda: engines.asr.transcribe(pcm))
    if text is not None and language in CHECK_SENTENCES:
        same = SequenceMatcher(None, text.lower(), sentence.lower()).ratio() > 0.8
        hint = "" if same else f" instead of “{sentence}”; a larger voice.asr_model may help"
        report(same, "round trip", f"heard itself say “{text}”{hint}")
