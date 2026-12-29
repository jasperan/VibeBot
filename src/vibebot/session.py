"""One voice call: hears people, decides when to answer, talks and plays music."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import discord

from vibebot import asr, llm, tts
from vibebot.config import Settings
from vibebot.conversation import PERSONALITIES, History, SentenceSplitter, mentions
from vibebot.errors import BackendError
from vibebot.llm import ToolCall
from vibebot.mixer import Mixer, SpeechResampler
from vibebot.music import MusicError, Player, find
from vibebot.receive import SpeechSink, VoiceClient
from vibebot.services import Services
from vibebot.turns import TurnDetector

log = logging.getLogger(__name__)

FOLLOW_UP_SECONDS = 20  # after an answer, the same person can go on without saying the name again
ALONE_SECONDS = 60


def _tool(name: str, description: str, **properties: dict) -> dict:
    parameters = {"type": "object", "properties": properties, "required": list(properties)}
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


TOOLS = [
    _tool(
        "play_music",
        "Find a song on YouTube and play it in the voice channel. Only when asked to play something.",
        query={"type": "string", "description": "Song title, artist or search phrase"},
    ),
    _tool("skip_song", "Skip the current song."),
    _tool("pause_music", "Pause the music."),
    _tool("resume_music", "Resume the paused music."),
    _tool("stop_music", "Stop the music and clear the queue."),
    _tool(
        "set_volume",
        "Set the music volume.",
        percent={"type": "number", "description": "0 is silent, 100 is full volume"},
    ),
]


def music_situation(player: Player) -> str:
    """What the language model knows about the music, for "what song is this?" and "a bit louder"."""
    if player.current is None:
        return f"No music is playing. The volume is {player.volume} percent."
    state = "Paused" if player.paused else "Now playing"
    return (
        f"{state}: {player.current.title}, at volume {player.volume} percent, "
        f"with {len(player.queue)} more in the queue."
    )


@dataclass
class Timing:
    """Seconds from the end of somebody's sentence to the bot's first sound, and where they went."""

    waited: float  # making sure they had finished
    recognised: float
    thought: float
    voiced: float

    @property
    def total(self) -> float:
        return self.waited + self.recognised + self.thought + self.voiced

    def __str__(self) -> str:
        return (
            f"{self.total:.1f} s (end of turn {self.waited:.1f}, speech recognition {self.recognised:.1f}, "
            f"language model {self.thought:.1f}, voice {self.voiced:.1f})"
        )


class Engines:
    """The three models, shared by every server the bot is in.

    Create it before connecting to Discord: importing the local speech libraries takes seconds during
    which nothing else runs, long enough for Discord to drop a voice call. The models themselves are
    loaded by warm_up.
    """

    def __init__(self, settings: Settings):
        self.asr = asr.create(settings.voice)
        self.llm = llm.ChatModel(settings.llm)
        self.tts = tts.create(settings.voice)

    async def warm_up(self) -> None:
        """Load the models, so the first answer is as fast as the rest. Reports everything that is wrong."""
        results = await asyncio.gather(
            self.asr.warm_up(), self.llm.warm_up(), self.tts.warm_up(), return_exceptions=True
        )
        failed = [r for r in results if isinstance(r, BaseException)]
        for error in failed:
            if not isinstance(error, BackendError):
                raise error
        if failed:
            raise BackendError("; ".join(map(str, failed)))

    async def close(self) -> None:
        await asyncio.gather(self.asr.close(), self.llm.close(), self.tts.close())


class Session:
    def __init__(
        self,
        settings: Settings,
        engines: Engines,
        services: Services,
        voice: VoiceClient,
        send: Callable[[str], Awaitable],
        on_alone: Callable[[], Awaitable],
    ):
        self._settings = settings
        self._engines = engines
        self._services = services
        self._send = send
        self._on_alone = on_alone
        self._loop = asyncio.get_running_loop()
        self._tasks: set[asyncio.Task] = set()
        self._closed = False
        self.voice = voice

        self.mixer = Mixer(settings.music.default_volume, settings.music.duck_to, self._track_ended)
        self.player = Player(self.mixer, settings.music.max_queue_size, self._wake, self.notify)

        self.listening = False
        self.sink = SpeechSink(self._audio_received)
        self._detectors: dict[int, TurnDetector] = {}
        self._ticker: asyncio.Task | None = None
        self._recognising = asyncio.Lock()
        self._unheard: dict[int, int] = {}  # turns per person that are still being recognised

        self.history = History(settings.voice.context_window)
        self.personality = "default"
        self.last_timing: Timing | None = None
        self._reply: asyncio.Task | None = None
        self._reply_to: int | None = None
        self._audible = False
        self._answered_at: dict[int, float] = {}
        self._alone: asyncio.TimerHandle | None = None
        self._reported: dict[str, float] = {}

        self._receive()

    # -- life cycle --------------------------------------------------------------------------------

    async def listen(self) -> None:
        """Load the models and start listening. Raises BackendError when something is not available."""
        await self._services.start()
        await self._engines.warm_up()
        if self._closed or self.listening:
            return
        self.listening = self.sink.enabled = True
        self._ticker = self._spawn(self._watch_turns())

    def stop_listening(self) -> None:
        """Stop hearing anything and forget the conversation."""
        self.listening = self.sink.enabled = False
        if self._ticker:
            self._ticker.cancel()
            self._ticker = None
        if self._reply:
            self._reply.cancel()
        self._detectors.clear()
        self._answered_at.clear()
        self.history.clear()

    async def close(self) -> None:
        self._closed = True
        self.stop_listening()
        self.player.stop()
        if self._alone:
            self._alone.cancel()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.voice.disconnect(force=True)

    def _spawn(self, work) -> asyncio.Task:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._finished)
        return task

    def _finished(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (error := task.exception()):
            log.error("Unexpected error", exc_info=error)

    def notify(self, message: str) -> None:
        """Tell the text channel, but not the same thing twice a minute."""
        now = time.monotonic()
        if now - self._reported.get(message, -60) < 60:
            return
        self._reported = {m: t for m, t in self._reported.items() if now - t < 60} | {message: now}
        self._spawn(self._try_send(message))

    async def _try_send(self, message: str) -> None:
        try:
            await self._send(message)
        except discord.HTTPException as e:
            log.warning("Could not post in the text channel (%s): %s", e, message)

    def people(self) -> list[discord.Member]:
        return [m for m in self.voice.channel.members if not m.bot]

    def people_changed(self) -> None:
        """Somebody joined or left: leave an empty channel after a minute."""
        present = {m.id for m in self.people()}
        for gone in self._detectors.keys() - present:
            del self._detectors[gone]
            self.sink.forget(gone)
        if present:
            if self._alone:
                self._alone.cancel()
                self._alone = None
        elif not self._alone and not self._closed:
            self._alone = self._loop.call_later(ALONE_SECONDS, lambda: asyncio.create_task(self._on_alone()))

    # -- sound out ---------------------------------------------------------------------------------

    def _wake(self) -> None:
        """Make sure discord.py is pulling audio from the mixer. It stops whenever the mixer runs dry."""
        if self._closed or not self.mixer.has_audio or not self.voice.is_connected():
            return
        try:
            self.voice.play(self.mixer, after=self._player_stopped)
        except discord.ClientException:
            # Already playing, or just about to stop; in that case has_audio is still true shortly after.
            self._loop.call_later(0.05, self._wake_if_stopped)

    def _wake_if_stopped(self) -> None:
        if not self.voice.is_playing():
            self._wake()

    def _player_stopped(self, error: Exception | None) -> None:
        if error:
            log.error("Playback stopped", exc_info=error)
        self._loop.call_soon_threadsafe(self._wake)

    def _track_ended(self, track) -> None:
        self.player.track_ended(track)

    # -- sound in ----------------------------------------------------------------------------------

    def _receive(self) -> None:
        self.voice.listen(self.sink, after=self._receiver_stopped)

    def _receiver_stopped(self, error: Exception | None) -> None:
        def restart():
            if not self._closed and self.voice.is_connected() and not self.voice.is_listening():
                log.warning("Voice receiving stopped (%s); starting it again", error)
                self._receive()

        self._loop.call_soon_threadsafe(restart)

    def _audio_received(self, user_id: int, pcm: bytes) -> None:
        """Called on the receive thread."""
        self._loop.call_soon_threadsafe(self._heard, user_id, pcm, time.monotonic())

    def _heard(self, user_id: int, pcm: bytes, now: float) -> None:
        if not self.listening:
            return
        detector = self._detectors.get(user_id)
        if detector is None:
            member = self.voice.guild.get_member(user_id)
            if member is not None and member.bot:
                return
            v = self._settings.voice
            detector = self._detectors[user_id] = TurnDetector(
                v.vad_aggressiveness, v.silence_threshold_ms, v.max_utterance_seconds
            )
        if detector.feed(pcm, now) and self._audible and user_id == self._reply_to:
            log.debug("Interrupted by %s", user_id)
            self._reply.cancel()

    async def _watch_turns(self) -> None:
        while True:
            now = time.monotonic()
            for user_id, detector in list(self._detectors.items()):
                last_voice = detector.last_voice
                if audio := detector.poll(now):
                    self._unheard[user_id] = self._unheard.get(user_id, 0) + 1
                    self._spawn(self._turn(user_id, audio, last_voice))
            await asyncio.sleep(0.03)

    async def _turn(self, user_id: int, audio: bytes, spoken_at: float) -> None:
        ended = time.monotonic()
        try:
            async with self._recognising:  # one at a time, so the history keeps its order
                text = await self._engines.asr.transcribe(audio)
        except BackendError as e:
            self.notify(f"I can't hear you: {e}")
            return
        finally:
            self._unheard[user_id] -= 1
        if not text or not self.listening:
            return
        member = self.voice.guild.get_member(user_id)
        name = member.display_name if member else "Someone"
        log.debug("%s: %s", name, text)
        self.history.heard(name, text)
        if self._is_for_me(user_id, text):
            timing = Timing(ended - spoken_at, time.monotonic() - ended, 0, 0)
            self._reply_to = user_id
            self._audible = False
            self._reply = self._spawn(self._answer(user_id, timing, self._reply))

    def _is_for_me(self, user_id: int, text: str) -> bool:
        mode = self._settings.voice.reply_when
        if mode == "always" or (mode == "auto" and len(self.people()) <= 1):
            return True
        if user_id == self._reply_to and self._reply and not self._reply.done():
            return True
        if time.monotonic() - self._answered_at.get(user_id, -FOLLOW_UP_SECONDS) < FOLLOW_UP_SECONDS:
            return True
        return mentions(text, self._settings.voice.wake_words)

    # -- answering ---------------------------------------------------------------------------------

    @property
    def persona(self) -> str:
        return PERSONALITIES.get(self.personality, self._settings.llm.system_prompt)

    async def _answer(self, user_id: int, timing: Timing, previous: asyncio.Task | None) -> None:
        if previous and not previous.done():
            previous.cancel()
            await asyncio.wait([previous])
        line = self.history.begin_reply()
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        said: list[tuple[str, int]] = []  # each sentence and where it starts in the mixer's speech
        completed = False
        try:
            async with asyncio.TaskGroup() as work:
                work.create_task(self._think(sentences))
                work.create_task(self._speak(user_id, sentences, said, timing))
            while self.mixer.speaking and self.voice.is_connected():
                await asyncio.sleep(0.02)
            completed = True
        except* BackendError as group:
            self.notify(f"I can't answer: {group.exceptions[0]}")
        finally:
            heard = [text for text, start in said if start < self.mixer.speech_played]
            line.text = " ".join(heard) + ("" if completed or not heard else " (interrupted)")
            self.mixer.hush()
            self.mixer.hold = False
            if asyncio.current_task() is self._reply:
                self._audible = False
            self._answered_at[user_id] = time.monotonic()

    async def _think(self, sentences: asyncio.Queue) -> None:
        splitter = SentenceSplitter()
        calls: list[ToolCall] = []
        spoke = False
        messages = self.history.messages(self.persona, music_situation(self.player))
        async for part in self._engines.llm.stream(messages, TOOLS):
            if isinstance(part, ToolCall):
                calls.append(part)
                continue
            for sentence in splitter.feed(part):
                spoke = True
                sentences.put_nowait(sentence)
        for sentence in splitter.finish():
            spoke = True
            sentences.put_nowait(sentence)
        for call in calls:
            ok, message = await self.run_tool(call)
            if not ok or not spoke:
                sentences.put_nowait(message)
        sentences.put_nowait(None)

    async def _speak(
        self, user_id: int, sentences: asyncio.Queue, said: list[tuple[str, int]], timing: Timing
    ) -> None:
        engine = self._engines.tts
        started = time.monotonic()
        while (sentence := await sentences.get()) is not None:
            asked = time.monotonic()
            resampler = SpeechResampler(engine.rate)
            start = None
            async for chunk in engine.synthesise(sentence):
                pcm = resampler.feed(chunk)
                if not said:
                    timing.thought = asked - started
                    timing.voiced = time.monotonic() - asked
                    await self._wait_for_floor(user_id)
                    self.last_timing = timing
                    self._audible = self.mixer.hold = True
                    log.info("Answered in %s", timing)
                if start is None:
                    start = self.mixer.speech_queued
                    said.append((sentence, start))
                self.mixer.say(pcm)
                self._wake()
            self.mixer.say(resampler.feed(b"", last=True))
            self.mixer.end_sentence()
            self._wake()

    async def _wait_for_floor(self, user_id: int) -> None:
        """Do not start talking while the person has gone on talking; a new answer will replace this one."""
        while (d := self._detectors.get(user_id)) and (d.talking or self._unheard.get(user_id)):
            await asyncio.sleep(0.02)

    async def run_tool(self, call: ToolCall) -> tuple[bool, str]:
        """Do what the language model asked for. Returns whether it worked and what to say about it."""
        log.debug("Tool: %s %s", call.name, call.arguments)
        player = self.player
        match call.name:
            case "play_music":
                try:
                    song = await find(str(call.arguments.get("query") or ""))
                    song.requester = "voice"
                    place = player.add(song)
                except MusicError as e:
                    return False, str(e)
                return True, f"Playing {song.title}." if place == 0 else f"Added {song.title} to the queue."
            case "skip_song":
                return (True, "Skipped.") if player.skip() else (False, "Nothing is playing.")
            case "pause_music":
                return (True, "Paused.") if player.pause() else (False, "Nothing is playing.")
            case "resume_music":
                return (True, "Here we go.") if player.resume() else (False, "Nothing is paused.")
            case "stop_music":
                return (True, "Stopped.") if player.stop() else (False, "Nothing is playing.")
            case "set_volume":
                try:
                    percent = float(call.arguments["percent"])
                except (KeyError, TypeError, ValueError):
                    return False, "How loud, from zero to one hundred?"
                return True, f"Volume {player.set_volume(percent)} percent."
        return False, f"I don't know how to do {call.name.replace('_', ' ')}."

    async def recap(self) -> str:
        request = (
            "Summarise this voice chat in two or three sentences, naming who said what:\n\n"
            + self.history.transcript()
        )
        return await self._engines.llm.complete([{"role": "user", "content": request}], max_tokens=300)
