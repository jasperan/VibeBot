"""One voice call: hears people, decides when to answer, talks and plays music."""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import discord

from vibebot import asr, llm, tts
from vibebot.config import Settings
from vibebot.conversation import (
    PERSONALITIES,
    Action,
    History,
    Line,
    SentenceSplitter,
    clauses,
    mentions,
)
from vibebot.errors import BackendError
from vibebot.llm import ToolCall
from vibebot.mixer import Mixer, SpeechResampler, error_tone
from vibebot.music import Player
from vibebot.receive import SpeechSink, VoiceClient
from vibebot.services import Services
from vibebot.tools import TOOLS, MusicTools, music_situation
from vibebot.turns import TurnDetector

log = logging.getLogger(__name__)

FOLLOW_UP_SECONDS = 10  # after an answer, the same person can go on without saying the name again
ALONE_SECONDS = 60
HURRY_SECONDS = 1.5
MAX_BACKLOG = 4  # sentences waiting for speech recognition; more than that and answers come too late


@dataclass
class Turn:
    """Something somebody said, not recognised yet."""

    user_id: int
    audio: bytes
    spoken_at: float  # when their voice stopped
    ended_at: float  # when it was clear that they had finished


@dataclass
class Timing:
    """Seconds from the end of somebody's sentence to the bot's first sound, and where they went."""

    waited: float  # making sure they had finished
    recognised: float
    thought: float = 0
    voiced: float = 0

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
        on_alone: Callable[[], None],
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
        self.player = Player(self.mixer, settings.music, self._wake, self.notify)
        self._tools = MusicTools(self.player, self._spawn, self.notify)

        self.listening = False
        self.sink = SpeechSink(self._audio_received)
        self._detectors: dict[int, TurnDetector] = {}
        self._turns: list[Turn] = []
        self._turn_waiting = asyncio.Event()
        self._recognising: int | None = None  # whose sentence is at the recogniser
        self._workers: list[asyncio.Task] = []
        self._informed: set[int] = set()  # people who have been told that the bot is listening

        self.history = self._new_history()
        self.personality = "default"
        self.last_timing: Timing | None = None
        self._reply: asyncio.Task | None = None
        self._reply_to: int | None = None
        self._audible = False
        self._answered_at = 0.0
        self._alone: asyncio.TimerHandle | None = None
        self._reported: dict[str, float] = {}

        self._receive()

    def _new_history(self) -> History:
        return History(self._settings.voice.context_window, self._settings.voice.language)

    # -- life cycle --------------------------------------------------------------------------------

    async def listen(self) -> None:
        """Load the models and start listening. Raises BackendError when something is not available."""
        await self._services.start()
        await self._engines.warm_up()
        if self._closed:
            raise BackendError("I was sent away before I was ready")
        if self.listening:
            return
        self._informed = {member.id for member in self.people()}
        self.listening = self.sink.enabled = True
        self._workers = [self._spawn(self._watch_turns()), self._spawn(self._recognise_turns())]

    def stop_listening(self) -> None:
        """Stop hearing anything and forget the conversation."""
        self.listening = self.sink.enabled = False
        for worker in self._workers:
            worker.cancel()
        self._workers = []
        if self._reply:
            self._reply.cancel()
        self._detectors.clear()
        self._turns.clear()
        self._recognising = self._reply_to = None
        self.history = self._new_history()

    async def close(self) -> None:
        self._closed = True
        self.stop_listening()
        self.player.close()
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
        self._reported = {m: t for m, t in self._reported.items() if now - t < 60}
        if message not in self._reported:
            self._reported[message] = now
            self._spawn(self._try_send(message))

    async def _try_send(self, message: str) -> None:
        try:
            await self._send(message)
        except discord.HTTPException as e:
            log.warning("Could not post in the text channel (%s): %s", e, message)

    # -- people ------------------------------------------------------------------------------------

    def people(self) -> list[discord.Member]:
        return [m for m in self.voice.channel.members if not m.bot]

    def people_changed(self) -> None:
        """Somebody joined or left. Tell newcomers that they are heard; leave an empty channel after a minute."""
        present = {m.id: m for m in self.people()}
        for gone in self._detectors.keys() - present.keys():
            del self._detectors[gone]
            self.sink.forget(gone)
        if self.listening:
            for new in present.keys() - self._informed:
                self._informed.add(new)
                self.notify(
                    f"{present[new].mention}, I am listening in this call: what you say is turned into text to "
                    "answer it, and not saved."
                )
        if present:
            if self._alone:
                self._alone.cancel()
                self._alone = None
        elif not self._alone and not self._closed:
            self._alone = self._loop.call_later(ALONE_SECONDS, self._on_alone)

    def moved(self) -> None:
        """Another channel means other people, who have not asked for this and should not get a recap."""
        if self.listening:
            self.stop_listening()
            self.notify(
                f"I am in {self.voice.channel.mention} now and have stopped listening. Use /listen there."
            )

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

        # Later, because the threads of the old receiver stop whatever is listening as they end
        self._loop.call_soon_threadsafe(self._loop.call_later, 0.5, restart)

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
            # Be quiet at once, but only pause: a cough is not worth losing the answer for. Words will
            # replace it, and if there are none _watch_turns goes on with it.
            self.mixer.speech_paused = True

    def _has_the_floor(self, user_id: int | None) -> bool:
        """This person is talking, or has said something that is not recognised yet."""
        detector = self._detectors.get(user_id)
        return (
            (detector is not None and detector.talking)
            or self._recognising == user_id
            or any(turn.user_id == user_id for turn in self._turns)
        )

    async def _watch_turns(self) -> None:
        while True:
            now = time.monotonic()
            for user_id, detector in list(self._detectors.items()):
                last_voice = detector.last_voice
                if audio := detector.poll(now):
                    self._add_turn(Turn(user_id, audio, last_voice, now))
            if self.mixer.speech_paused and not self._has_the_floor(self._reply_to):
                self.mixer.speech_paused = False
            await asyncio.sleep(0.03)

    def _add_turn(self, turn: Turn) -> None:
        self._turns.append(turn)
        if len(self._turns) > MAX_BACKLOG:
            chatter = [t for t in self._turns if t.user_id != self._reply_to]
            self._turns.remove((chatter or self._turns)[0])
            log.warning("Speech recognition cannot keep up; skipped a sentence")
        self._turn_waiting.set()

    async def _recognise_turns(self) -> None:
        """One sentence at a time; the person the bot is talking with comes first."""
        while True:
            if not self._turns:
                self._turn_waiting.clear()
                await self._turn_waiting.wait()
            turn = next((t for t in self._turns if t.user_id == self._reply_to), self._turns[0])
            self._turns.remove(turn)
            self._recognising = turn.user_id
            try:
                text = await self._engines.asr.transcribe(turn.audio)
            except BackendError as e:
                self._complain(f"I can't hear you: {e}")
            except Exception:
                log.exception("Lost a sentence")  # without this loop the bot would be deaf
            else:
                if text:
                    self._said(turn, text)
            finally:
                self._recognising = None

    def _said(self, turn: Turn, text: str) -> None:
        member = self.voice.guild.get_member(turn.user_id)
        name = member.display_name if member else "Someone"
        log.debug("%s: %s", name, text)
        self.history.heard(name, text)
        if self._is_for_me(turn.user_id, text):
            timing = Timing(turn.ended_at - turn.spoken_at, time.monotonic() - turn.ended_at)
            self._reply_to = turn.user_id
            self._audible = False
            self._reply = self._spawn(self._answer(turn.user_id, timing, self._reply))

    def _is_for_me(self, user_id: int, text: str) -> bool:
        mode = self._settings.voice.reply_when
        if mode == "always" or (mode == "auto" and len(self.people()) <= 1):
            return True
        if user_id == self._reply_to and self._reply:
            if not self._reply.done() or time.monotonic() - self._answered_at < FOLLOW_UP_SECONDS:
                return True
        return mentions(text, self._settings.voice.wake_words)

    # -- answering ---------------------------------------------------------------------------------

    @property
    def persona(self) -> str:
        style = PERSONALITIES.get(self.personality)
        return " ".join(filter(None, (self._settings.llm.system_prompt, style)))

    def _complain(self, message: str) -> None:
        """People in a call are not looking at the text channel, so make a sound as well."""
        self.notify(message)
        self.mixer.say(error_tone())
        self._wake()

    async def _answer(self, user_id: int, timing: Timing, previous: asyncio.Task | None) -> None:
        if previous and not previous.done():
            previous.cancel()
            await asyncio.wait([previous])
        line = self.history.begin_reply()
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        said: list[tuple[str, int]] = []  # each piece and where it starts in the mixer's speech
        problems: list[str] = []
        completed = False
        try:
            async with asyncio.TaskGroup() as work:
                work.create_task(self._think(line, sentences, problems))
                work.create_task(self._speak(user_id, sentences, said, problems, timing))
            if not said and not problems:
                problems.append("the language model gave an empty answer")
            if problems:
                self._complain(f"I can't answer: {problems[0]}")
            while self.mixer.speaking and self.voice.is_connected():
                await asyncio.sleep(0.02)
            completed = not problems
        finally:
            heard = [text for text, start in said if start < self.mixer.speech_played]
            line.text = " ".join(heard) + ("" if completed or not heard else " (interrupted)")
            self.mixer.hush()
            self.mixer.hold = self.mixer.speech_paused = False
            if asyncio.current_task() is self._reply:
                self._audible = False
            self._answered_at = time.monotonic()

    async def _think(self, line: Line, sentences: asyncio.Queue, problems: list[str]) -> None:
        """Write the answer, sentence by sentence. What is complete before a failure is still said."""
        try:
            wrote, calls = await self._write(sentences, TOOLS)
            for call in calls:
                action = Action(call)
                line.actions.append(action)
                await self._tools.run(action)
            if line.actions and self._settings.voice.language == "en":
                # Saying the result as it is saves asking the model again
                for action in line.actions:
                    if not action.ok or not wrote:
                        sentences.put_nowait(action.result)
            elif line.actions and not (wrote and all(a.ok for a in line.actions)):
                await self._write(sentences, None)
        except BackendError as e:
            problems.append(str(e))
        finally:
            sentences.put_nowait(None)

    async def _write(self, sentences: asyncio.Queue, tools: list[dict] | None) -> tuple[bool, list[ToolCall]]:
        """Pass on what the model writes. Returns whether that was anything, and which tools it wants."""
        splitter = SentenceSplitter()
        calls: list[ToolCall] = []
        wrote = False
        messages = self.history.messages(self.persona, music_situation(self.player) if tools else "")
        async for part in self._engines.llm.stream(messages, tools):
            if isinstance(part, ToolCall):
                calls.append(part)
                continue
            for sentence in splitter.feed(part):
                wrote = True
                sentences.put_nowait(sentence)
        for sentence in splitter.finish():
            wrote = True
            sentences.put_nowait(sentence)
        return wrote, calls

    async def _speak(
        self,
        user_id: int,
        sentences: asyncio.Queue,
        said: list[tuple[str, int]],
        problems: list[str],
        timing: Timing,
    ) -> None:
        started = time.monotonic()
        while (sentence := await sentences.get()) is not None:
            if not said:
                timing.thought = time.monotonic() - started
            # The synthesiser finishes a whole piece before it makes a sound. Shorter pieces sound a little
            # less natural but come sooner, so use them when people would otherwise be waiting.
            hurry = self.mixer.seconds_ahead < HURRY_SECONDS
            try:
                for piece in clauses(sentence) if hurry else [sentence]:
                    await self._say(user_id, piece, said, timing)
            except BackendError as e:
                problems.append(str(e))
                return

    async def _say(self, user_id: int, text: str, said: list[tuple[str, int]], timing: Timing) -> None:
        engine = self._engines.tts
        resampler = SpeechResampler(engine.rate)
        asked, first = time.monotonic(), True
        async for chunk in engine.synthesise(text):
            pcm = resampler.feed(chunk)
            if not said:
                timing.voiced = time.monotonic() - asked
                # Do not start while they have gone on talking; a new answer will replace this one
                while self._has_the_floor(user_id):
                    await asyncio.sleep(0.02)
                self.last_timing = timing
                self._audible = self.mixer.hold = True
                log.info("Answered in %s", timing)
            if first:
                said.append((text, self.mixer.speech_queued))
                first = False
            self.mixer.say(pcm)
            self._wake()
        self.mixer.say(resampler.feed(b"", last=True))
        self.mixer.end_sentence()
        self._wake()

    async def recap(self) -> str:
        return await self._engines.llm.complete(
            self.history.recap_request(), max_tokens=self._settings.llm.token_budget(300)
        )
