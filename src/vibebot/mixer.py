"""One audio source per voice call that plays music and speech at the same time.

discord.py plays a single source per connection. Keeping both inside one source means the bot can talk
over a song (which is turned down meanwhile) and being interrupted only cuts off the speech.
"""

import logging
import queue
import threading
from collections.abc import Callable

import discord
import numpy as np
import soxr

log = logging.getLogger(__name__)

RATE = discord.opus.Encoder.SAMPLING_RATE
FRAME_BYTES = discord.opus.Encoder.FRAME_SIZE  # 20 ms, 48 kHz, stereo, int16
FRAME_SECONDS = discord.opus.Encoder.FRAME_LENGTH / 1000
SILENT_FRAME = bytes(FRAME_BYTES)
STALL_FRAMES = 20 * 50  # give up on a song after 20 seconds without audio
RAMP_FRAMES = 12  # a level change is spread over about a quarter of a second


class Track:
    """FFmpeg output, read ahead on its own thread so a slow network never stalls the player."""

    def __init__(self, url: str, *, options: str = "", start: bool = True):
        self._frames: queue.Queue[bytes | None] = queue.Queue(maxsize=250)
        self._closed = threading.Event()
        self.frames_played = 0
        self.stalled = False
        self._starved = 0  # frames in a row that did not come in time
        self._ended = False
        self._source = discord.FFmpegPCMAudio(
            url, before_options=options or None, options="-vn -loglevel error"
        )
        self._thread = threading.Thread(target=self._read_ahead, name="track-reader", daemon=True)
        if start:
            self._thread.start()

    def _read_ahead(self) -> None:
        try:
            while not self._closed.is_set() and (frame := self._source.read()):
                self._put(frame)
        finally:
            self._put(None)
            self._source.cleanup()

    def _put(self, frame: bytes | None) -> None:
        while not self._closed.is_set():
            try:
                return self._frames.put(frame, timeout=0.2)
            except queue.Full:
                continue

    def read(self) -> bytes | None:
        """The next frame, silence while buffering, or None at the end."""
        if self._ended:
            return None
        try:
            frame = self._frames.get_nowait()
        except queue.Empty:
            self._starved += 1
            self.stalled = self._ended = self._starved >= STALL_FRAMES
            return None if self._ended else SILENT_FRAME
        if frame is None:
            self._ended = True
            return None
        self._starved = 0
        self.frames_played += 1
        return frame

    @property
    def seconds_played(self) -> float:
        return self.frames_played * FRAME_SECONDS

    def close(self) -> None:
        self._closed.set()
        self._source.cleanup()  # ends FFmpeg, and with it a read that is waiting for data


class Mixer(discord.AudioSource):
    """`read` runs on discord.py's player thread; everything else is called from the event loop."""

    def __init__(self, volume: float, duck_to: float, on_track_end: Callable[[Track], None]):
        self._lock = threading.Lock()
        self._speech = bytearray()
        self._speech_queued = 0
        self._speech_played = 0
        self._track: Track | None = None
        self._on_track_end = on_track_end
        self._duck_to = duck_to
        self._gain = volume
        self.volume = volume
        self.paused = False
        self.speech_paused = False
        # A reply is in progress: keep the player alive and the music down between sentences
        self.hold = False

    # -- speech ------------------------------------------------------------------------------------

    def say(self, pcm: bytes) -> None:
        """Queue 48 kHz stereo speech."""
        with self._lock:
            self._speech.extend(pcm)
            self._speech_queued += len(pcm)

    def end_sentence(self) -> None:
        """Pad to a whole frame, so the last few milliseconds are not left waiting for more."""
        with self._lock:
            if rest := len(self._speech) % FRAME_BYTES:
                self._speech.extend(bytes(FRAME_BYTES - rest))
                self._speech_queued += FRAME_BYTES - rest

    def hush(self) -> None:
        """Drop everything not said yet."""
        with self._lock:
            self._speech_queued -= len(self._speech)
            self._speech.clear()

    @property
    def speech_queued(self) -> int:
        """Bytes of speech ever queued; with `speech_played` this tells which sentences were heard."""
        return self._speech_queued

    @property
    def speech_played(self) -> int:
        return self._speech_played

    @property
    def seconds_ahead(self) -> float:
        """How long the speech queued so far will last."""
        return len(self._speech) / FRAME_BYTES * FRAME_SECONDS

    @property
    def speaking(self) -> bool:
        return len(self._speech) >= FRAME_BYTES

    # -- music -------------------------------------------------------------------------------------

    @property
    def track(self) -> Track | None:
        return self._track

    def play(self, track: Track | None) -> None:
        """Replace the current track; None stops the music."""
        with self._lock:
            old, self._track = self._track, track
        if old is not None:
            old.close()

    # -- player ------------------------------------------------------------------------------------

    @property
    def has_audio(self) -> bool:
        return self.speaking or self.hold or (self._track is not None and not self.paused)

    def read(self) -> bytes:
        ended = None
        with self._lock:
            speech = None
            if self.speaking and not self.speech_paused:
                speech = bytes(self._speech[:FRAME_BYTES])
                del self._speech[:FRAME_BYTES]
                self._speech_played += FRAME_BYTES
            music = None
            if self._track is not None and not self.paused:
                music = self._track.read()
                if music is None:
                    ended, self._track = self._track, None
            if music is not None:
                music = self._levelled(music, ducked=speech is not None or self.hold)
        if ended is not None:
            ended.close()
            self._on_track_end(ended)

        if music is None:
            return speech or (SILENT_FRAME if self.hold or ended else b"")
        if speech is not None:
            music = music + np.frombuffer(speech, dtype=np.int16)
        return np.clip(music, -32768, 32767).astype(np.int16).tobytes()

    def _levelled(self, frame: bytes, ducked: bool) -> np.ndarray:
        target = self.volume * (self._duck_to if ducked else 1.0)
        step = max(self.volume, 0.05) / RAMP_FRAMES
        start = self._gain
        self._gain = min(target, start + step) if target > start else max(target, start - step)
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        if start == self._gain:
            return samples * start
        ramp = np.linspace(start, self._gain, len(samples) // 2, dtype=np.float32)
        return samples * np.repeat(ramp, 2)

    def is_opus(self) -> bool:
        return False


class SpeechResampler:
    """Mono int16 speech at any rate -> what Discord plays. One per sentence."""

    def __init__(self, rate: int):
        self._stream = soxr.ResampleStream(rate, RATE, 1, dtype="int16")
        self._odd = b""

    def feed(self, pcm: bytes, last: bool = False) -> bytes:
        pcm = self._odd + pcm
        cut = len(pcm) - len(pcm) % 2  # network chunks may split a sample
        self._odd = pcm[cut:]
        mono = self._stream.resample_chunk(np.frombuffer(pcm[:cut], dtype=np.int16), last=last)
        return np.repeat(mono, 2).tobytes()


def error_tone() -> bytes:
    """Two falling notes: something went wrong. Understood in any language, also when the voice is what failed."""
    seconds = np.arange(int(0.18 * RATE)) / RATE
    fade = np.minimum(1, np.minimum(seconds, seconds[::-1]) / 0.02)
    notes = [np.sin(2 * np.pi * pitch * seconds) * fade for pitch in (392, 294)]
    return np.repeat((np.concatenate(notes) * 5000).astype(np.int16), 2).tobytes()
