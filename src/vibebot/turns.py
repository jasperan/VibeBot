"""Decides when one speaker has started and finished talking.

Discord sends 20 ms packets only while somebody's microphone is open and nothing at all in between, so
"silence" is mostly the absence of packets. The end of a turn is therefore measured on the clock, not by
counting silent frames, and gaps inside a turn are filled back in so the recogniser hears the real rhythm.

Time is passed in by the caller, which keeps this free of threads and easy to test.
"""

from collections import deque

import webrtcvad

RATE = 16000
FRAME_MS = 20
FRAME_BYTES = RATE * 2 * FRAME_MS // 1000
PREROLL_MS = 300
MIN_SPEECH_MS = 200  # voiced audio needed before a noise counts as somebody talking


class TurnDetector:
    """Feed it one speaker's 16 kHz mono PCM; poll it for finished turns."""

    def __init__(self, aggressiveness: int, silence_ms: int, max_seconds: float):
        self._vad = webrtcvad.Vad(aggressiveness)
        self._silence = silence_ms / 1000
        self._max_bytes = int(max_seconds * RATE) * 2
        self._preroll: deque[bytes] = deque(maxlen=PREROLL_MS // FRAME_MS)
        self._partial = bytearray()
        self._last_packet = 0.0
        self._reset()

    def _reset(self) -> None:
        self._turn: bytearray | None = None
        self._voiced_ms = 0
        self._last_voice = 0.0

    @property
    def last_voice(self) -> float:
        return self._last_voice

    @property
    def talking(self) -> bool:
        """True from the moment speech is certain until the turn ends."""
        return self._turn is not None and self._voiced_ms >= MIN_SPEECH_MS

    def feed(self, pcm: bytes, now: float) -> bool:
        """Add audio that arrived at `now`. Returns True once per turn, when speech becomes certain."""
        gap = now - self._last_packet
        self._last_packet = now
        if gap > 0.1:
            self._partial.clear()
            self._preroll.clear()
            if self._turn is not None:
                self._turn.extend(bytes(FRAME_BYTES * int(min(gap, self._silence) * 1000 / FRAME_MS)))

        was_talking = self.talking
        self._partial.extend(pcm)
        while len(self._partial) >= FRAME_BYTES:
            frame = bytes(self._partial[:FRAME_BYTES])
            del self._partial[:FRAME_BYTES]
            self._add(frame, now)
        return self.talking and not was_talking

    def _add(self, frame: bytes, now: float) -> None:
        voiced = self._vad.is_speech(frame, RATE)
        if self._turn is None:
            if not voiced:
                self._preroll.append(frame)
                return
            self._turn = bytearray(b"".join(self._preroll))
            self._preroll.clear()
        self._turn.extend(frame)
        if voiced:
            self._voiced_ms += FRAME_MS
            self._last_voice = now

    def poll(self, now: float) -> bytes | None:
        """The finished turn's audio, once the speaker has been quiet for long enough."""
        if self._turn is None:
            return None
        if now - self._last_voice < self._silence and len(self._turn) < self._max_bytes:
            return None
        audio = bytes(self._turn) if self.talking else None
        self._reset()
        return audio
