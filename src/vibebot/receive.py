"""Getting people's voices out of a Discord call.

discord.py only sends audio. discord-ext-voice-recv adds receiving, but stops at the transport encryption,
and since March 2026 every call is also end-to-end encrypted (DAVE). The sink here takes the still
encrypted Opus frames, opens them with the DAVE session discord.py already keeps for sending, and decodes
them, one decoder per speaker. A frame that cannot be opened costs 20 ms of silence, never the call.
"""

import logging
from collections.abc import Callable

import davey
import discord
import numpy as np
import soxr
from discord.ext import voice_recv

from vibebot.turns import RATE

log = logging.getLogger(__name__)

SILENCE = b"\xf8\xff\xfe"  # Opus frame Discord sends when a microphone closes; never encrypted


class VoiceClient(voice_recv.VoiceRecvClient):
    """VoiceRecvClient that survives someone leaving the channel while nothing is being received."""

    def _remove_ssrc(self, *, user_id: int) -> None:
        if self._reader:
            super()._remove_ssrc(user_id=user_id)
        elif ssrc := self._id_to_ssrc.pop(user_id, None):
            self._ssrc_to_id.pop(ssrc, None)


class _Speaker:
    """Opus decoder and 48 kHz stereo -> 16 kHz mono resampler for one person."""

    def __init__(self):
        self._decoder = discord.opus.Decoder()
        self._resampler = soxr.ResampleStream(discord.opus.Decoder.SAMPLING_RATE, RATE, 1, dtype="int16")

    def decode(self, opus: bytes | None) -> bytes:
        pcm = np.frombuffer(self._decoder.decode(opus, fec=False), dtype=np.int16)
        mono = pcm.reshape(-1, 2).mean(axis=1).astype(np.int16)
        return self._resampler.resample_chunk(mono).tobytes()


class SpeechSink(voice_recv.AudioSink):
    """Calls `on_audio(user_id, pcm16k)` for every frame, from the receive thread.

    While `enabled` is False frames are dropped without being decrypted.
    """

    def __init__(self, on_audio: Callable[[int, bytes], None]):
        super().__init__()
        self.enabled = False
        self._on_audio = on_audio
        self._speakers: dict[int, _Speaker] = {}
        self.decrypted = 0
        self.undecryptable = 0

    def wants_opus(self) -> bool:
        return True

    def write(self, user, data: voice_recv.VoiceData) -> None:
        # An exception here would end the receive thread for good.
        try:
            self._write(data)
        except Exception:
            log.exception("Dropped a voice frame")

    def _write(self, data: voice_recv.VoiceData) -> None:
        client = self.voice_client
        if not self.enabled or client is None:
            return
        packet = data.packet
        user_id = client._get_id_from_ssrc(packet.ssrc)
        if user_id is None or user_id == client.user.id:
            return

        opus = bytes(packet.decrypted_data or b"")
        if getattr(packet, "padding", False) and opus:
            opus = opus[: -opus[-1]]  # RFC 3550 5.1: the last byte counts the padding
        if opus and opus != SILENCE:
            opus = self._open(client._connection, user_id, opus)
        if opus == SILENCE:
            return  # the gap itself says more than 20 ms of zeros would

        speaker = self._speakers.get(user_id)
        if speaker is None:
            speaker = self._speakers[user_id] = _Speaker()
        try:
            pcm = speaker.decode(opus or None)  # None: let Opus conceal the lost frame
        except discord.opus.OpusError as e:
            log.debug("Undecodable Opus frame from %s: %s", user_id, e)
            del self._speakers[user_id]
            return
        self._on_audio(user_id, pcm)

    def _open(self, connection, user_id: int, frame: bytes) -> bytes:
        """Remove the end-to-end encryption. b"" when the frame cannot be opened."""
        session = connection.dave_session
        if session is None or not connection.dave_protocol_version:
            return frame
        try:
            opened = session.decrypt(user_id, davey.MediaType.audio, frame)
        except Exception as e:
            # Normal for a few frames around someone joining; a steady stream of them is not.
            self.undecryptable += 1
            if self.undecryptable in (1, 50, 500) or self.undecryptable % 5000 == 0:
                log.warning(
                    "Cannot decrypt voice from user %s (%d frames so far): %s", user_id, self.undecryptable, e
                )
            return b""
        self.decrypted += 1
        return bytes(opened)

    def forget(self, user_id: int) -> None:
        self._speakers.pop(user_id, None)

    def cleanup(self) -> None:
        self._speakers.clear()
