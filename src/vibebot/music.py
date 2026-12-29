"""Finding songs on YouTube and playing them one after another."""

import asyncio
import logging
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from vibebot.config import MusicSettings
from vibebot.mixer import Mixer, Track

log = logging.getLogger(__name__)
_ytdlp_log = log.getChild("ytdlp")
_ytdlp_log.setLevel(logging.CRITICAL)  # what matters comes back as an exception

# Reconnect when the connection drops, and treat ten seconds without data (in microseconds) as dropped.
FFMPEG_NETWORK = "-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5 -rw_timeout 10000000"
STREAM_URL_LIFETIME = 2 * 3600  # YouTube's direct links expire after about six hours
SEARCH_TIMEOUT = 45

ALLOWED_HOSTS = frozenset(
    {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
)
_URL = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:)?//")
_BARE_LINK = re.compile(rf"^(?:{'|'.join(map(re.escape, ALLOWED_HOSTS))})/", re.IGNORECASE)


class MusicError(Exception):
    """Shown to whoever asked for the song."""


@dataclass
class Song:
    title: str
    page_url: str
    stream_url: str
    duration: int = 0
    requester: str = ""
    found_at: float = field(default_factory=time.monotonic)


def search_query(query: str) -> str:
    """What yt-dlp may look up for a query typed by a member or produced by the language model.

    Anything shaped like a URL has to be on YouTube, so nobody can make the bot fetch addresses on its own
    network; everything else is a search phrase.
    """
    query = query.strip()
    if not query:
        raise MusicError("Tell me what to play.")
    if _BARE_LINK.match(query):
        query = f"https://{query}"
    if _URL.match(query):
        parts = urlsplit(query)
        if parts.scheme not in ("http", "https") or (parts.hostname or "").lower() not in ALLOWED_HOSTS:
            raise MusicError("I can only play links from YouTube.")
        return query
    return f"ytsearch1:{query}"


def _extract(query: str, cookies_file: str) -> Song | None:
    import yt_dlp  # slow import, and only needed for music

    options = {
        "format": "bestaudio/best",
        "allowed_extractors": ["youtube.*"],
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 15,
        "logger": _ytdlp_log,
    }
    if cookies_file:
        options["cookiefile"] = cookies_file
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(query, download=False)
    if info and "entries" in info:
        info = next((entry for entry in info["entries"] if entry), None)
    if not info:
        return None
    return Song(
        title=info.get("title") or "Unknown title",
        page_url=info.get("webpage_url") or "",
        stream_url=info["url"],
        duration=int(info.get("duration") or 0),
    )


async def find(query: str, cookies_file: str = "") -> Song:
    query = search_query(query)
    try:
        song = await asyncio.wait_for(asyncio.to_thread(_extract, query, cookies_file), SEARCH_TIMEOUT)
    except TimeoutError:
        raise MusicError("YouTube took too long to answer.") from None
    except Exception as e:
        log.warning("YouTube lookup failed: %s", e)
        raise MusicError(f"YouTube refused: {_short(e)}") from None
    if song is None:
        raise MusicError("I couldn't find that song.")
    return song


def _short(error: Exception) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).removeprefix("ERROR: ")
    text = re.sub(r"^\[[^\]]+\] \S+: ", "", text)
    return text.split("\n")[0].split(". ")[0][:200]


class Player:
    """The song queue of one server."""

    def __init__(
        self,
        mixer: Mixer,
        settings: MusicSettings,
        wake: Callable[[], None],
        notify: Callable[[str], None],
    ):
        self._mixer = mixer
        self._settings = settings
        self._wake = wake
        self._notify = notify
        self._loop = asyncio.get_running_loop()
        self._track: Track | None = None
        self._starting: asyncio.Task | None = None
        self.queue: deque[Song] = deque()
        self.current: Song | None = None
        self._closed = False

    @property
    def paused(self) -> bool:
        return self.current is not None and self._mixer.paused

    @property
    def position(self) -> int:
        return int(self._track.seconds_played) if self._track else 0

    @property
    def volume(self) -> int:
        return round(self._mixer.volume * 100)

    async def find(self, query: str) -> Song:
        return await find(query, self._settings.cookies_file)

    def add(self, song: Song) -> int:
        """Play now if nothing is playing (returns 0), otherwise queue it (returns its place)."""
        if self._closed:
            raise MusicError("I have left the voice channel.")
        if self.current is None:
            self._start(song)
            return 0
        if len(self.queue) >= self._settings.max_queue_size:
            raise MusicError(f"The queue is full ({self._settings.max_queue_size} songs).")
        self.queue.append(song)
        return len(self.queue)

    def skip(self) -> Song | None:
        """Stop the current song and start the next. Returns the one skipped."""
        skipped = self.current
        if skipped is not None:
            self._next()
        return skipped

    def stop(self) -> bool:
        was_playing = self.current is not None
        self.queue.clear()
        self._next()
        return was_playing

    def close(self) -> None:
        self._closed = True
        self.stop()

    def pause(self) -> bool:
        if self.current is None or self._mixer.paused:
            return False
        self._mixer.paused = True
        return True

    def resume(self) -> bool:
        if not self.paused:
            return False
        self._mixer.paused = False
        self._wake()
        return True

    def set_volume(self, percent: float) -> int:
        self._mixer.volume = max(0.0, min(100.0, percent)) / 100
        return self.volume

    def _next(self) -> None:
        if self._starting:
            self._starting.cancel()
            self._starting = None
        self._mixer.play(None)
        self._track = None
        self.current = None
        if self.queue:
            self._start(self.queue.popleft())

    def _start(self, song: Song) -> None:
        self.current = song
        self._mixer.paused = False
        self._starting = asyncio.create_task(self._open(song))

    async def _open(self, song: Song) -> None:
        try:
            if time.monotonic() - song.found_at > STREAM_URL_LIFETIME and song.page_url:
                song.stream_url = (await self.find(song.page_url)).stream_url
                song.found_at = time.monotonic()
            self._track = Track(song.stream_url, options=FFMPEG_NETWORK)
        except Exception as e:
            log.warning("Could not start %s: %s", song.title, e)
            self._notify(f"Couldn't play **{song.title}**: {e}")
            self._starting = None
            self._next()
            return
        self._starting = None
        self._mixer.play(self._track)
        self._wake()

    def track_ended(self, track: Track) -> None:
        """Mixer callback, on the player thread."""
        self._loop.call_soon_threadsafe(self._ended, track)

    def _ended(self, track: Track) -> None:
        if track is not self._track:
            return  # skipped in the meantime
        if track.frames_played == 0 and self.current:
            self._notify(f"Couldn't play **{self.current.title}**: YouTube sent no audio.")
        elif self.current and track.seconds_played < self.current.duration - 15:
            self._notify(f"**{self.current.title}** stopped halfway: YouTube sent no more audio.")
        self._next()
