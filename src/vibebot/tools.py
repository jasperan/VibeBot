"""What the language model can do besides talking: run the music."""

import asyncio
import logging
from collections.abc import Callable, Coroutine

from vibebot.conversation import Action
from vibebot.llm import ToolCall
from vibebot.music import MusicError, Player

log = logging.getLogger(__name__)

VOLUME_STEP = 15
LOOKUP_PATIENCE = 1.5  # a YouTube search takes seconds; after this long, say that it is under way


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
    # Small models get "a bit quieter" wrong when they have to work out a number.
    _tool("music_quieter", "Turn the music down."),
    _tool("music_louder", "Turn the music up."),
    _tool(
        "set_volume",
        "Set the music to an exact volume. Only when a number was said.",
        percent={"type": "number", "description": "0 to 100"},
    ),
]


def music_situation(player: Player) -> str:
    """What the language model knows about the music, for "what song is this?" and "a bit louder"."""
    manners = (
        "When the last line asks for a song, or to skip, pause, stop or change the volume, call the matching "
        "tool, with nothing else. Otherwise leave the music alone and do not offer any."
    )
    if player.current is None:
        return f"No music is playing. The volume is {player.volume} percent. {manners}"
    state = "Paused" if player.paused else "Now playing"
    return (
        f"{state}: {player.current.title}, at volume {player.volume} percent, "
        f"with {len(player.queue)} more in the queue. {manners}"
    )


class MusicTools:
    def __init__(
        self,
        player: Player,
        spawn: Callable[[Coroutine], asyncio.Task],
        notify: Callable[[str], None],
    ):
        self._player = player
        self._spawn = spawn
        self._notify = notify

    async def run(self, action: Action) -> None:
        """Do it and set the result, which is something the bot can say."""
        log.debug("Tool: %s %s", action.call.name, action.call.arguments)
        if action.call.name != "play_music":
            action.ok, action.result = self._control(action.call)
            return
        action.result = "Looking for it."
        # A task of its own: whoever talks next replaces the answer, but still wants the song.
        lookup = self._spawn(self._play(action))
        await asyncio.wait([lookup], timeout=LOOKUP_PATIENCE)

    async def _play(self, action: Action) -> None:
        try:
            song = await self._player.find(str(action.call.arguments.get("query") or ""))
            song.requester = "voice"
            place = self._player.add(song)
        except MusicError as e:
            if action.result:  # already said to be looking, or about to be
                self._notify(str(e))
            action.ok, action.result = False, str(e)
        else:
            action.result = f"Playing {song.title}." if place == 0 else f"Added {song.title} to the queue."

    def _control(self, call: ToolCall) -> tuple[bool, str]:
        player = self._player
        match call.name:
            case "skip_song":
                return (True, "Skipped.") if player.skip() else (False, "Nothing is playing.")
            case "pause_music":
                return (True, "Paused.") if player.pause() else (False, "Nothing is playing.")
            case "resume_music":
                return (True, "Here we go.") if player.resume() else (False, "Nothing is paused.")
            case "stop_music":
                return (True, "Stopped.") if player.stop() else (False, "Nothing is playing.")
            case "music_quieter" | "music_louder":
                step = -VOLUME_STEP if call.name == "music_quieter" else VOLUME_STEP
                return True, f"Volume {player.set_volume(player.volume + step)} percent."
            case "set_volume":
                try:
                    percent = float(call.arguments["percent"])
                except (KeyError, TypeError, ValueError):
                    return False, "How loud, from zero to one hundred?"
                return True, f"Volume {player.set_volume(percent)} percent."
        return False, f"I don't know how to do {call.name.replace('_', ' ')}."
