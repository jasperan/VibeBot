"""How reliably does a model control the music? Asks for things in mid-conversation and counts right reactions.

    uv run python scripts/tool_calls.py qwen3.5:4b qwen3.5:9b

Uses the llm section of config.yaml, with the model names given here.
"""

import argparse
import asyncio
import statistics
import time
from types import SimpleNamespace

from vibebot import config
from vibebot.conversation import Action, History
from vibebot.llm import ChatModel, ToolCall
from vibebot.tools import TOOLS, music_situation

EXPECTED = {
    "Play some Miles Davis": "play_music",
    "Can you put on something relaxing?": "play_music",
    "Hey VibeBot, play Bohemian Rhapsody": "play_music",
    "Turn it down a bit": "music_quieter",
    "Okay, stop. Just turn the music down a little.": "music_quieter",
    "This is too quiet": "music_louder",
    "Set the volume to thirty": "set_volume",
    "Skip this one": "skip_song",
    "Pause that for a second": "pause_music",
    "Stop the music please": "stop_music",
    "What song is this?": None,
    "Do you like music?": None,
    "How far away is the moon?": None,
    "And how long does light take to get here from there?": None,
    "Who sings Hey Jude?": None,
    "Tell me a joke": None,
    "Tell us a long story about a haunted lighthouse.": None,
    "I had a long day at work": None,
    "What should we have for dinner?": None,
    "Thanks, that's all for now": None,
}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    settings = config.load(args.config).llm
    if args.temperature is not None:
        settings.temperature = args.temperature
    song = SimpleNamespace(title="Take Five")
    situation = music_situation(SimpleNamespace(current=song, volume=50, paused=False, queue=[1, 2]))

    for name in args.models:
        settings.model = name
        model = ChatModel(settings)
        await model.warm_up()
        right, wrong, waits = 0, [], []
        for request, expected in list(EXPECTED.items()) * args.rounds:
            history = History(10)
            history.heard("Ana", "Hey VibeBot, are you there?")
            history.begin_reply().text = "Yes, I'm here."
            history.heard("Ben", "Hey VibeBot, put on some slow jazz.")
            line = history.begin_reply()
            line.text = "Playing Take Five."
            line.actions.append(Action(ToolCall("play_music", {"query": "slow jazz"}), line.text))
            history.heard("Ana", "Oh, I like this one. Did you see Ben's new car?")
            history.heard("Ana", request)
            started, first, called = time.monotonic(), None, None
            async for part in model.stream(history.messages(settings.system_prompt, situation), TOOLS):
                first = first or time.monotonic() - started
                if isinstance(part, ToolCall) and called is None:
                    called = part.name
            waits.append(first or 0)
            right += called == expected
            if called != expected:
                wrong.append(f"{request!r} -> {called or 'only talked'}")
        total = right + len(wrong)
        print(f"{name}: {right}/{total} right, first token after {statistics.median(waits):.2f} s (median)")
        for line in sorted(set(wrong)):
            print("   ", line)
        await model.close()


asyncio.run(main())
