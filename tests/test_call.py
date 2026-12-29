"""Whole conversations: the real bot and the real discord.py against a local Discord server."""

import asyncio
import time

import numpy as np
import pytest
from aiohttp import web
from conftest import level, steady_level, until
from fake_discord import GUILD_ID, OTHER_VOICE_CHANNEL_ID, VOICE_CHANNEL_ID

from vibebot.asr import to_wav
from vibebot.errors import BackendError
from vibebot.llm import ToolCall
from vibebot.music import MusicError, Song

VOICE = 1000  # Hz, what ScriptedEngines speaks with
MUSIC = 300


def session(call):
    return call.client.sessions[GUILD_ID]


async def ask(call, member, speech, transcript, *answer):
    """Say something and wait until the bot has finished answering."""
    call.engines.transcripts.append(transcript)
    if answer:
        call.engines.answers.append(list(answer))
    count = len(call.engines.heard)
    started = time.monotonic()
    await member.speak(speech)
    await until(lambda: len(call.engines.heard) > count)
    await asyncio.sleep(0.1)
    if answer:
        await until(lambda: session(call)._reply.done())
        await asyncio.sleep(0.1)
    return call.heard_since(started)


async def test_a_question_is_heard_and_answered_through_the_encrypted_call(call, speech):
    [reply] = await call.ana.command("listen")
    assert "Listening in" in reply

    heard = await ask(call, call.ana, speech, "Are you there?", "Yes, I am. ", "How can I help?")

    # What the recogniser got is what Ana said: same length and the same loudness profile
    got = np.abs(np.frombuffer(call.engines.heard[0], dtype=np.int16).astype(float))
    said = np.abs(np.frombuffer(speech, dtype=np.int16)[::6].astype(float))
    assert len(got) == pytest.approx(len(said), rel=0.25)
    size = min(len(got), len(said)) // 800
    profiles = [np.array([x[i * 800 : (i + 1) * 800].mean() for i in range(size)]) for x in (got, said)]
    best = max(np.corrcoef(np.roll(profiles[0], shift), profiles[1])[0, 1] for shift in range(-8, 9))
    assert best > 0.9

    # Seven words at 0.1 s each, decrypted and decoded by Ana's side
    assert level(heard, VOICE) * len(heard) / 48000 == pytest.approx(0.7 * 8000 / 32768, rel=0.15)
    assert call.dave_failures == 0
    assert call.engines.prompts[0][-1] == {"role": "user", "content": "Ana: Are you there?"}
    assert session(call).history.transcript().endswith("VibeBot: Yes, I am. How can I help?")


async def test_people_who_join_later_are_heard_and_hear_the_bot(call, speech):
    call.client.settings.voice.reply_when = "always"
    await call.ana.command("listen")
    await ask(call, call.ana, speech, "One", "First answer.")
    ben = call.add_member("Ben")
    await ben.join()
    await asyncio.sleep(0.3)

    heard = await ask(call, ben, speech, "Two", "Second answer.")
    assert level(heard, VOICE) > 0.005
    assert await ask(call, call.ana, speech, "Three", "Third answer.") is not None

    assert session(call).history.transcript().splitlines()[2] == "Ben: Two"
    assert session(call).sink.undecryptable == 0
    assert call.dave_failures == 0


async def test_talking_over_the_bot_stops_it_and_it_remembers_what_it_got_to_say(call, speech):
    await call.ana.command("listen")
    call.engines.transcripts += ["Tell me a story", "Stop, what is two plus two?"]
    call.engines.answers += [["One two three. ", "word " * 100 + "end."], ["Four."]]
    await call.ana.speak(speech)
    await until(lambda: session(call).mixer.speech_played > 192_000 * 0.8)  # into the second sentence

    interrupted = time.monotonic()
    await call.ana.speak(speech)
    assert not session(call).mixer.speaking
    during = call.heard_since(interrupted)
    loud = np.nonzero(np.abs(during) > 1000)[0]
    assert loud.max() / 48000 < 0.8, "the bot kept talking"

    await until(lambda: "Four." in session(call).history.transcript())
    lines = session(call).history.transcript().splitlines()
    assert lines[1].startswith("VibeBot: One two three. word")
    assert lines[1].endswith("(interrupted)")
    assert lines[2:] == ["Ana: Stop, what is two plus two?", "VibeBot: Four."]


async def test_in_a_group_it_answers_when_named_and_then_keeps_up_with_that_person(call, speech):
    await call.ana.command("listen")
    ben = call.add_member("Ben")
    await ben.join()

    await ask(call, call.ana, speech, "Did you see the game last night?")
    await ask(call, ben, speech, "No, who won?")
    assert call.engines.prompts == []

    await ask(call, ben, speech, "Hey Vibe Bot, who won the game?", "I do not know.")
    await ask(call, ben, speech, "Then guess.", "The blue team.")
    await ask(call, call.ana, speech, "Told you so.")
    assert len(call.engines.prompts) == 2

    # Once it talks with Ana, Ben has to say the name again
    await ask(call, call.ana, speech, "VibeBot, really?", "Really.")
    await ask(call, ben, speech, "Ana, shall we go?")
    assert len(call.engines.prompts) == 3
    # It followed the conversation it was not part of
    assert call.engines.prompts[0][1]["content"] == (
        "Ana: Did you see the game last night?\nBen: No, who won?\nBen: Hey Vibe Bot, who won the game?"
    )


@pytest.fixture
async def song(call, monkeypatch):
    """`/play` finds a steady 300 Hz tone, served over HTTP like YouTube would."""
    tone = (10000 * np.sin(2 * np.pi * MUSIC * np.arange(48000 * 20) / 48000)).astype(np.int16)
    app = web.Application()

    async def serve(_):
        return web.Response(body=to_wav(tone.tobytes(), 48000), content_type="audio/wav")

    app.router.add_get("/song.wav", serve)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    url = f"http://127.0.0.1:{runner.addresses[0][1]}/song.wav"
    queries = []

    def extract(query, cookies_file):
        queries.append(query)
        name = query.removeprefix("ytsearch1:")
        return Song(name, "https://youtu.be/x", url if name != "broken" else url + ".missing", 20)

    monkeypatch.setattr("vibebot.music._extract", extract)
    yield queries
    await runner.cleanup()


async def test_music_plays_turns_down_while_the_bot_talks_and_comes_back(call, speech, song):
    assert await call.ana.command("play", query="My Song") == ["Playing **My Song** [0:20]"]
    await until(lambda: len(call.recording) > 192_000)
    full = steady_level(call.heard_since(time.monotonic() - 0.5), MUSIC)
    # Half volume, and FFmpeg spreads a mono file over two channels at -3 dB
    assert full == pytest.approx(0.5 * 0.5**0.5 * 10000 / 32768, rel=0.1)

    await call.ana.command("listen")
    call.engines.transcripts.append("Who sings this?")
    call.engines.answers.append([" ".join(["word"] * 15) + "."])
    await call.ana.speak(speech)
    await until(lambda: session(call).mixer.speech_played > 192_000)
    both = call.heard_since(time.monotonic() - 0.4)
    assert steady_level(both, VOICE) > 0.1
    assert steady_level(both, MUSIC) == pytest.approx(0.2 * full, rel=0.3)

    await until(lambda: session(call)._reply.done())
    await asyncio.sleep(0.9)
    after = call.heard_since(time.monotonic() - 0.4)
    assert steady_level(after, MUSIC) == pytest.approx(full, rel=0.1)


async def test_songs_can_be_asked_for_by_voice(call, speech, song):
    await call.ana.command("listen")
    await ask(call, call.ana, speech, "Play some jazz", ToolCall("play_music", {"query": "some jazz"}))
    assert song == ["ytsearch1:some jazz"]
    assert session(call).player.current.title == "some jazz"
    assert session(call).history.transcript().endswith("VibeBot: Playing some jazz.")

    await ask(call, call.ana, speech, "Louder", ToolCall("set_volume", {"percent": 80}))
    assert call.engines.prompts[-1][2:5] == [
        {"role": "assistant", "content": "", "tool_calls": [ToolCall("play_music", {"query": "some jazz"})]},
        {"role": "tool", "name": "play_music", "content": "Playing some jazz."},
        {"role": "assistant", "content": "Playing some jazz."},
    ]
    assert session(call).player.volume == 80
    await ask(call, call.ana, speech, "A bit less", ToolCall("music_quieter"))
    assert session(call).player.volume == 65
    await ask(call, call.ana, speech, "Enough", "Fine.", ToolCall("stop_music"))
    assert session(call).player.current is None


async def test_queue_pause_skip_and_a_song_that_will_not_play(call, song):
    await call.ana.command("play", query="first")
    assert await call.ana.command("play", query="broken") == ["Queued **broken** [0:20] (#1)"]
    assert await call.ana.command("play", query="third") == ["Queued **third** [0:20] (#2)"]
    assert (await call.ana.command("queue"))[0].splitlines() == [
        "**Now:** first",
        "1. broken [0:20]",
        "2. third [0:20]",
    ]
    await until(lambda: len(call.recording) > 96_000)

    await call.ana.command("pause")
    await asyncio.sleep(0.3)
    sent = len(call.recording)
    await asyncio.sleep(0.3)
    assert len(call.recording) == sent
    assert "paused" in (await call.ana.command("np"))[0]
    await call.ana.command("resume")
    await until(lambda: len(call.recording) > sent + 19_200)

    assert await call.ana.command("skip") == ["Skipped **first**."]
    await until(lambda: session(call).player.current.title == "third")
    await until(lambda: call.messages == ["Couldn't play **broken**: YouTube sent no audio."])
    assert await call.ana.command("stop") == ["Stopped, queue cleared."]
    assert await call.ana.command("skip") == ["Nothing is playing."]


async def test_a_full_queue_refuses_instead_of_dropping_songs(call, song, settings):
    settings.music.max_queue_size = 1
    await call.ana.command("play", query="a")
    await call.ana.command("play", query="b")
    assert await call.ana.command("play", query="c") == ["The queue is full (1 songs)."]
    assert [s.title for s in session(call).player.queue] == ["b"]


async def test_problems_with_the_models_are_reported_to_people(call, speech):
    call.engines.error = BackendError("the language model is not answering at http://x")
    [reply] = await call.ana.command("listen")
    assert reply == "I can't listen yet: the language model is not answering at http://x"
    assert not session(call).listening

    call.engines.error = None
    await call.ana.command("listen")
    call.engines.error = BackendError("out of memory")
    await ask(call, call.ana, speech, "Hello?", "never said")
    await ask(call, call.ana, speech, "Hello again?", "never said")
    assert call.messages == ["I can't answer: out of memory"]  # once, not for every sentence


async def test_only_people_in_the_channel_can_control_the_bot(call):
    ben = call.add_member("Ben")
    assert await ben.command("listen") == ["Join a voice channel first."]
    await call.ana.command("listen")
    await ben.join(OTHER_VOICE_CHANNEL_ID)
    for command in ("listen", "leave", "stop"):
        assert await ben.command(command) == [f"Join <#{VOICE_CHANNEL_ID}> to use that."]
    assert (await ben.command("play", query="x"))[0].startswith("I'm busy in")
    assert session(call).listening


async def test_nothing_is_heard_before_listen_or_after_stopping(call, speech):
    await call.ana.command("join")
    await call.ana.speak(speech)
    await call.ana.command("listen")
    [reply] = await call.ana.command("listen")
    assert reply == "Stopped listening. The conversation is forgotten."
    await call.ana.speak(speech)
    await asyncio.sleep(0.5)
    assert call.engines.heard == []


async def test_somebody_leaving_before_listen_does_not_break_the_call(call, speech):
    await call.ana.command("join")
    ben = call.add_member("Ben")
    await ben.join()
    await ben.speak(speech[:19200])
    await ben.leave()
    await asyncio.sleep(0.2)
    await call.ana.command("listen")
    await ask(call, call.ana, speech, "Still there?", "Yes.")
    assert session(call).history.transcript().endswith("VibeBot: Yes.")


async def test_it_leaves_an_empty_channel_but_not_if_somebody_returns(call, monkeypatch):
    monkeypatch.setattr("vibebot.session.ALONE_SECONDS", 0.5)
    await call.ana.command("join")
    await call.ana.leave()
    await asyncio.sleep(0.2)
    await call.ana.join()
    await asyncio.sleep(0.6)
    assert GUILD_ID in call.client.sessions
    await call.ana.leave()
    await until(lambda: GUILD_ID not in call.client.sessions)
    assert call.bot.channel_id is None


async def test_leaving_and_coming_back(call, speech):
    await call.ana.command("listen")
    assert await call.ana.command("leave") == ["Left."]
    assert call.client.sessions == {}
    await call.ana.command("listen")
    await ask(call, call.ana, speech, "Back again?", "Yes.")
    assert len(session(call).history) == 2


async def test_search_errors_reach_the_person_who_asked(call, monkeypatch):
    def refuse(query):
        raise MusicError("I couldn't find that song.")

    monkeypatch.setattr("vibebot.music.search_query", refuse)
    assert await call.ana.command("play", query="?") == ["I couldn't find that song."]
