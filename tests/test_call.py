"""Whole conversations: the real bot and the real discord.py against a local Discord server."""

import asyncio
import time

import discord
import numpy as np
import pytest
from aiohttp import web
from conftest import level, steady_level, until
from fake_discord import GUILD_ID, OTHER_VOICE_CHANNEL_ID, VOICE_CHANNEL_ID

from vibebot.asr import to_wav
from vibebot.config import ServiceSettings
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
    ben, cat = call.add_member("Ben"), call.add_member("Cat")
    ben.padding = b"\0\0\0\4"
    await ben.join()
    await cat.join()
    await asyncio.sleep(0.3)
    assert [m.split(",")[0] for m in call.messages] == [f"<@{ben.id}>", f"<@{cat.id}>"]
    assert "listening in this call" in call.messages[0]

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
    assert session(call).mixer.speech_paused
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


async def test_a_cough_only_pauses_the_answer(call, speech):
    await call.ana.command("listen")
    call.engines.transcripts += ["Tell me a story", ""]
    call.engines.answers.append(["word " * 30 + "end."])
    await call.ana.speak(speech)
    await until(lambda: session(call).mixer.speech_played > 192_000 * 0.5)
    await call.ana.speak(speech)
    assert session(call).mixer.speech_paused
    await until(lambda: session(call)._reply.done(), within=8)
    assert session(call).history.transcript().endswith("end.")
    assert len(call.engines.prompts) == 1


async def test_it_does_not_start_talking_while_somebody_goes_on(call, speech):
    await call.ana.command("listen")
    call.engines.transcripts += ["What is", "the capital of France?"]
    call.engines.answers += [["Never said."], ["Paris."]]
    call.engines.thinking_takes = 0.5
    await call.ana.speak(speech)
    await until(lambda: call.engines.prompts)
    again = time.monotonic()
    await call.ana.speak(speech)
    assert np.abs(call.heard_since(again)).max(initial=0) < 100
    await until(lambda: "Paris." in session(call).history.transcript())
    assert "Never" not in session(call).history.transcript()


async def test_whoever_it_talks_with_is_recognised_before_the_others(call, speech):
    others = [call.add_member(name) for name in ("Ben", "Cat", "Dan")]
    for member in others:
        await member.join()
    await call.ana.command("listen")
    await ask(call, call.ana, speech, "VibeBot, hello.", "Hello.")
    call.engines.recognition_takes = 0.3
    call.engines.transcripts += ["one", "two", "three", "four"]
    call.engines.answers += [["Yes."]]
    await asyncio.gather(*(m.speak(speech) for m in (*others, call.ana)))
    await until(lambda: len(call.engines.heard) == 5 and not call.engines.recognising)
    speakers = [line.split(":")[0] for line in session(call).history.transcript().splitlines()[2:]]
    assert "Ana" in speakers[:2]  # at most one sentence was already being recognised


async def test_a_model_that_dies_in_the_middle_finishes_its_sentence_and_can_be_heard_failing(call, speech):
    await call.ana.command("listen")
    heard = await ask(call, call.ana, speech, "Hello?", "One two three four. ", BackendError("gone"))
    assert session(call).history.transcript().endswith("VibeBot: One two three four. (interrupted)")
    assert level(heard, VOICE) * len(heard) / 48000 == pytest.approx(0.4 * 8000 / 32768, rel=0.15)
    assert call.messages == ["I can't answer: gone"]
    heard = await ask(call, call.ana, speech, "Hello?", BackendError("gone"))
    assert level(heard, 392) * len(heard) / 48000 > 0.01, "a second failure was silent"
    heard = await ask(call, call.ana, speech, "Hello?", "🎉")
    assert level(heard, 392) * len(heard) / 48000 > 0.01, "an answer without words was silent"


async def test_talking_during_a_song_lookup_does_not_cancel_it(call, speech, song, monkeypatch):
    from vibebot import music

    extract = music._extract

    def slow(*args):
        time.sleep(2.5)
        return extract(*args)

    monkeypatch.setattr("vibebot.music._extract", slow)
    monkeypatch.setattr("vibebot.tools.LOOKUP_PATIENCE", 0.2)
    await call.ana.command("listen")
    heard = await ask(call, call.ana, speech, "Play jazz", ToolCall("play_music", {"query": "jazz"}))
    assert level(heard, VOICE) > 0.001  # "Looking for it."
    await ask(call, call.ana, speech, "Thanks", "You're welcome.")
    await until(lambda: session(call).player.current)
    assert session(call).player.current.title == "jazz"
    actions = session(call).history._lines[1].actions
    assert actions[0].result == "Playing jazz."


async def test_other_languages_have_the_model_word_the_result(call, speech, settings):
    settings.voice.language = "es"
    await call.ana.command("listen")
    call.engines.answers.append([ToolCall("set_volume", {"percent": 80})])
    await ask(call, call.ana, speech, "Sube el volumen", "El volumen está al ochenta.")
    assert session(call).history.transcript().endswith("VibeBot: El volumen está al ochenta.")
    assert "Always answer in Spanish." in call.engines.prompts[0][0]["content"]
    assert call.engines.prompts[1][-1] == {
        "role": "tool", "name": "set_volume", "content": "Volume 80 percent."
    }  # fmt: skip


@pytest.fixture
async def stalling_song(call, monkeypatch):
    """A server that sends the start of a song and then nothing."""
    app = web.Application()

    async def serve(request):
        response = web.StreamResponse(headers={"Content-Length": "40000000"})
        await response.prepare(request)
        await response.write(to_wav(bytes(600_000), 48000))
        await asyncio.sleep(60)
        return response

    app.router.add_get("/song.wav", serve)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    url = f"http://127.0.0.1:{runner.addresses[0][1]}/song.wav"
    monkeypatch.setattr("vibebot.music._extract", lambda *_: Song("stuck", "https://youtu.be/x", url, 200))
    yield
    await runner.cleanup()


async def test_a_song_that_stalls_gives_way_and_leaves_no_process_behind(call, stalling_song, monkeypatch):
    await call.ana.command("play", query="stuck")
    await until(lambda: session(call).mixer._track)
    process = session(call).mixer._track._source._process
    # Some versions of FFmpeg look at a lot of input before the first sound
    await until(lambda: session(call).player.position > 0, within=20)
    monkeypatch.setattr("vibebot.mixer.STALL_FRAMES", 25)
    await until(lambda: call.messages, within=20)
    assert call.messages == ["**stuck** stopped halfway: YouTube sent no more audio."]
    assert session(call).player.current is None
    await until(lambda: process.poll() is not None)

    monkeypatch.undo()
    await until(lambda: not session(call).mixer.has_audio)


async def test_leaving_ends_ffmpeg_and_a_lookup_that_is_still_running(call, stalling_song, monkeypatch):
    from vibebot import music

    await call.ana.command("play", query="stuck")
    await until(lambda: session(call).mixer._track)
    process = session(call).mixer._track._source._process
    extract = music._extract

    def slow(*args):
        time.sleep(1)
        return extract(*args)

    monkeypatch.setattr("vibebot.music._extract", slow)
    lookup = asyncio.create_task(call.ana.command("play", query="late"))
    await asyncio.sleep(0.3)
    await call.ana.command("leave")
    await until(lambda: process.poll() is not None)
    assert await lookup == ["I have left the voice channel."]


async def test_leaving_does_not_wait_for_a_model_server_to_start(call, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    call.client.services.config = {
        "llm": ServiceSettings(command="sleep 60", health_url="http://127.0.0.1:9/", startup_timeout=60)
    }
    listening = asyncio.create_task(call.ana.command("listen"))
    await until(lambda: call.client.services.process("llm"))
    process = call.client.services.process("llm")
    started = time.monotonic()
    assert await call.ana.command("leave") == ["Left."]
    assert time.monotonic() - started < 3
    assert process.poll() is not None
    assert (await listening)[0].startswith("I can't listen yet")


async def test_the_bot_hears_again_after_the_receiver_stops(call, speech):
    await call.ana.command("listen")
    session(call).voice.stop_listening()
    await until(lambda: session(call).voice.is_listening())
    await ask(call, call.ana, speech, "Still there?", "Yes.")


async def test_kicking_the_bot_ends_the_session(call):
    await call.ana.command("listen")
    await call.kick_bot_from_voice()
    await until(lambda: GUILD_ID not in call.client.sessions, within=15)


async def test_moving_to_another_channel_stops_listening_and_forgets(call, speech):
    await call.ana.command("listen")
    await ask(call, call.ana, speech, "A secret", "Noted.")
    await call.ana.join(OTHER_VOICE_CHANNEL_ID)
    await call.ana.command("join")
    await until(lambda: call.messages)
    assert "stopped listening" in call.messages[0]
    assert not session(call).listening
    assert await call.ana.command("recap") == ["Nothing has been said yet."]


async def test_status_recap_personality_and_volume(call, speech):
    await call.ana.command("listen")
    await ask(call, call.ana, speech, "Hello", "Hello.")
    assert await call.ana.command("recap") == ["A recap."]
    assert await call.ana.command("volume", level=30) == ["Volume 30%."]
    assert await call.ana.command("personality", preset="pirate") == ["Personality: **pirate**."]
    await ask(call, call.ana, speech, "Who are you?", "Arr.")
    assert "pirate" in call.engines.prompts[-1][0]["content"]
    [status] = await call.ana.command("status")
    assert f"In <#{VOICE_CHANNEL_ID}>, listening, personality pirate." in status
    assert "Last answer took" in status and "not answering" not in status
    call.engines.error = BackendError("gone")
    assert (await call.ana.command("status"))[0].count("**not answering**") == 3


async def test_missing_permissions_are_named(call):
    call.permissions = discord.Permissions(view_channel=True, speak=True).value
    await call.dispatch("GUILD_CREATE", call._guild())
    [reply] = await call.ana.command("listen")
    assert reply == f"I need the permission Connect and Speak in <#{VOICE_CHANNEL_ID}>."
