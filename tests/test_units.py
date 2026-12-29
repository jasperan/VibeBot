import json

import numpy as np
import pytest

from vibebot import config
from vibebot.asr import transcript_text
from vibebot.config import ConfigError
from vibebot.conversation import History, SentenceSplitter, clauses, mentions, speakable
from vibebot.mixer import FRAME_BYTES, Mixer, SpeechResampler
from vibebot.music import MusicError, search_query
from vibebot.turns import FRAME_BYTES as TURN_FRAME
from vibebot.turns import TurnDetector

# -- config ----------------------------------------------------------------------------------------


def test_the_example_config_shows_the_real_defaults(monkeypatch):
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    example = config.load("config.example.yaml")
    example.discord.token = ""
    example.voice.tts_voice = ""  # the example names what empty means
    assert example == config.parse(None)


def test_configs_written_for_0_1_keep_their_backends():
    old = config.parse(
        {
            "voice": {"asr_url": "http://localhost:8000/v1", "tts_host": "localhost", "tts_port": 3000,
                      "tts_voice": "Carter", "silence_threshold_ms": 300},
            "llm": {"base_url": "http://localhost:8010/v1", "model": "qwen3.5:9b"},
        }
    )  # fmt: skip
    assert (old.voice.asr_backend, old.voice.tts_backend, old.llm.backend) == (
        "vibevoice",
        "vibevoice",
        "openai",
    )


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"voice": {"silence_treshold_ms": 300}}, "did you mean silence_threshold_ms"),
        ({"voice": {"asr_backend": "wisper"}}, "use one of: local, openai, vibevoice"),
        ({"voice": {"asr_backend": "openai"}}, "voice.asr_url is needed"),
        ({"llm": {"max_tokens": "many"}}, "llm.max_tokens is 'many'; expected a whole number"),
        ({"music": {"default_volume": 50}}, "between 0.0 and 1.0"),
        ({"services": {"llm": {"cwd": "/"}}}, "services.llm needs a command"),
        ({"services": {"llm": {"command": "x", "helth_url": "y"}}}, "services.llm.helth_url"),
        ({"services": {"llm": {"command": "x", "startup_timeout": "soon"}}}, "expected a whole number"),
        (["token"], "must be a set of sections"),
        ({"voice": 3}, "voice must be a section"),
    ],
)
def test_mistakes_in_the_config_are_explained(raw, message):
    with pytest.raises(ConfigError, match=message.replace("(", r"\(")):
        config.parse(raw)


def test_the_token_can_come_from_the_environment(monkeypatch, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("discord:\n  token: YOUR_DISCORD_BOT_TOKEN\n")
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    with pytest.raises(ConfigError, match="no Discord bot token"):
        config.require_token(config.load(path))
    monkeypatch.setenv("DISCORD_TOKEN", "from-env")
    assert config.require_token(config.load(path)) == "from-env"


# -- turns -----------------------------------------------------------------------------------------


@pytest.fixture
def frames():
    from conftest import speech_16k

    pcm = speech_16k()
    return [pcm[i : i + TURN_FRAME] for i in range(0, len(pcm) - TURN_FRAME, TURN_FRAME)]


def feed(detector, frames, start):
    """Returns the time after the last frame and how often the start of speech was announced."""
    announced = 0
    for frame in frames:
        announced += detector.feed(frame, start)
        start += 0.02
    return start, announced


def test_a_turn_ends_on_the_clock_because_discord_sends_nothing_during_silence(frames):
    detector = TurnDetector(2, silence_ms=600, max_seconds=30)
    end, announced = feed(detector, frames, 100.0)
    assert announced == 1
    assert detector.poll(end + 0.2) is None
    assert len(detector.poll(end + 0.7)) > 0.8 * len(frames) * TURN_FRAME
    assert detector.poll(end + 5) is None


def test_a_pause_inside_a_turn_keeps_its_length(frames):
    detector = TurnDetector(2, silence_ms=600, max_seconds=30)
    middle = len(frames) // 2
    end, _ = feed(detector, frames[:middle], 100.0)
    assert detector.poll(end + 0.3) is None
    end, announced = feed(detector, frames[middle:], end + 0.4)
    turn = detector.poll(end + 1)
    assert announced == 0
    assert len(turn) / 32000 == pytest.approx(len(frames) * 0.02 + 0.4, abs=0.15)


def test_clicks_and_silence_are_not_turns():
    detector = TurnDetector(2, silence_ms=300, max_seconds=30)
    click = (np.random.default_rng(1).normal(0, 6000, 320)).astype(np.int16).tobytes()
    end, announced = feed(detector, [click, *[bytes(TURN_FRAME)] * 50], 100.0)
    assert announced == 0
    assert detector.poll(end + 1) is None


def test_somebody_who_never_stops_is_cut_into_pieces(frames):
    detector = TurnDetector(2, silence_ms=600, max_seconds=1)
    now, turns = 100.0, []
    for frame in frames:
        detector.feed(frame, now)
        now += 0.02
        if turn := detector.poll(now):
            turns.append(turn)
    assert turns and len(turns[0]) == pytest.approx(32000, abs=TURN_FRAME)


# -- conversation ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hey VibeBot, what's up?", True),
        ("vibe bot play something", True),
        ("Vybebot, stop", True),
        ("VibeBotStop.", True),
        ("I like the vibe here", False),
        ("I like the vibe about this place", False),
        ("The vibe but not the food", False),
        ("Good vibe both days", False),
        ("That robot is about to fall", False),
        ("", False),
    ],
)
def test_the_wake_word_survives_misspelling(text, expected):
    assert mentions(text, ["VibeBot"]) is expected


def test_short_wake_words_must_match_exactly():
    assert mentions("ok Max, go", ["Max"])
    assert not mentions("take the mac", ["Max"])


def test_sentences_come_out_as_soon_as_they_are_complete():
    splitter = SentenceSplitter()
    out = [
        splitter.feed(piece) for piece in ["Dr. Li", "ght says 3", ".5 km. ", "Is it? **Yes", "!** ok", "ay"]
    ]
    assert out == [[], [], ["Dr. Light says 3.5 km."], ["Is it?"], ["Yes!"], []]
    assert splitter.finish() == ["okay"]


def test_long_sentences_can_be_split_into_clauses():
    assert clauses("Once upon a time, there was a lighthouse, tall and white, on a cliff.") == [
        "Once upon a time,",
        "there was a lighthouse,",
        "tall and white, on a cliff.",
    ]
    assert clauses("Well, yes.") == ["Well, yes."]
    assert clauses("It costs 1,000 euros, sadly.") == ["It costs 1,000 euros, sadly."]


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("**Sure!** 🎉 See [the docs](https://x.y).", "Sure! See the docs."),
        ("- first\n- second", "first second"),
        ("VibeBot: hello", "hello"),
        ("https://example.com/a?b", "a link"),
        ("🎵✨", ""),
        ("...", ""),
        ("¿Qué tal, señor?", "¿Qué tal, señor?"),
    ],
)
def test_only_words_are_spoken(written, spoken):
    assert speakable(written) == spoken


def test_history_is_bounded_and_alternates_roles():
    history = History(exchanges=2)
    for i in range(5):
        history.heard("Ana", f"question {i}")
        history.begin_reply().text = f"answer {i}"
    history.heard("Ana", "one")
    history.begin_reply()  # interrupted before a word was said
    history.heard("Ben", "two")
    messages = history.messages("Persona.")
    assert messages[0]["content"].startswith("Persona.")
    assert [m["role"] for m in messages[1:]] == ["user", "assistant", "user"]
    assert messages[-1]["content"] == "Ana: one\nBen: two"


# -- audio -----------------------------------------------------------------------------------------


def test_the_mixer_goes_quiet_when_there_is_nothing_to_play():
    mixer = Mixer(0.5, 0.2, lambda track: None)
    assert mixer.read() == b""
    mixer.say(bytes(100))
    mixer.end_sentence()
    assert len(mixer.read()) == FRAME_BYTES
    assert mixer.read() == b""
    mixer.hold = True
    assert mixer.read() == bytes(FRAME_BYTES)


def test_hush_leaves_the_count_of_what_was_said_consistent():
    mixer = Mixer(0.5, 0.2, lambda track: None)
    mixer.say(bytes(FRAME_BYTES * 3))
    mixer.read()
    mixer.hush()
    assert mixer.speech_queued == mixer.speech_played == FRAME_BYTES


def test_speech_split_in_the_middle_of_a_sample_is_not_scrambled():
    tone = (9000 * np.sin(np.arange(24000) * 2 * np.pi * 440 / 24000)).astype(np.int16).tobytes()
    whole = SpeechResampler(24000).feed(tone, last=True)
    resampler = SpeechResampler(24000)
    pieces = b"".join(resampler.feed(tone[i : i + 1001]) for i in range(0, len(tone), 1001))
    pieces += resampler.feed(b"", last=True)
    a, b = np.frombuffer(whole, dtype=np.int16), np.frombuffer(pieces, dtype=np.int16)
    assert len(a) == len(b) == 96000
    assert np.abs(a.astype(int) - b).max() <= 2


# -- music -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    ["http://127.0.0.1:8000/", "//localhost/x", "file:///etc/passwd", "https://youtube.com.evil.net/x",
     "https://youtube.com@10.0.0.1/", " ftp://youtube.com/x"],
)  # fmt: skip
def test_only_youtube_links_are_looked_up(query):
    with pytest.raises(MusicError):
        search_query(query)


def test_everything_else_is_a_search():
    assert search_query("https://youtu.be/abc") == "https://youtu.be/abc"
    assert search_query("youtu.be/abc") == "https://youtu.be/abc"
    assert search_query("www.youtube.com/watch?v=a") == "https://www.youtube.com/watch?v=a"
    assert search_query("file:thing song") == "ytsearch1:file:thing song"
    with pytest.raises(MusicError):
        search_query("   ")


# -- VibeVoice transcripts -------------------------------------------------------------------------


def test_vibevoice_segments_become_text():
    segments = [
        {"Start": 0, "End": 1.2, "Speaker": 0, "Content": "Hello there."},
        {"Start": 1.2, "End": 2, "Content": "[Silence]"},
        {"Start": 2, "End": 3, "Speaker": 0, "Content": "How are you?"},
    ]
    assert transcript_text(json.dumps(segments)) == "Hello there. How are you?"
    assert transcript_text("```json\n" + json.dumps(segments[:1]) + "\n```") == "Hello there."
    assert transcript_text("just words") == "just words"
    assert transcript_text("[]") == ""
