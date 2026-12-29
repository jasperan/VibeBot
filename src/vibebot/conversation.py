"""What was said, who it was said to, and how a written answer becomes speech."""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from vibebot.llm import ToolCall

# Keep this short. Longer rules about how to write made models describe a song instead of calling the tool that
# plays it; check changes with scripts/tool_calls.py.
VOICE_RULES = (
    "What people say reaches you through speech recognition, which mishears words now and then; go with the "
    "likely meaning. Each line starts with the speaker's name. Answer the last line; the ones before it may "
    "be people talking to each other. Talk the way people do, without markdown or emoji."
)

# Added to the usual persona. As a replacement for it they made models forget their tools.
PERSONALITIES = {
    "pirate": "Talk like a swashbuckling pirate captain.",
    "shakespeare": "Talk in Shakespearean English, eloquent yet brief.",
    "sarcastic": "Be dripping with dry sarcasm.",
    "zen": "Talk like a calm zen master, with quiet wisdom.",
    "hype": "Be an extremely enthusiastic hype person. Everything is AMAZING.",
}


RECAP_LINES = 200
LANGUAGES = {
    "en": "English", "es": "Spanish", "fr": "French", "hi": "Hindi", "it": "Italian", "ja": "Japanese",
    "pt": "Portuguese", "zh": "Chinese", "de": "German",
}  # fmt: skip


def _speak_in(language: str) -> str:
    if language == "auto":
        return "Answer in the language you are spoken to."
    return f"Always answer in {LANGUAGES.get(language, f'the language with the code {language}')}."


@dataclass
class Action:
    """A tool the bot used. A slow one is still getting its result while the talk goes on."""

    call: ToolCall
    result: str = ""
    ok: bool = True


@dataclass
class Line:
    speaker: str | None  # None: the bot itself
    text: str
    actions: list[Action] = field(default_factory=list)


class History:
    """What was said, including things people said to each other. The model sees the last `exchanges` times
    two lines; a recap covers more."""

    def __init__(self, exchanges: int, language: str = "en"):
        self._window = exchanges * 2
        self._language = language
        self._lines: list[Line] = []

    def __len__(self) -> int:
        return sum(1 for line in self._lines if line.text)

    def heard(self, speaker: str, text: str) -> None:
        self._add(Line(speaker, text))

    def begin_reply(self) -> Line:
        """Reserve the bot's place in the conversation. Its text is filled in as it is actually said."""
        line = Line(None, "")
        self._add(line)
        return line

    def _add(self, line: Line) -> None:
        self._lines = [*self._lines[1 - RECAP_LINES :], line]

    def messages(self, persona: str, situation: str = "") -> list[dict]:
        """For ChatModel. Tool use has to be in there: shown only the words "Playing Take Five.", models start
        to announce songs without playing them, or play one when asked for something else."""
        system = "\n\n".join(filter(None, (persona, VOICE_RULES, _speak_in(self._language), situation)))
        out = [{"role": "system", "content": system}]
        for line in self._lines[-self._window - 1 :]:
            if line.actions:
                out.append({"role": "assistant", "content": "", "tool_calls": [a.call for a in line.actions]})
                out += [{"role": "tool", "name": a.call.name, "content": a.result} for a in line.actions]
            if not line.text:
                continue
            if line.speaker is None:
                out.append({"role": "assistant", "content": line.text})
            elif out[-1]["role"] == "user":  # some chat templates insist on alternating roles
                out[-1]["content"] += f"\n{line.speaker}: {line.text}"
            else:
                out.append({"role": "user", "content": f"{line.speaker}: {line.text}"})
        return out

    def recap_request(self) -> list[dict]:
        request = "Summarise this voice chat in two or three sentences, naming who said what."
        return [{"role": "user", "content": f"{request} {_speak_in(self._language)}\n\n{self.transcript()}"}]

    def transcript(self) -> str:
        return "\n".join(f"{line.speaker or 'VibeBot'}: {line.text}" for line in self._lines if line.text)


def mentions(text: str, names: list[str]) -> bool:
    """True if one of the names is in the text, allowing for how the recogniser may have written it."""
    words = re.findall(r"\w+", text.lower())
    for name in names:
        target = "".join(re.findall(r"\w+", name.lower()))
        if not target:
            continue
        for size in range(1, 4):
            for i in range(len(words) - size + 1):
                if "".join(words[i : i + size]) == target:  # also "vibe bot"
                    return True
        # Only within a word: over two of them, "the vibe but" is as close to VibeBot as "vibe bott".
        if len(target) >= 5 and any(
            word.startswith(target) or SequenceMatcher(None, word, target).ratio() >= 0.8 for word in words
        ):
            return True
    return False


_ABBREVIATION = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|st|vs|etc|jr|sr|e\.g|i\.e)|\b[A-Z])\.$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]*_]*(?=\s)|[。！？]+|\n+")


class SentenceSplitter:
    """Cuts streamed text into sentences as soon as each one is complete."""

    def __init__(self):
        self._text = ""

    def feed(self, piece: str) -> list[str]:
        self._text += piece
        sentences, start = [], 0
        for match in _SENTENCE_END.finditer(self._text):
            candidate = self._text[start : match.end()]
            if _ABBREVIATION.search(candidate):
                continue
            sentences.append(candidate)
            start = match.end()
        self._text = self._text[start:]
        return [s for s in map(speakable, sentences) if s]

    def finish(self) -> list[str]:
        rest, self._text = speakable(self._text), ""
        return [rest] if rest else []


def clauses(sentence: str) -> list[str]:
    """Split at commas, but not into scraps: "Well, yes" stays whole."""
    pieces = [""]
    for part in re.split(r"(?<=[,;:])\s+", sentence):
        if pieces[-1] and len(pieces[-1]) >= 15:
            pieces.append(part)
        else:
            pieces[-1] = f"{pieces[-1]} {part}".strip()
    if len(pieces) > 1 and len(pieces[-1]) < 15:
        last = pieces.pop()
        pieces[-1] += f" {last}"
    return pieces


_EMOJI = re.compile("[\U0001f000-\U0001faff\u2600-\u27bf\u2b00-\u2bff\ufe0f\u200d]+")


def speakable(text: str) -> str:
    """Strip what a synthesiser would read out literally. Returns "" if no words are left."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "a link", text)
    text = _EMOJI.sub(" ", text)
    text = re.sub(r"^\s*(?:#+|[-*•]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*VibeBot:\s*", "", text)
    text = re.sub(r"[*_`#~|]+", "", text)
    text = " ".join(text.split())
    return text if re.search(r"\w", text) else ""
