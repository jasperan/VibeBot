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


@dataclass
class Line:
    speaker: str | None  # None: the bot itself
    text: str
    actions: list[tuple[ToolCall, str]] = field(default_factory=list)  # tools it used, and what came of it


class History:
    """The last few exchanges, including things people said to each other."""

    def __init__(self, exchanges: int):
        self._limit = exchanges * 2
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
        self._lines = [old for old in self._lines if old.text or old.speaker is None][-self._limit :]
        self._lines.append(line)

    def messages(self, persona: str, situation: str = "") -> list[dict]:
        """For ChatModel. Tool use has to be in there: shown only the words "Playing Take Five.", models start
        to announce songs without playing them, or play one when asked for something else."""
        system = "\n\n".join(filter(None, (persona, VOICE_RULES, situation)))
        out = [{"role": "system", "content": system}]
        for line in self._lines:
            if line.actions:
                calls = [call for call, _ in line.actions]
                out.append({"role": "assistant", "content": "", "tool_calls": calls})
                out += [{"role": "tool", "name": c.name, "content": result} for c, result in line.actions]
            if not line.text:
                continue
            if line.speaker is None:
                out.append({"role": "assistant", "content": line.text})
            elif out[-1]["role"] == "user":  # some chat templates insist on alternating roles
                out[-1]["content"] += f"\n{line.speaker}: {line.text}"
            else:
                out.append({"role": "user", "content": f"{line.speaker}: {line.text}"})
        return out

    def transcript(self) -> str:
        return "\n".join(f"{line.speaker or 'VibeBot'}: {line.text}" for line in self._lines if line.text)

    def clear(self) -> None:
        self._lines.clear()


def mentions(text: str, names: list[str]) -> bool:
    """True if one of the names is in the text, give or take how the recogniser spelled it."""
    words = re.findall(r"\w+", text.lower())
    for name in names:
        parts = re.findall(r"\w+", name.lower())
        target = "".join(parts)
        if not target:
            continue
        cutoff = 0.8 if len(target) >= 5 else 1.0
        for size in {1, 2, len(parts)}:
            for i in range(len(words) - size + 1):
                candidate = "".join(words[i : i + size])
                glued = len(target) >= 5 and candidate.startswith(target)  # "VibeBotStop."
                if glued or SequenceMatcher(None, candidate, target).ratio() >= cutoff:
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
