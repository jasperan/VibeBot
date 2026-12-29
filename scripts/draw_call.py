"""Draws the recording made by record_demo.py, one row per moment, as an SVG for the README.

uv run python scripts/draw_call.py docs/demo
"""

import json
import sys
import textwrap
import wave
from html import escape
from pathlib import Path

import numpy as np

WIDTH, LEFT, RIGHT = 1000, 76, 12
PEOPLE, BOT = 96, 164  # where the two waveforms are centred within a row
LANE = 26  # half the height of a waveform
ROW = 250
LETTER = 7.3  # average width in pixels, to know where to break a caption
STYLE = """
text { font: 14px system-ui, -apple-system, "Segoe UI", sans-serif; fill: #1f2328 }
.title { font-weight: 600 } .small { font-size: 12px; fill: #59636e }
.Ana { fill: #8250df } .Ben { fill: #bc4c00 } .VibeBot { fill: #0969da } .music { fill: #afb8c1 }
.line { stroke: #d1d9e0 } .wait { stroke: #59636e; stroke-dasharray: 2 3 }
@media (prefers-color-scheme: dark) {
  text { fill: #f0f6fc } .small { fill: #9198a1 }
  .Ana { fill: #ab7df8 } .Ben { fill: #db6d28 } .VibeBot { fill: #4493f8 } .music { fill: #525964 }
  .line { stroke: #3d444d } .wait { stroke: #9198a1 }
}
"""


def main() -> None:
    folder = Path(sys.argv[1])
    call = json.loads((folder / "call.json").read_text())
    with wave.open(str(folder / "call.wav")) as wav:
        rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).reshape(-1, 2) / 32768

    people = [e for e in call["events"] if e["who"] != "VibeBot"]
    question, _, jazz, chat, story, cut_in = people
    rows = [
        (question["start"], people[1]["start"], "Ask something"),
        (
            jazz["start"],
            story["start"],
            "Ask for music, then talk among yourselves: it only answers when named",
        ),
        (story["start"], call["seconds"], "Talk over it and it stops. The music goes down while it speaks"),
    ]
    scale = (WIDTH - LEFT - RIGHT) / max(end - start for start, end, _ in rows)
    # Each answer starts with the first thing the bot says after the question
    captions = []
    for i, event in enumerate(call["events"]):
        start = event.get("start")
        if start is None:
            asked = call["events"][i - 1]["end"]
            start = next(begin for begin, _ in call["talking"] if begin > asked)
        captions.append((start, event["who"], event["said"].replace(" (interrupted)", " …")))

    out = []
    for number, (begin, end, title) in enumerate(rows):
        top = number * ROW

        def x(t: float, begin=begin) -> float:
            return LEFT + (t - begin) * scale

        out.append(f'<text class="title" x="{LEFT}" y="{top + 18}">{escape(title)}</text>')
        for y, name in ((PEOPLE, "People"), (BOT, "VibeBot")):
            out.append(f'<text class="small" x="8" y="{top + y + 4}">{name}</text>')
            out.append(f'<line class="line" x1="{LEFT}" x2="{x(end):.0f}" y1="{top + y}" y2="{top + y}"/>')
        for event in people:
            if begin <= event["start"] < end:
                out += bars(
                    samples[:, 0], rate, event["start"], event["end"], event["who"], x, scale, top + PEOPLE
                )
                if "answered_after" in event:
                    answered = event["end"] + event["answered_after"]
                    y = (PEOPLE + BOT) // 2 + top
                    left, right = x(event["end"]), x(answered)
                    out.append(f'<line class="wait" x1="{left:.0f}" x2="{right:.0f}" y1="{y}" y2="{y}"/>')
                    out.append(
                        f'<text class="small" x="{right + 6:.0f}" y="{y + 4}">{event["answered_after"]:.1f} s</text>'
                    )
        edges = [begin, *[t for span in call["talking"] for t in span if begin < t < end], end]
        for i, (a, b) in enumerate(zip(edges, edges[1:], strict=False)):
            out += bars(samples[:, 1], rate, a, b, "VibeBot" if i % 2 else "music", x, scale, top + BOT)
        for lane, base in ((False, 42), (True, 208)):
            here = [c for c in captions if begin <= c[0] < end and (c[1] == "VibeBot") is lane]
            for i, (start, who, text) in enumerate(here):
                limit = x(here[i + 1][0]) - 14 if i + 1 < len(here) else WIDTH - RIGHT
                text = text if lane else f"{who}: {text}"
                for j, line in enumerate(textwrap.wrap(text, max(18, int((limit - x(start)) / LETTER)))[:3]):
                    out.append(
                        f'<text class="{who}" x="{x(start):.0f}" y="{top + base + j * 17}">{escape(line)}</text>'
                    )

    height = len(rows) * ROW
    title = "A recorded voice call. People's voices above, the bot's voice and music below"
    (folder / "call.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
        f'height="{height}" role="img"><title>{title}</title><style>{STYLE}</style>{"".join(out)}</svg>\n'
    )


def bars(audio, rate: int, start: float, end: float, kind: str, x, scale: float, y: int) -> list[str]:
    """Loudness as one bar every three pixels."""
    step, out = 3 / scale, []
    for i in range(int(start / step), int(end / step)):
        part = audio[int(i * step * rate) : int((i + 1) * step * rate)]
        height = min(1.0, float(np.sqrt(np.mean(part**2))) * 5) * LANE if len(part) else 0
        if height > 0.6:
            out.append(
                f'<rect class="{kind}" x="{x(i * step):.1f}" y="{y - height:.1f}" '
                f'width="2" height="{2 * height:.1f}" rx="1"/>'
            )
    return out


main()
