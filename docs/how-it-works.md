# How it works

```mermaid
flowchart LR
    D[Discord call] -->|encrypted Opus, per person| R[receive.py<br>DAVE, Opus, 16 kHz]
    R --> T[turns.py<br>who is talking,<br>who has finished]
    T --> A[asr.py<br>speech to text]
    A --> S{session.py<br>is it for me?}
    S -->|no| H[(history)]
    S -->|yes| L[llm.py<br>streamed answer]
    H --> L
    L -->|sentence by sentence| V[tts.py<br>text to speech]
    L -->|tool calls| P[music.py<br>queue, YouTube]
    V --> M[mixer.py]
    P --> M
    M --> D
```

There is one `Session` per server, with its own history, personality, queue and turn detectors. The three models are shared.

## Hearing

discord.py can only send audio. `discord-ext-voice-recv` adds receiving and removes the transport encryption, but since
March 2026 every call is also end-to-end encrypted (DAVE), and that layer it leaves alone. discord.py keeps a DAVE session in
order to send, so `receive.py` asks for undecoded Opus frames, opens them with that session, and decodes them itself. A frame
that cannot be opened is concealed; it never ends the call.

`davey`, the DAVE library, is pinned below 0.2: discord.py 2.7 does not tell 0.2 about key changes, and people who join after
the bot would hear silence ([discord.py#10557](https://github.com/Rapptz/discord.py/issues/10557)).

## Taking turns

Discord sends packets only while a microphone is open. Silence is therefore not something you receive, and a detector that
counts silent frames waits for ever. `turns.py` measures the end of a turn on the clock and puts pauses back at their real
length. Two hundred milliseconds of voiced audio are needed before something counts as speech.

While an answer is being prepared and the person goes on talking, the answer waits. If they said something new, it is dropped
and a new one is written that knows both parts.

Talking over an answer pauses it within a fifth of a second. What happens next depends on the recogniser: words replace the
answer, and silence, which is what a cough or a slammed door comes out as, lets it go on.

Sentences are recognised one at a time. The person the bot is talking with goes first, and when more than four are waiting the
oldest side talk is skipped, because an answer that comes ten seconds late is worth less than a gap in the history.

## Answering

The answer is synthesised as it is written, sentence by sentence, and clause by clause while nothing is queued yet. Each piece
is noted together with its position in the audio, so after an interruption the history holds what was heard, not what was
written.

Small models are easily talked out of using tools. What helped, measured with `scripts/tool_calls.py`: showing earlier tool
calls in the history as tool calls, "quieter" and "louder" as tools of their own instead of a number to work out, telling the
model what is playing, and a low temperature.

Asking for a song starts a search that belongs to the call and not to the answer, so saying "thanks" while it runs does not
cancel it. In English the result of a tool is spoken as it is; in other languages the model is asked to put it into words.

When a model fails, what was already written is still said, then two falling notes play and the reason goes to the text channel.
A silent bot would look like one that did not hear you.

## Speaking

discord.py plays one source at a time. `mixer.py` is that source for the whole call and adds up speech and music, fading the
music down during a reply. FFmpeg is read ahead on a thread of its own, so a slow download never holds up speech. When there is
nothing to play the mixer ends, which turns the green ring off, and starts again when needed.

## The recording

`tests/fake_discord.py` implements enough of Discord to run the bot unmodified: login, slash commands, the voice handshake, the
encrypted UDP audio and the MLS group behind DAVE. The call in the README was made with

```bash
uv run python scripts/record_demo.py --song some-music.wav --output docs/demo
uv run python scripts/draw_call.py docs/demo
```

which gives the people in the call Kokoro voices, uses the models from `config.yaml`, and replaces the YouTube search by the
given file. The waits drawn in the picture are the ones the bot measured, from the end of the sentence to its first sound; a
real call adds the network on top.
