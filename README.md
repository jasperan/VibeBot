# VibeBot

A Discord bot you can talk to in a voice channel. It hears everyone in the call, answers out loud, plays music, and
stops when you talk over it. Speech recognition, the language model and the voice all run on your own machine.

<img src="docs/demo/call.svg" width="1000" alt="A recorded call: Ana asks how far the moon is and gets an answer, Ben asks for jazz, the two talk to each other while VibeBot stays quiet, then Ben interrupts a story and has the music turned down">

This is a real recording with the default settings, [listen to it](docs/demo/call.mp4). Blue is the bot, grey the music it
plays. The two people are synthetic voices on a local stand-in for Discord's servers, and the song stands in for YouTube;
everything VibeBot does in it is the code in this repository ([how it was made](docs/how-it-works.md#the-recording)).

## Quickstart

You need Linux, [uv](https://docs.astral.sh/uv/), FFmpeg and [Ollama](https://ollama.com). A GPU with 4 GB of free
memory for the language model is the one part that makes a big difference.

**1. Create the bot in Discord.** In the [developer portal](https://discord.com/developers/applications) choose *New
Application*, open *Bot* and copy the token with *Reset Token*. It needs no privileged intents.

**2. Install.**

```bash
git clone https://github.com/jasperan/VibeBot.git
cd VibeBot
./install.sh                  # dependencies and config.yaml
ollama pull qwen3.5:4b        # 3.3 GB
```

Put the token into `config.yaml`, or in the environment as `DISCORD_TOKEN`.

**3. Check and run.** `check` tests every part and says how to fix what is missing. The first time it also downloads the
speech models (500 MB).

```console
$ uv run vibebot check
ok    discord token        works, the bot is VibeBot
ok    libopus              found
ok    ffmpeg               /usr/bin/ffmpeg
ok    javascript runtime   deno found
ok    language model       qwen3.5:4b at http://localhost:11434, 0.2 s
ok    speech synthesis     Kokoro (af_heart), 1.2 s
ok    speech recognition   whisper base (cpu), 0.9 s
ok    round trip           heard itself say “The quick brown fox jumps over the lazy dog.”

Ready: start it with  uv run vibebot
$ uv run vibebot
```

It prints a link to invite the bot to your server. Join a voice channel, type `/listen`, and talk.

To try the voice before touching Discord: `uv run vibebot talk "Why is the sky blue?"` saves the spoken answer to
`answer.wav`. It takes a recording too: `uv run vibebot talk question.wav`.

To have it start by itself, with systemd or Docker, see [docs/deploy.md](docs/deploy.md).

## Talking to it

- **Alone with it**, just talk. **In a group**, start with "VibeBot"; for ten seconds after an answer you can go on without
  the name. It follows what the rest of you say, so "VibeBot, what do you think?" works.
- **Talk over it** and it stops, and remembers how far it got. If it was only a cough, it goes on where it was.
- **Ask for music**: "play some Miles Davis", "skip this", "a bit quieter". The music goes down while it speaks.
- When it cannot answer, you hear two falling notes; the reason is in the text channel.
- Everybody in the channel is transcribed while it listens. `/listen` says so in the text channel, and so does the bot when
  somebody joins later. Nothing is saved: text lives in memory until you stop, move or leave, and is only written to the log
  with `--verbose`.

| Command | |
|---|---|
| `/listen` | Start or stop talking. Joins your channel if needed |
| `/personality` | default, pirate, shakespeare, sarcastic, zen or hype |
| `/recap` | Summarise the conversation so far, up to the last 200 things said |
| `/play <song or link>` | Play from YouTube, or add to the queue |
| `/pause` `/resume` `/skip` `/stop` | Control the music; `/stop` clears the queue |
| `/queue` `/np` `/volume <0-100>` | What comes next, what is playing, how loud |
| `/join` `/leave` | `/leave` also forgets the conversation. It leaves by itself after a minute alone |
| `/status` | Which models it uses, whether they answer, how long the last answer took |

## How fast is it?

Two to four seconds from the end of your sentence to the first sound. Five questions, on an NVIDIA A10 with the language model
on the GPU and a 30-core Xeon that was busy with other work:

| | Speech recognition on CPU (default) | on GPU |
|---|---|---|
| Making sure you have finished | 0.6 s | 0.6 s |
| Speech recognition | 0.4 to 1.3 s | 0.1 to 0.2 s |
| Language model, first sentence | 0.4 to 0.8 s | 0.4 to 0.6 s |
| Voice, first piece (CPU) | 0.6 to 1.4 s | 0.8 to 1.6 s |
| **In total** | **2.3 to 3.4 s** | **2.0 to 3.0 s** |

`/status` shows the same breakdown for your last answer. To make it faster: use the GPU for speech recognition (`uv sync
--extra local --extra cuda`, then `asr_device: cuda`), or lower `silence_threshold_ms`, which is how long it waits to be
sure you have finished.

## Settings

Everything but the token has a default; [`config.example.yaml`](config.example.yaml) lists it all. Mistakes in the file are
reported by name when the bot starts.

- **Other languages:** set `language` and a `tts_voice` that speaks it, such as `es` and `ef_dora`. Tested with Kokoro's
  Spanish, French, Italian and Portuguese voices. The small default recogniser makes more mistakes there, most of all in
  Spanish; `asr_model: small` fixed them at 0.7 s more per sentence. Error messages and `/commands` stay English.
- **Other models:** any Ollama model with tool support works, but not all are good at it. Asked for music and other things in
  mid-conversation, `qwen3.5:4b` reacted correctly 54 times out of 60 and the larger `qwen3.5:9b` 50 times out of 60
  (`uv run python scripts/tool_calls.py --rounds 3 qwen3.5:4b qwen3.5:9b`).
- **Muse-Glimmer, vLLM, LM Studio, OpenAI-compatible speech servers, Microsoft VibeVoice:** see [docs/backends.md](docs/backends.md).

## When something is wrong

Start with `uv run vibebot check`, then `/status`. `uv run vibebot --verbose` logs what it hears and does.

| | |
|---|---|
| YouTube: "confirm you're not a bot" | Usual for servers in data centres. [Export cookies](https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp) from a spare account and set `cookies_file` |
| YouTube stopped working | It changes often: `uv lock --upgrade-package yt-dlp && uv sync --extra local` |
| It ignores you | In a group, say its name. Add spellings you see in the verbose log to `wake_words` |
| It answers noises | Raise `vad_aggressiveness` to 3, or use a larger `asr_model` such as `small` |
| Commands do not show up | Reload Discord (Ctrl+R) after inviting the bot |

## Limits

- One song at a time: no playlists, no seeking, no reordering. A bot that only plays music does that better.
- Answers are only as good as a 4B model: quick and chatty, not a reference book.
- It interrupts itself for the person it is answering, not for everyone, so a side conversation does not cut it off.
- Receiving voice depends on [discord-ext-voice-recv](https://github.com/imayhaveborkedit/discord-ext-voice-recv), since
  Discord does not document it for bots. Versions are pinned for that reason.
- Developed on Linux. macOS and Windows are untested.

## Development

```bash
uv sync --extra local
uv run pytest            # about four minutes, no GPU, token or network needed
uv run pytest -m models  # the real speech models, in five languages
uv run ruff check . && uv run ruff format --check .
```

The tests hold whole conversations: the real bot joins a [local Discord server](tests/fake_discord.py) with real RTP, Opus
and DAVE encryption, and people speak to it. [docs/how-it-works.md](docs/how-it-works.md) explains the design.

[MIT license](LICENSE) · [Changelog](CHANGELOG.md)
