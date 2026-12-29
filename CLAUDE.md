# VibeBot

Discord voice bot. Read [docs/how-it-works.md](docs/how-it-works.md) before changing the voice path.

- Test: `uv run pytest -q`. No GPU, token or network. It needs `ffmpeg` and libopus, and runs in real time (about two minutes).
- `tests/fake_discord.py` replaces Discord, not discord.py. Do not mock `discord.VoiceClient`: the version of this bot that
  did had a green suite and a `/listen` that could not work.
- `davey` stays below 0.2 until discord.py supports it (see pyproject.toml).
- Prompts and tools: a small rewording can stop the model from calling tools. Run `scripts/tool_calls.py` with a real model
  before and after.
- What people say may only be logged at DEBUG.
