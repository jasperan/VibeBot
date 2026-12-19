# VibeBot

Discord bot: `/listen` runs speech -> LLM -> TTS through local GPU services (ASR, TTS, LLM); `/play` streams YouTube music. Python 3.12, discord.py, uv.

Test (from the repo root): `uv run pytest tests/ -q`

- `tests/test_e2e_real.py` needs a local `config.yaml` (gitignored; `cp config.example.yaml config.yaml` makes its config tests skip instead of fail), a live Ollama and network. Failures there in a clean checkout are not regressions.
- The music tests spawn a real `ffmpeg` (`discord.FFmpegPCMAudio` is not mocked); keep it on PATH.
- `ServiceManager` starts whatever is under `services.*` and never looks at `llm.backend`: with the Ollama backend, delete `services.llm` and run `ollama serve` yourself.
