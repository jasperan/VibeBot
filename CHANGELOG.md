# Changelog

## 0.2.0 (unreleased)

`/listen` works. Before, it announced that it was listening and then failed: discord.py cannot receive voice, and nothing
else was installed that could.

### New

- Speech recognition and synthesis inside the bot (Whisper and Kokoro). One language model server is all it needs.
- It receives Discord's end-to-end encrypted voice, tells speakers apart, and in a group answers only when named.
- Answers start with the first sentence instead of after the last.
- Talk and music together: songs go down while it speaks. `/play` works while listening.
- `vibebot check` tests the setup; `vibebot talk` answers a question without Discord.
- Any OpenAI-compatible server for recognition and synthesis.
- Talking over it pauses it; a cough does not cost you the answer.
- Languages other than English, tested in Spanish, French, Italian and Portuguese.
- People who join a call it is listening in are told so.
- It leaves an empty channel after a minute.
- A Dockerfile, and a systemd unit in `docs/deploy.md`.

### Fixed

- Queue, conversation, personality and volume were shared by all servers the bot was in.
- VibeVoice recognition always came back empty, and its voices were ignored.
- Songs disappeared from the front of a full queue.
- Model servers kept running after Ctrl-C, were started a second time if already up, and hid why they failed.
- What people said was written to the log.
- Logging in failed unless the message content intent was switched on, which the bot never used.

### Upgrading from 0.1

- Install with `./install.sh` (or `uv sync --extra local`) and start with `uv run vibebot` instead of `python -m src.bot`.
- An old `config.yaml` still works and keeps its VibeVoice and vLLM servers. To use the built-in speech, delete `asr_url`,
  `tts_host`, `tts_port` and `tts_voice`. Settings that do not exist are now errors.
- `silence_threshold_ms` now measures real silence. The old example value, 300, cuts people off; 600 is the new default.
