import os
import signal
import subprocess
import sys

import pytest

BASE = {k: v for k, v in os.environ.items() if k != "DISCORD_TOKEN"}


def vibebot(*args, cwd, **env):
    return subprocess.run(
        [sys.executable, "-m", "vibebot", *args],
        cwd=cwd,
        env=BASE | env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "config, args, message",
    [
        (None, [], "config.yaml not found. Create it with: cp config.example.yaml config.yaml"),
        ("discord: {token: YOUR_DISCORD_BOT_TOKEN}", [], "no Discord bot token"),
        ("discord: {token: a\n b: c", [], "config.yaml is not valid YAML"),
        ("{}", ["talk", "missing.wav"], "missing.wav not found"),
        ("{}", ["talk", "config.yaml.wav"], "config.yaml.wav is not audio that FFmpeg can read"),
    ],
)
def test_mistakes_end_in_one_line_that_says_what_to_do(tmp_path, config, args, message):
    if config is not None:
        (tmp_path / "config.yaml").write_text(config)
    (tmp_path / "config.yaml.wav").write_text("not audio")
    result = vibebot(*args, cwd=tmp_path)
    assert result.returncode == 1
    assert result.stderr.startswith("vibebot: " + message)
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_stopping_the_bot_stops_the_servers_it_started(tmp_path, sig):
    """Runs the real `run` with a Discord client that only starts the services and then waits."""
    pid_file = tmp_path / "server.pid"
    script = f"""
import asyncio, pathlib, sys
from vibebot import bot, cli, config, session

class Client(bot.VibeBot):
    async def start(self, token):
        await self._async_setup_hook()
        await self.services.start()
        while not pathlib.Path("{pid_file}").exists():
            await asyncio.sleep(0.05)
        print("started", flush=True)
        await asyncio.sleep(60)

session.Engines.__init__ = lambda self, settings: None
async def close(self): pass
session.Engines.close = close
bot.VibeBot = Client
settings = config.parse({{"discord": {{"token": "x"}}, "services": {{"llm": {{
    "command": "echo $$ > {pid_file}; sleep 300"}}}}}})
config.load = lambda path: settings
sys.argv = ["vibebot"]
cli.main()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script], cwd=tmp_path, env=BASE | {"XDG_CACHE_HOME": str(tmp_path)},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    assert process.stdout.readline() == "started\n"
    process.send_signal(sig)
    _, errors = process.communicate(timeout=30)
    assert "Traceback" not in errors
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
