"""Optional: starts the model servers listed under `services:` when somebody first needs them."""

import asyncio
import logging
import os
import signal
import subprocess
import time

import httpx
import websockets

from vibebot.errors import BackendError
from vibebot.tts import cache_dir

log = logging.getLogger(__name__)

STOP_TIMEOUT = 10


async def is_healthy(url: str) -> bool:
    try:
        if url.startswith(("ws://", "wss://")):
            async with websockets.connect(url, open_timeout=5, close_timeout=2):
                return True
        async with httpx.AsyncClient(timeout=5) as client:
            return (await client.get(url)).status_code == 200
    except (OSError, httpx.HTTPError, websockets.WebSocketException):
        return False


class Services:
    def __init__(self, config: dict[str, dict]):
        self.config = config
        self._processes: dict[str, subprocess.Popen] = {}
        self._lock = asyncio.Lock()

    def process(self, name: str) -> subprocess.Popen | None:
        return self._processes.get(name)

    async def start(self) -> None:
        """Start what is not running yet and wait until all of it answers."""
        async with self._lock:
            await asyncio.gather(*(self._start(name, service) for name, service in self.config.items()))

    async def _start(self, name: str, service: dict) -> None:
        url = service.get("health_url")
        process = self._processes.get(name)
        if process is None or process.poll() is not None:
            if url and await is_healthy(url):
                log.info("%s is already running; using it", name)
                return
            process = self._spawn(name, service)
        if not url:
            return
        timeout = service.get("startup_timeout", 120)
        deadline = time.monotonic() + timeout
        while not await is_healthy(url):
            if process.poll() is not None:
                raise BackendError(
                    f"{name} stopped with exit code {process.returncode}; see {self.log_file(name)}"
                )
            if time.monotonic() > deadline:
                raise BackendError(f"{name} did not answer within {timeout} s; see {self.log_file(name)}")
            await asyncio.sleep(1)
        log.info("%s is ready", name)

    @staticmethod
    def log_file(name: str):
        return cache_dir() / "logs" / f"{name}.log"

    def _spawn(self, name: str, service: dict) -> subprocess.Popen:
        path = self.log_file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as output:
            try:
                # The command comes from the owner's own config.yaml. A session of its own lets us stop the
                # shell together with everything it started.
                process = subprocess.Popen(
                    service["command"],
                    shell=True,
                    cwd=service.get("cwd"),
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as e:
                raise BackendError(f"{name} could not be started: {e}") from e
        self._processes[name] = process
        log.info("Started %s (pid %d), output in %s", name, process.pid, path)
        return process

    async def stop(self) -> None:
        async with self._lock:
            processes, self._processes = self._processes, {}
            await asyncio.gather(*(self._stop(name, process) for name, process in processes.items()))

    async def _stop(self, name: str, process: subprocess.Popen) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not _signal_group(process, sig):
                break
            deadline = time.monotonic() + STOP_TIMEOUT
            while _signal_group(process, 0) and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
        log.info("Stopped %s", name)


def _signal_group(process: subprocess.Popen, sig: int) -> bool:
    """Signal the service and its children. False when none are left."""
    process.poll()  # reap the shell, or it would linger as a zombie in the group
    try:
        os.killpg(process.pid, sig)
        return True
    except ProcessLookupError:
        return False
