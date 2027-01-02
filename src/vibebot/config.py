"""config.yaml -> typed settings. Everything except the Discord token has a default."""

import difflib
import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

PLACEHOLDER_TOKEN = "YOUR_DISCORD_BOT_TOKEN"
MUSE_GLIMMER = "muse-glimmer"

DEFAULT_PERSONA = (
    "You are VibeBot, one of the friends in a Discord voice channel. You chat, joke, tell stories, have "
    "opinions and know a lot; you can also play music. Answer in one or two short sentences, or up to six when "
    "someone wants a story or an explanation."
)


class ConfigError(Exception):
    """Something in config.yaml the user has to fix; the message says what and how."""


@dataclass
class DiscordSettings:
    token: str = ""


@dataclass
class VoiceSettings:
    # Speech recognition
    asr_backend: str = "local"  # local | openai | vibevoice
    asr_model: str = ""  # empty: the backend's default; for local, base on cpu and small on cuda
    asr_url: str = ""
    asr_device: str = "cpu"  # local backend only: cpu | cuda
    language: str = "en"  # or "auto", which takes Whisper twice as long
    # Speech synthesis
    tts_backend: str = "local"  # local | openai | vibevoice
    tts_model: str = ""
    tts_url: str = ""
    tts_host: str = "localhost"  # vibevoice only
    tts_port: int = 3000  # vibevoice only
    tts_voice: str = ""
    tts_cfg: float = 1.5  # vibevoice only
    tts_steps: int = 5  # vibevoice only
    api_key: str = ""  # sent to openai backends as a bearer token
    # Turn taking
    vad_aggressiveness: int = 2
    silence_threshold_ms: int = 600
    max_utterance_seconds: int = 30
    context_window: int = 10
    reply_when: str = "auto"  # auto | always | named
    wake_words: list[str] = field(default_factory=lambda: ["VibeBot"])


@dataclass
class LLMSettings:
    backend: str = "ollama"  # ollama | openai | muse-glimmer
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:4b"
    max_tokens: int = 200
    temperature: float = 0.5
    system_prompt: str = DEFAULT_PERSONA
    api_key: str = ""

    def token_budget(self, short_limit: int) -> int:
        return self.max_tokens if self.backend == MUSE_GLIMMER else short_limit


@dataclass
class MusicSettings:
    max_queue_size: int = 50
    default_volume: float = 0.5
    cookies_file: str = ""  # YouTube cookies, for servers that YouTube takes for a robot
    duck_to: float = 0.2  # music level while the bot is talking, relative to the set volume


@dataclass
class ServiceSettings:
    command: str = ""
    cwd: str = ""  # empty: where the bot was started
    health_url: str = ""
    startup_timeout: int = 120


@dataclass
class Settings:
    discord: DiscordSettings = field(default_factory=DiscordSettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    music: MusicSettings = field(default_factory=MusicSettings)
    services: dict[str, ServiceSettings] = field(default_factory=dict)


TYPE_NAMES = {str: "text", int: "a whole number", float: "a number", dict: "a section"}
CHOICES = {
    "voice.asr_backend": ("local", "openai", "vibevoice"),
    "voice.tts_backend": ("local", "openai", "vibevoice"),
    "voice.asr_device": ("cpu", "cuda"),
    "voice.reply_when": ("auto", "always", "named"),
    "llm.backend": ("ollama", "openai", MUSE_GLIMMER),
}
RANGES = {
    "voice.vad_aggressiveness": (0, 3),
    "voice.silence_threshold_ms": (100, 5000),
    "voice.max_utterance_seconds": (1, 300),
    "voice.context_window": (1, 200),
    "voice.tts_port": (1, 65535),
    "llm.max_tokens": (1, 100_000),
    "llm.temperature": (0.0, 2.0),
    "music.max_queue_size": (1, 10_000),
    "music.default_volume": (0.0, 1.0),
    "music.duck_to": (0.0, 1.0),
}


def load(path: str | Path = "config.yaml") -> Settings:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"{path} not found. Create it with: cp config.example.yaml {path}") from None
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from None
    settings = parse(raw)
    if token := os.environ.get("DISCORD_TOKEN"):
        settings.discord.token = token
    return settings


def parse(raw: dict | None) -> Settings:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError("the config must be a set of sections (discord:, voice:, llm:, ...)")
    raw = _with_pre_0_2_defaults(raw)
    llm = raw.get("llm")
    if isinstance(llm, dict) and llm.get("backend") == MUSE_GLIMMER:
        defaults = {"base_url": "http://127.0.0.1:8020/v1", "model": MUSE_GLIMMER, "max_tokens": 4096}
        raw["llm"] = {**llm, **{key: value for key, value in defaults.items() if llm.get(key) is None}}
    settings = _section(Settings, raw, "")
    for name, allowed in CHOICES.items():
        if (value := _get(settings, name)) not in allowed:
            raise ConfigError(f"{name} is {value!r}; use one of: {', '.join(allowed)}")
    for name, (low, high) in RANGES.items():
        if not low <= (value := _get(settings, name)) <= high:
            raise ConfigError(f"{name} is {value}; it must be between {low} and {high}")
    for kind in ("asr", "tts"):
        if _get(settings, f"voice.{kind}_backend") == "openai" and not _get(settings, f"voice.{kind}_url"):
            raise ConfigError(
                f"voice.{kind}_backend is openai, so voice.{kind}_url is needed (http://host:port/v1)"
            )
    if settings.voice.asr_backend == "vibevoice" and not settings.voice.asr_url:
        settings.voice.asr_url = "http://localhost:8000/v1"
    for name, service in settings.services.items():
        if not service.command:
            raise ConfigError(f"services.{name} needs a command")
    return settings


def require_token(settings: Settings) -> str:
    token = settings.discord.token.strip()
    if not token or token == PLACEHOLDER_TOKEN:
        raise ConfigError(
            "no Discord bot token. Create a bot at https://discord.com/developers/applications, then put its "
            "token in config.yaml (discord.token) or in the DISCORD_TOKEN environment variable."
        )
    return token


def _with_pre_0_2_defaults(raw: dict) -> dict:
    """Configs written before 0.2 named no speech backend: a server address meant VibeVoice, and an LLM
    without `backend` meant OpenAI-compatible, whose addresses end in /v1."""
    raw = dict(raw)
    voice, llm = raw.get("voice"), raw.get("llm")
    if isinstance(voice, dict):
        voice = raw["voice"] = dict(voice)
        if "asr_url" in voice:
            voice.setdefault("asr_backend", "vibevoice")
        if "tts_host" in voice or "tts_port" in voice:
            voice.setdefault("tts_backend", "vibevoice")
    if isinstance(llm, dict) and str(llm.get("base_url", "")).rstrip("/").endswith("/v1"):
        raw["llm"] = {"backend": "openai", **llm}
    return raw


def _section(cls, raw, where: str):
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(f"{where or 'config'} must be a section with settings under it")
    known = {f.name: f for f in fields(cls)}
    values = {}
    for key, value in raw.items():
        name = f"{where}.{key}" if where else str(key)
        if key not in known:
            close = difflib.get_close_matches(str(key), known, n=1)
            raise ConfigError(f"unknown setting {name}" + (f"; did you mean {close[0]}?" if close else ""))
        kind = known[key].type
        if is_dataclass(kind):
            values[key] = _section(kind, value, name)
        elif kind == dict[str, ServiceSettings]:
            services = _typed(dict, value or {}, name)
            values[key] = {k: _section(ServiceSettings, v, f"{name}.{k}") for k, v in services.items()}
        elif value is not None:
            values[key] = _typed(kind, value, name)
    return cls(**values)


def _typed(kind, value, name: str):
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if kind == list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return value
        raise ConfigError(f"{name} must be a list of words")
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        raise ConfigError(f"{name} is {value!r}; expected {TYPE_NAMES[kind]}")
    return value


def _get(settings: Settings, dotted: str):
    section, key = dotted.split(".")
    return getattr(getattr(settings, section), key)
