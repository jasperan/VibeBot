#!/bin/bash
# Installs the dependencies into .venv and creates config.yaml. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null; then
    echo "uv is missing. Install it first: https://docs.astral.sh/uv/getting-started/installation/" >&2
    exit 1
fi
uv sync --extra local

if [ ! -f config.yaml ]; then
    install -m 600 config.example.yaml config.yaml
    echo "Created config.yaml."
fi
if ! command -v ffmpeg >/dev/null; then
    echo "FFmpeg is missing: apt install ffmpeg, or brew install ffmpeg opus"
fi
echo "Next: put your bot token in config.yaml, then run  uv run vibebot check"
