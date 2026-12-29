# Keeping it running

Run `uv run vibebot check` by hand first; both ways below then only have to start what already works.

## systemd

Save this as `~/.config/systemd/user/vibebot.service`, with your path:

```ini
[Unit]
Description=VibeBot
After=network-online.target

[Service]
WorkingDirectory=%h/VibeBot
ExecStart=%h/VibeBot/.venv/bin/vibebot
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
```

```bash
systemctl --user enable --now vibebot
loginctl enable-linger            # keep it running when you are not logged in
journalctl --user -u vibebot -f   # its log
```

## Docker

The image has everything but the language model and the settings. With Ollama on the same machine:

```bash
docker build -t vibebot .
mkdir -p ~/.cache                 # the speech models are kept here
docker run -d --name vibebot --restart unless-stopped --network host --user "$(id -u):$(id -g)" \
  -v "$PWD/config.yaml:/app/config.yaml:ro" -v "$HOME/.cache:/cache" vibebot
docker logs -f vibebot
```

`docker run --rm ... vibebot check` tests the setup from inside the container. Speech recognition runs on the CPU there.

## Updating

YouTube changes often and `yt-dlp` follows. In a clone, `uv lock --upgrade-package yt-dlp && uv sync --extra local`; for
Docker, run the same `uv lock` and build the image again.
