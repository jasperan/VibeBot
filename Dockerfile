FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libopus0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_LINK_MODE=copy XDG_CACHE_HOME=/cache
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra local --no-install-project --no-cache
COPY README.md LICENSE ./
COPY src src
RUN uv sync --frozen --no-dev --extra local --no-editable --no-cache
ENTRYPOINT ["/app/.venv/bin/vibebot"]
