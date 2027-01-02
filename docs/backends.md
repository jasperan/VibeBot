# Other model servers

Recognition, language model and voice are set separately, so you can mix these.

## Language model: vLLM, llama.cpp, LM Studio, ...

Anything with an OpenAI-compatible `/chat/completions` that can stream and call tools. For vLLM, tool calls have to be
switched on:

```bash
vllm serve Qwen/Qwen3.5-4B --port 8010 --enable-auto-tool-choice --tool-call-parser hermes
```

```yaml
llm:
  backend: openai
  base_url: http://localhost:8010/v1
  model: Qwen/Qwen3.5-4B
  # api_key: ""
```

## Language model: Muse-Glimmer

[Muse-Glimmer](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR)
is an opt-in, text-only model. Run it on its own ExLlamaV3 server through TabbyAPI (about 8.7 GB of free GPU memory),
not Ollama or llama.cpp. Add `--served-model-name muse-glimmer --port 8020 --disable-auth true --max-seq-len 32768` to the
model page's TabbyAPI start command, and keep it on `127.0.0.1`, because it has no login. Replace the `llm:` block in `config.yaml`:

```yaml
llm:
  backend: muse-glimmer
  # base_url: http://127.0.0.1:8020/v1
```

No API key is needed for a local server. The preset lets the model think before it speaks and gives it
4,096 tokens by default. Change `base_url` if your server listens elsewhere. Speech settings stay the same.

## Speech over HTTP

`openai` means the `/v1/audio/transcriptions` and `/v1/audio/speech` endpoints. [Speaches](https://github.com/speaches-ai/speaches)
offers both; [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) has the second. Use this to run speech on another machine.

```bash
docker run -d -p 127.0.0.1:8000:8000 ghcr.io/speaches-ai/speaches:latest-cpu
curl -X POST http://localhost:8000/v1/models/Systran/faster-whisper-base.en
curl -X POST http://localhost:8000/v1/models/speaches-ai/Kokoro-82M-v1.0-ONNX
```

```yaml
voice:
  asr_backend: openai
  asr_url: http://localhost:8000/v1
  asr_model: Systran/faster-whisper-base.en
  tts_backend: openai
  tts_url: http://localhost:8000/v1
  tts_model: speaches-ai/Kokoro-82M-v1.0-ONNX
  tts_voice: af_heart
  # api_key: ""
```

The voice has to come back as 24 kHz 16-bit PCM, which is what these servers and OpenAI send for `response_format: pcm`.
Without the `local` extra (`uv sync`) the bot is a much smaller install.

## Microsoft VibeVoice

VibeBot was first written for [VibeVoice](https://github.com/microsoft/VibeVoice).

**Speaking** uses the 0.5B realtime model through VibeVoice's demo server:

```bash
git clone https://github.com/microsoft/VibeVoice.git && cd VibeVoice
uv venv && uv pip install -e ".[streamingtts]" "torch==2.8.0" "torchaudio==2.8.0"   # 2.16 cannot load the voices
uv run --no-sync python demo/vibevoice_realtime_demo.py --model_path microsoft/VibeVoice-Realtime-0.5B --device cuda --port 3000
```

```yaml
voice:
  tts_backend: vibevoice
  tts_host: localhost
  tts_port: 3000
  tts_voice: Carter      # or Davis, Emma, Frank, Grace, Mike
```

The demo server listens on all network interfaces and has no password, so keep the port behind a firewall. It answers one request
at a time.

**Hearing** uses the 7B recognition model through its
[vLLM plugin](https://github.com/microsoft/VibeVoice/blob/main/docs/vibevoice-vllm-asr.md). It wants a large GPU to itself.

```yaml
voice:
  asr_backend: vibevoice
  asr_url: http://localhost:8000/v1
```

## Letting the bot start them

Servers listed under `services` are started by the first `/listen`, with the bot waiting until `health_url` answers, and
stopped when it leaves the last call or exits. `vibebot check` and `vibebot talk` start and stop them too. One that is already running is used as it is. Output goes to
`~/.cache/vibebot/logs/<name>.log`.

```yaml
services:
  tts:
    command: ".venv/bin/python demo/vibevoice_realtime_demo.py --model_path microsoft/VibeVoice-Realtime-0.5B --device cuda --port 3000"
    cwd: /path/to/VibeVoice
    health_url: http://localhost:3000/config
    startup_timeout: 300
```
