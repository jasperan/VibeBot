"""The model clients against small servers that answer like the real ones."""

import asyncio
import json
import os
import sys

import pytest
from aiohttp import web

from vibebot import asr, config, tts
from vibebot.config import LLMSettings, ServiceSettings, VoiceSettings
from vibebot.errors import BackendError
from vibebot.llm import ChatModel, ToolCall
from vibebot.services import Services

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture
async def serve():
    runners = []

    async def start(**routes) -> str:
        app = web.Application()
        for name, handler in routes.items():
            app.router.add_route("*", "/" + name.replace("__", "/"), handler)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        runners.append(runner)
        return f"127.0.0.1:{runner.addresses[0][1]}"

    yield start
    for runner in runners:
        await runner.cleanup()


async def collect(stream) -> list:
    return [part async for part in stream]


async def test_ollama_streams_text_and_tool_calls(serve):
    requests = []

    async def chat(request):
        requests.append(await request.json())
        lines = [
            {"message": {"content": "Put"}},
            {"message": {"content": "ting it on."}},
            {"message": {"tool_calls": [{"function": {"name": "play_music", "arguments": {"query": "x"}}}]}},
            {"message": {"content": ""}, "done": True},
        ]
        return web.Response(text="\n".join(map(json.dumps, lines)))

    host = await serve(api__chat=chat)
    model = ChatModel(LLMSettings(base_url=f"http://{host}/v1", model="m"))
    assert await collect(model.stream(MESSAGES, [{"type": "function"}])) == [
        "Put", "ting it on.", ToolCall("play_music", {"query": "x"}),
    ]  # fmt: skip
    assert requests[0]["think"] is False
    assert requests[0]["options"] == {"num_predict": 200, "temperature": 0.5, "num_ctx": 8192}


async def test_openai_streams_tool_calls_in_pieces_and_drops_options_a_server_rejects(serve):
    requests = []

    async def chat(request):
        body = await request.json()
        requests.append(body)
        if "chat_template_kwargs" in body:
            return web.json_response({"error": {"message": "Unknown field chat_template_kwargs"}}, status=400)

        def call(**function):
            return {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": function}]}}]}

        events = [
            {"choices": [{"delta": {"role": "assistant", "content": "On it."}}]},
            call(name="set_volume", arguments=""),
            call(arguments='{"per'),
            call(arguments='cent": 30}'),
            {"choices": []},
        ]
        return web.Response(text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")

    host = await serve(v1__chat__completions=chat)
    model = ChatModel(LLMSettings(backend="openai", base_url=f"http://{host}/v1", model="m"))
    expected = ["On it.", ToolCall("set_volume", {"percent": 30})]
    assert await collect(model.stream(MESSAGES)) == expected
    assert await collect(model.stream(MESSAGES)) == expected
    assert ["chat_template_kwargs" in r for r in requests] == [True, False, False]


def test_muse_glimmer_is_opt_in_and_uses_the_configured_url():
    assert config.parse(None).llm == LLMSettings()
    assert config.parse(None).llm.token_budget(10) == 10
    settings = config.parse({"llm": {"backend": "muse-glimmer"}})
    assert settings.llm.base_url == "http://127.0.0.1:8020/v1"
    assert settings.llm.model == "muse-glimmer"
    assert settings.llm.max_tokens == 4096
    assert settings.voice == VoiceSettings()
    override = config.parse({"llm": {"backend": "muse-glimmer", "base_url": "http://127.0.0.1:18020/v1"}})
    assert override.llm.base_url == "http://127.0.0.1:18020/v1"


async def test_muse_glimmer_streams_only_visible_text_and_reports_token_exhaustion(serve):
    requests = []

    async def chat(request):
        body = await request.json()
        requests.append(body)
        assert "Authorization" not in request.headers
        assert body.keys() == {"model", "messages", "max_tokens", "stream", "reasoning_effort"}
        assert body["model"] == "muse-glimmer"
        assert body["reasoning_effort"] == "low"
        assert body["stream"] is True
        events = [{"delta": {"reasoning_content": "Private thoughts", "content": None}}]
        if body["max_tokens"] == 1:
            events.append({"delta": {}, "finish_reason": "length"})
        else:
            events.extend([{"delta": {"content": "Forty"}}, {"delta": {"content": "-two."}}])
            events.append({"delta": {}, "finish_reason": "stop"})
        return web.Response(
            text="".join(f"data: {json.dumps({'choices': [event]})}\n\n" for event in events)
            + "data: [DONE]\n\n",
            content_type="text/event-stream",
        )

    host = await serve(v1__chat__completions=chat)
    settings = config.parse({"llm": {"backend": "muse-glimmer", "base_url": f"http://{host}/v1"}})
    model = ChatModel(settings.llm)
    try:
        await model.warm_up()
        assert await collect(model.stream(MESSAGES)) == ["Forty", "-two."]
        assert await model.complete(MESSAGES, max_tokens=settings.llm.token_budget(10)) == "Forty-two."
        with pytest.raises(BackendError, match=r"Muse-Glimmer reached llm.max_tokens \(1\); raise the limit"):
            await model.complete(MESSAGES, max_tokens=1)
        assert [r["max_tokens"] for r in requests] == [4096, 4096, 4096, 1]
    finally:
        await model.close()


async def test_earlier_tool_use_is_written_the_way_each_server_expects(serve):
    requests = []

    async def chat(request):
        requests.append((await request.json())["messages"])
        return web.Response(text="")

    earlier = [
        {"role": "assistant", "content": "", "tool_calls": [ToolCall("play_music", {"query": "x"})]},
        {"role": "tool", "name": "play_music", "content": "Playing x."},
    ]
    host = await serve(api__chat=chat, v1__chat__completions=chat)
    await collect(ChatModel(LLMSettings(base_url=f"http://{host}")).stream(earlier))
    await collect(ChatModel(LLMSettings(backend="openai", base_url=f"http://{host}/v1")).stream(earlier))
    ollama, openai = requests
    assert ollama[0]["tool_calls"] == [{"function": {"name": "play_music", "arguments": {"query": "x"}}}]
    assert ollama[1] == {"role": "tool", "tool_name": "play_music", "content": "Playing x."}
    [call] = openai[0]["tool_calls"]
    assert call["function"] == {"name": "play_music", "arguments": '{"query": "x"}'}
    assert openai[1] == {"role": "tool", "tool_call_id": call["id"], "content": "Playing x."}


async def test_language_model_problems_say_what_to_do(serve):
    async def missing(request):
        return web.json_response({"error": "model 'm' not found"}, status=404)

    host = await serve(api__chat=missing)
    with pytest.raises(BackendError, match="model 'm' not found .*ollama pull m"):
        await ChatModel(LLMSettings(base_url=f"http://{host}", model="m")).warm_up()
    with pytest.raises(BackendError, match="not answering at http://127.0.0.1:9"):
        await ChatModel(LLMSettings(base_url="http://127.0.0.1:9")).warm_up()

    async def garbage(request):
        return web.Response(text="<html>")

    host = await serve(api__chat=garbage)
    with pytest.raises(BackendError, match="unexpected reply"):
        await ChatModel(LLMSettings(base_url=f"http://{host}")).warm_up()


async def test_openai_speech_servers(serve):
    async def transcriptions(request):
        form = await request.post()
        assert form["file"].file.read()[:4] == b"RIFF"
        return web.json_response({"text": f" {form['model']} {form['language']} "})

    async def speech(request):
        body = await request.json()
        if body["voice"] == "nobody":
            return web.json_response({"error": "no such voice"}, status=400)
        assert body["response_format"] == "pcm"
        assert request.headers["Authorization"] == "Bearer key"
        return web.Response(body=b"\1\0" * 10)

    host = await serve(v1__audio__transcriptions=transcriptions, v1__audio__speech=speech)
    settings = VoiceSettings(
        asr_backend="openai", asr_url=f"http://{host}/v1", asr_model="whisper", language="es",
        tts_backend="openai", tts_url=f"http://{host}/v1/", api_key="key",
    )  # fmt: skip
    assert await asr.create(settings).transcribe(bytes(3200)) == "whisper es"
    assert b"".join(await collect(tts.create(settings).synthesise("Hi"))) == b"\1\0" * 10
    settings.tts_voice = "nobody"
    with pytest.raises(BackendError, match="no such voice"):
        await collect(tts.create(settings).synthesise("Hi"))


async def test_vibevoice_asr(serve):
    async def chat(request):
        body = await request.json()
        assert body["model"] == "vibevoice"
        audio, prompt = body["messages"][1]["content"]
        assert audio["audio_url"]["url"].startswith("data:audio/wav;base64,")
        assert prompt["text"].startswith("This is a 1.00 seconds audio, with extra info: VibeBot")
        content = json.dumps([{"Start": 0, "End": 1, "Speaker": 0, "Content": "Hello."}])
        return web.json_response({"choices": [{"message": {"content": content}}]})

    host = await serve(v1__chat__completions=chat)
    client = asr.create(VoiceSettings(asr_backend="vibevoice", asr_url=f"http://{host}/v1"))
    assert await client.transcribe(bytes(32000)) == "Hello."


async def test_vibevoice_tts_finds_the_voice_and_waits_while_the_server_is_busy(serve):
    voices, attempts = ["en-Carter_man", "en-Emma_woman"], []

    async def server_config(request):
        return web.json_response({"voices": voices, "default_voice": voices[0]})

    async def stream(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        attempts.append(request.query["voice"])
        if len(attempts) == 1:
            await ws.send_json({"type": "log", "event": "backend_busy", "data": {}})
            await ws.close(code=1013)
        else:
            await ws.send_json({"type": "log", "event": "model_progress", "data": {}})
            await ws.send_bytes(b"\1\0")
            await ws.close()
        return ws

    host, port = (await serve(config=server_config, stream=stream)).split(":")
    settings = VoiceSettings(tts_backend="vibevoice", tts_host=host, tts_port=int(port), tts_voice="Emma")
    assert await collect(tts.create(settings).synthesise("Hi")) == [b"\1\0"]
    assert attempts == ["en-Emma_woman"] * 2
    settings.tts_voice = "Zoe"
    with pytest.raises(BackendError, match="no voice 'Zoe'; it has: en-Carter_man"):
        await collect(tts.create(settings).synthesise("Hi"))


# -- services --------------------------------------------------------------------------------------


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return tmp_path / "vibebot"


async def test_a_service_and_its_children_are_started_and_stopped(cache, tmp_path, unused_tcp_port):
    # The shell starts a second process, like vLLM's launcher does
    child = tmp_path / "child.pid"
    service = ServiceSettings(
        command=f"sleep 300 & echo $! > {child}; {sys.executable} -m http.server {unused_tcp_port} --bind 127.0.0.1",
        health_url=f"http://127.0.0.1:{unused_tcp_port}/",
    )
    services = Services({"llm": service})
    await services.start()
    process = services.process("llm")
    await services.start()
    assert services.process("llm") is process

    other = Services({"llm": service})  # already running: used, not started twice, and not stopped by us
    await other.start()
    await other.stop()
    assert process.poll() is None

    await services.stop()
    for pid in (process.pid, int(child.read_text())):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


async def test_a_service_that_dies_is_reported_at_once_with_its_log(cache, unused_tcp_port):
    url = f"http://127.0.0.1:{unused_tcp_port}/"
    services = Services({"asr": ServiceSettings("echo no GPU here; exit 3", health_url=url)})
    async with asyncio.timeout(10):
        with pytest.raises(BackendError, match="asr stopped with exit code 3; see .*asr.log"):
            await services.start()
    assert (cache / "logs" / "asr.log").read_text() == "no GPU here\n"
