"""Streaming chat with tool calls, for Ollama and for OpenAI-compatible servers."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field

import httpx

from vibebot.config import MUSE_GLIMMER, LLMSettings
from vibebot.errors import BackendError, responds

LOAD_TIMEOUT = 300  # reading a model from disk into the GPU
FIRST_TIMEOUT = 45  # seconds to the first word
NEXT_TIMEOUT = 15  # and between words
MUSE_TIMEOUT = 600
CONTEXT_TOKENS = 8192  # Ollama would otherwise cut long conversations at 4096


@dataclass
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)


class ChatModel:
    def __init__(self, settings: LLMSettings):
        self._settings = settings
        self._muse = settings.backend == MUSE_GLIMMER
        self._url = settings.base_url.rstrip("/")
        if settings.backend == "ollama":
            self._url = self._url.removesuffix("/v1")
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        timeout = MUSE_TIMEOUT if self._muse else LOAD_TIMEOUT
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5), headers=headers)
        # vLLM switches Qwen's thinking off with this; some other servers reject unknown fields.
        self._template_options = {} if self._muse else {"chat_template_kwargs": {"enable_thinking": False}}
        self.name = f"{settings.model} at {self._url}"

    async def stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        patience: float | None = None,
    ) -> AsyncIterator[str | ToolCall]:
        """Yields text as it is generated, and tool calls once they are complete.

        Earlier tool use goes into `messages` as {"role": "assistant", "tool_calls": [ToolCall, ...]} followed
        by one {"role": "tool", "name": ..., "content": ...} per call.
        """
        limit = max_tokens or self._settings.max_tokens
        if patience is None:
            patience = MUSE_TIMEOUT if self._muse else FIRST_TIMEOUT
        parts = self._ollama if self._settings.backend == "ollama" else self._openai
        try:
            async with aclosing(parts(messages, tools, limit)) as stream:
                while True:
                    async with asyncio.timeout(patience):
                        part = await anext(stream, None)
                    if part is None:
                        return
                    yield part
                    patience = MUSE_TIMEOUT if self._muse else NEXT_TIMEOUT
        except TimeoutError:
            raise BackendError(f"the language model at {self._url} has stopped answering") from None
        except httpx.HTTPError as e:
            raise BackendError(
                f"the language model is not answering at {self._url} ({type(e).__name__})"
            ) from e
        except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as e:
            raise BackendError(f"unexpected reply from the language model at {self._url}: {e!r}") from e

    async def complete(self, messages: list[dict], **options) -> str:
        return "".join([part async for part in self.stream(messages, **options) if isinstance(part, str)])

    async def warm_up(self) -> None:
        await self.complete(
            [{"role": "user", "content": "Hi"}],
            max_tokens=self._settings.token_budget(1),
            patience=None if self._muse else LOAD_TIMEOUT,
        )

    async def is_up(self) -> bool:
        path = "/api/version" if self._settings.backend == "ollama" else "/models"
        return await responds(self._http, self._url + path)

    async def close(self) -> None:
        await self._http.aclose()

    async def _ollama(self, messages, tools, limit) -> AsyncIterator[str | ToolCall]:
        request = {
            "model": self._settings.model,
            "messages": [_for_ollama(m) for m in messages],
            "think": False,
            "keep_alive": "30m",
            "options": {
                "num_predict": limit,
                "temperature": self._settings.temperature,
                "num_ctx": CONTEXT_TOKENS,
            },
        }
        if tools:
            request["tools"] = tools
        async with self._http.stream("POST", f"{self._url}/api/chat", json=request) as response:
            await self._check(response)
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise BackendError(f"the language model failed: {event['error']}")
                message = event.get("message") or {}
                if message.get("content"):
                    yield message["content"]
                for call in message.get("tool_calls") or []:
                    yield ToolCall(call["function"]["name"], call["function"].get("arguments") or {})

    async def _openai(self, messages, tools, limit) -> AsyncIterator[str | ToolCall]:
        request = {
            "model": self._settings.model,
            "messages": _for_openai(messages),
            "max_tokens": limit,
            "stream": True,
        }
        if self._muse:
            request["reasoning_effort"] = "low"
        else:
            request.update(temperature=self._settings.temperature, **self._template_options)
        if tools:
            request |= {"tools": tools, "tool_choice": "auto"}
        calls: dict[int, dict] = {}
        visible = False
        finish_reason = None
        async with self._http.stream("POST", f"{self._url}/chat/completions", json=request) as response:
            rejected = response.status_code in (400, 422) and bool(self._template_options)
            if rejected and "chat_template_kwargs" in (await response.aread()).decode(errors="replace"):
                self._template_options = {}
            else:
                await self._check(response)
                async for line in response.aiter_lines():
                    if not line.startswith("data:") or (data := line[5:].strip()) == "[DONE]":
                        continue
                    event = json.loads(data)
                    if "error" in event:
                        raise BackendError(f"the language model failed: {event['error']}")
                    if not event.get("choices"):
                        continue
                    choice = event["choices"][0]
                    finish_reason = choice.get("finish_reason") or finish_reason
                    delta = choice.get("delta") or {}
                    if text := delta.get("content"):
                        visible = visible or bool(text.strip())
                        yield text
                    for piece in delta.get("tool_calls") or []:
                        call = calls.setdefault(piece.get("index", 0), {"name": "", "arguments": ""})
                        function = piece.get("function") or {}
                        call["name"] += function.get("name") or ""
                        call["arguments"] += function.get("arguments") or ""
                if self._muse:
                    if finish_reason == "length" and (not visible or calls):
                        raise BackendError(f"Muse-Glimmer reached llm.max_tokens ({limit}); raise the limit")
                    if not visible and not calls:
                        raise BackendError("Muse-Glimmer gave an empty answer")
                for call in calls.values():
                    yield ToolCall(call["name"], _arguments(call["arguments"]))
                return
        async for part in self._openai(messages, tools, limit):
            yield part

    async def _check(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        body = (await response.aread()).decode(errors="replace")
        try:
            error = json.loads(body)["error"]
            body = error["message"] if isinstance(error, dict) else error
        except (ValueError, KeyError, TypeError):
            pass
        hint = ""
        if response.status_code == 404 and self._settings.backend == "ollama":
            hint = f" (try: ollama pull {self._settings.model})"
        raise BackendError(f"the language model said: {str(body)[:200] or response.status_code}{hint}")


def _arguments(text: str) -> dict:
    """Small models sometimes write broken JSON; the tool then complains about what is missing."""
    try:
        arguments = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    return arguments if isinstance(arguments, dict) else {}


def _for_ollama(message: dict) -> dict:
    if message["role"] == "tool":
        return {"role": "tool", "tool_name": message["name"], "content": message["content"]}
    if "tool_calls" in message:
        calls = [{"function": {"name": c.name, "arguments": c.arguments}} for c in message["tool_calls"]]
        return {**message, "tool_calls": calls}
    return message


def _for_openai(messages: list[dict]) -> list[dict]:
    """Here every call needs an id, which its result refers to."""
    out, pending, count = [], [], 0
    for message in messages:
        if message["role"] == "tool":
            message = {"role": "tool", "tool_call_id": pending.pop(0), "content": message["content"]}
        elif "tool_calls" in message:
            calls = []
            for call in message["tool_calls"]:
                count += 1
                pending.append(f"call_{count}")
                function = {"name": call.name, "arguments": json.dumps(call.arguments)}
                calls.append({"id": pending[-1], "type": "function", "function": function})
            message = {**message, "tool_calls": calls}
        out.append(message)
    return out
