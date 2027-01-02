"""OpenAI 호환 주소(/chat/completions)에 잇는다. ChatGPT, Gemini, Ollama와 llama.cpp가 모두 이 모양을 받는다."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from app.tutor.models import History, ModelTurn, ToolCall, ToolResult, ToolSpec, TutorError, Usage

RETRY_S = 3.0  # 붐빌 때 처음 쉬는 시간. 다시 막히면 두 배씩 늘린다
RETRIES = 4
MAX_PAUSE_S = 65.0  # 1분에 몇 번이라는 한도는 이 안에 풀린다. 더 기다리라고 하면 하루 한도라서 바로 알린다
_RETRY_DELAY = re.compile(r'"retryDelay"\s*:\s*"([\d.]+)s"')


class OpenAiModel:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
        *,
        effort: str = "",
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = model
        self._effort = effort  # 생각하는 깊이. 받지 않는 모델도 있어 정했을 때만 보낸다
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=httpx.Timeout(timeout_s, connect=5.0),
            transport=transport,
        )

    def open(self, system: str, tools: Sequence[ToolSpec]) -> OpenAiTalk:
        return OpenAiTalk(self._http, self.name, system, tools, self._effort)

    async def close(self) -> None:
        await self._http.aclose()


class OpenAiTalk(History):
    def __init__(
        self,
        http: httpx.AsyncClient,
        model: str,
        system: str,
        tools: Sequence[ToolSpec],
        effort: str = "",
    ) -> None:
        super().__init__()
        self._http = http
        self._system = {"role": "system", "content": system}
        self._request: dict[str, Any] = {
            "model": model,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name, "description": tool.about, "parameters": tool.schema,
                    },
                }
                for tool in tools
            ],
        }  # fmt: skip
        if effort:
            self._request["reasoning_effort"] = effort

    async def send(self, text: str = "", results: Sequence[ToolResult] = ()) -> ModelTurn:
        asked: list[dict[str, Any]] = [
            {"role": "tool", "tool_call_id": result.call.id, "content": result.content}
            for result in results
        ]
        if text:
            asked.append({"role": "user", "content": text})
        body = await self._ask([self._system, *self.messages, *asked])
        try:
            answer = body["choices"][0]["message"]
            calls = tuple(
                ToolCall(call["id"], call["function"]["name"], _arguments(call["function"]["arguments"]))
                for call in answer.get("tool_calls") or ()
            )
            used = body.get("usage") or {}
            usage = Usage(
                used.get("prompt_tokens") or 0,
                used.get("completion_tokens") or 0,
                (used.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            )
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise TutorError("모델의 답을 읽지 못했습니다.") from exc
        self.messages += [*asked, _kept(answer)]
        return ModelTurn(answer.get("content") or "", calls, usage)

    def condense(self, mark: int, brief: Callable[[str, str], str]) -> None:
        """모델이 쓴 것은 건드리지 않는다. 서명이나 생각이 빠지면 다음 요청을 거절하는 모델이 있다."""
        for message in self.messages[mark:]:
            if message["role"] in ("user", "tool"):
                message["content"] = brief(message["role"], message["content"])

    async def _ask(self, messages: list[Any]) -> Any:
        try:
            body = {**self._request, "messages": messages}
            response = await self._http.post("chat/completions", json=body)
            for tried in range(RETRIES):
                if (pause := _pause(response, tried)) is None:
                    break
                await asyncio.sleep(pause)
                response = await self._http.post("chat/completions", json=body)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise TutorError(_used_up(exc.response) or _problem(exc.response.status_code)) from exc
        except httpx.TimeoutException as exc:
            raise TutorError("모델이 붐벼서 제때 답하지 않았습니다. 잠시 뒤에 다시 물어보세요.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise TutorError("모델에 연결하지 못했습니다. 인터넷과 주소를 확인하세요.") from exc


def _arguments(text: str) -> dict[str, Any]:
    """깨진 JSON이면 빈 값을 준다. 도구가 무엇이 빠졌는지 모델에게 알려 다시 부르게 한다."""
    try:
        found = json.loads(text or "{}")
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def _kept(answer: dict[str, Any]) -> dict[str, Any]:
    """다음 요청에 되돌려 보낼 모델의 답. 모르는 칸도 뜻이 있을 수 있어 남기고, 빈 칸만 뺀다.

    Gemini는 extra_content의 서명을, DeepSeek은 reasoning_content를 되돌려 받지 못하면 거절한다.
    """
    kept = {key: value for key, value in answer.items() if value is not None}
    return kept if kept.get("tool_calls") else {"content": "", **kept}


def _pause(response: httpx.Response, tried: int) -> float | None:
    """다시 묻기 전에 쉴 시간. 기다려도 풀리지 않을 일이면 None."""
    grown: float = RETRY_S * 2**tried
    if response.status_code in (502, 503, 504):
        return grown
    if response.status_code != 429 or _daily(response) or "insufficient_quota" in response.text:
        return None
    pause = _told_pause(response)  # 얼마나 쉬라는 말이 없는 곳도 많다
    return grown if pause is None else pause + 0.5


def _told_pause(response: httpx.Response) -> float | None:
    told = _RETRY_DELAY.search(response.text)  # Gemini는 본문에, 다른 곳은 머리말에 적는다
    try:
        return float(told[1] if told else response.headers.get("retry-after", ""))
    except ValueError:
        return None


def _daily(response: httpx.Response) -> bool:
    pause = _told_pause(response)
    return "PerDay" in response.text or "per day" in response.text or (pause is not None and pause > MAX_PAUSE_S)


def _used_up(response: httpx.Response) -> str:
    """하루 한도를 다 썼으면 언제 풀리는지까지 알린다."""
    if response.status_code != 429 or not _daily(response):
        return ""
    minutes = round((_told_pause(response) or 0) / 60)
    when = f" {minutes // 60}시간 {minutes % 60}분쯤 뒤에 풀립니다." if minutes else ""
    return f"모델의 하루 사용 한도를 다 썼습니다.{when}"


def _problem(status: int) -> str:
    if status in (401, 403):
        return "모델의 키가 없거나 맞지 않습니다."
    if status == 404:
        return "모델 이름이나 주소가 맞지 않습니다."
    if status == 429:
        return "모델의 사용 한도를 넘었습니다. 잠시 뒤에 다시 물어보세요."
    return f"모델이 요청을 거절했습니다({status})."
