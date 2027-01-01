"""Claude를 2층에 잇는다. anthropic 패키지가 필요하다: pip install -e ".[claude]"

키는 환경변수(ANTHROPIC_API_KEY)나 `ant auth login`에서 SDK가 직접 읽는다. 이 코드는 키를 만지지 않는다.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import anthropic
from anthropic.types.beta import BetaMessage

from app.tutor.models import History, ModelTurn, ToolCall, ToolResult, ToolSpec, TutorError, Usage

DEFAULT_MODEL = "claude-opus-5-6"
MAX_TOKENS = 16_000
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeModel:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str = "low",
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        self.name = model
        self._effort = effort
        try:
            self._client = client or anthropic.AsyncAnthropic(max_retries=1)
        except anthropic.AnthropicError as exc:
            raise TutorError(f"Claude를 준비하지 못했습니다: {exc}") from exc

    def open(self, system: str, tools: Sequence[ToolSpec]) -> ClaudeTalk:
        return ClaudeTalk(self._client, self.name, self._effort, system, tools)

    async def close(self) -> None:
        await self._client.close()


class ClaudeTalk(History):
    """생각 블록까지 받은 그대로 뒤에 붙이기만 한다. 앞부분을 고치면 API가 거절한다."""

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        model: str,
        effort: str,
        system: str,
        tools: Sequence[ToolSpec],
    ) -> None:
        super().__init__()
        self._client = client
        self._request: dict[str, Any] = {
            "model": model,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "tools": [
                {"name": tool.name, "description": tool.about, "input_schema": tool.schema}
                for tool in tools
            ],
            "output_config": {"effort": effort},
            "cache_control": {"type": "ephemeral"},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    async def send(self, text: str = "", results: Sequence[ToolResult] = ()) -> ModelTurn:
        content: list[dict[str, Any]] = [
            {
                "type": "tool_result",
                "tool_use_id": result.call.id,
                "content": result.content,
                "is_error": result.failed,
            }
            for result in results
        ]
        if text:
            content.append({"type": "text", "text": text})
        asked = {"role": "user", "content": content}
        answer = await self._ask([*self.messages, asked])
        if answer.stop_reason not in ("end_turn", "tool_use"):
            raise TutorError(_STOPPED.get(answer.stop_reason or "", "모델이 답을 끝내지 못했습니다."))
        self.messages += [asked, {"role": "assistant", "content": answer.content}]
        used = answer.usage
        cached = used.cache_read_input_tokens or 0
        return ModelTurn(
            text="\n".join(block.text for block in answer.content if block.type == "text"),
            calls=tuple(
                ToolCall(block.id, block.name, dict(block.input))
                for block in answer.content
                if block.type == "tool_use"
            ),
            usage=Usage(
                used.input_tokens + cached + (used.cache_creation_input_tokens or 0),
                used.output_tokens,
                cached,
            ),
        )

    async def _ask(self, messages: list[Any]) -> BetaMessage:
        try:
            answer: BetaMessage = await self._client.beta.messages.create(
                **self._request, messages=messages
            )
        except anthropic.AuthenticationError as exc:
            raise TutorError("Claude의 키가 없거나 맞지 않습니다.") from exc
        except anthropic.NotFoundError as exc:
            raise TutorError(f"Claude에 없는 모델입니다: {self._request['model']}") from exc
        except anthropic.RateLimitError as exc:
            raise TutorError("Claude의 사용 한도를 넘었습니다. 잠시 뒤에 다시 물어보세요.") from exc
        except anthropic.APIStatusError as exc:
            raise TutorError(f"Claude가 요청을 거절했습니다({exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise TutorError("Claude에 연결하지 못했습니다. 인터넷을 확인하세요.") from exc
        except (anthropic.AnthropicError, TypeError) as exc:  # 키가 전혀 없으면 보내기 전에 실패한다
            raise TutorError("Claude의 키를 찾지 못했습니다.") from exc
        return answer


_STOPPED = {
    "refusal": "모델이 이 질문에는 답하지 않았습니다.",
    "max_tokens": "답이 너무 길어 끝나지 않았습니다.",
}
