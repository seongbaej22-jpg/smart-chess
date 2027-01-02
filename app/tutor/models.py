"""모델을 바꿔 끼우는 자리. 회사마다 다른 것은 이 약속 뒤에만 있다."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class TutorError(RuntimeError):
    """2층이 답하지 못했다. 1층이 대신 답한다. 글은 사용자에게 그대로 보여 준다."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    about: str
    schema: Mapping[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call: ToolCall
    content: str
    failed: bool = False


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0  # input_tokens 가운데 싸게 다시 읽은 몫

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cached_tokens + other.cached_tokens,
        )


@dataclass(frozen=True)
class ModelTurn:
    """모델이 한 번 답한 것. calls가 있으면 그 결과를 돌려줘야 이어서 말한다."""

    text: str = ""
    calls: tuple[ToolCall, ...] = ()
    usage: Usage = Usage()


class TutorTalk(Protocol):
    """대화 하나. 주고받은 것은 회사마다 모양이 달라 각자 기억한다."""

    async def send(self, text: str = "", results: Sequence[ToolResult] = ()) -> ModelTurn:
        """앞서 부른 도구의 결과와 새 말을 함께 보낸다. 실패하거나 취소되면 기억은 부르기 전 그대로다."""
        ...

    def mark(self) -> int:
        """지금까지의 길이. 답을 마치지 못한 질문을 rewind()로 지울 때 쓴다."""
        ...

    def rewind(self, mark: int) -> None: ...

    def condense(self, mark: int, brief: Callable[[str, str], str]) -> None:
        """끝난 질문의 긴 기록을 줄인다. brief는 말한 쪽("user", "tool")과 글을 받아 줄인 글을 준다."""
        ...


class TutorModel(Protocol):
    @property
    def name(self) -> str: ...

    def open(self, system: str, tools: Sequence[ToolSpec]) -> TutorTalk: ...

    async def close(self) -> None: ...


class History:
    """send()가 끝난 뒤에만 늘어나는 기억."""

    def __init__(self) -> None:
        self.messages: list[Any] = []

    def mark(self) -> int:
        return len(self.messages)

    def rewind(self, mark: int) -> None:
        del self.messages[mark:]

    def condense(self, mark: int, brief: Callable[[str, str], str]) -> None:
        """기본은 그대로 둔다. 지난 기록을 고치면 거절하는 모델도 있다."""
