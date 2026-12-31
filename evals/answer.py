"""채점 대상인 코치의 답을 담는 형식.

제품의 출력 형식이 바뀌어도 adapter.py만 고치면 되도록, 채점기는 이 형식만 읽는다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class LedGroup:
    role: str
    color: str
    squares: tuple[str, ...]


@dataclass(frozen=True)
class Evidence:
    """코치가 유불리의 근거로 든 항목 하나."""

    concept: str  # 정답지의 개념 이름으로 옮긴 것. 옮길 수 없으면 제품의 이름 그대로다
    side: str  # 특징을 가진 쪽
    favors: str  # 이득을 보는 쪽
    metrics: dict[str, float] = field(default_factory=dict)
    leds: tuple[LedGroup, ...] = ()
    blockers: tuple[str, ...] = ()
    demo: tuple[str, ...] = ()
    demo_fen: str | None = None  # 시연을 시작하는 국면. 한 수 쉰 국면일 수 있다
    plan_aligned: bool | None = None
    subject: str | None = None  # 코치가 주인공으로 든 기물의 칸
    others: tuple[str, ...] = ()  # 함께 든 상대 기물의 칸
    aimed: tuple[str, ...] = ()  # 화력이 꽂힌다고 한 칸. 공격 수와 수비 수는 첫 칸에서 센 값이다

    @property
    def squares(self) -> frozenset[str]:
        return frozenset(s for group in self.leds for s in group.squares)


@dataclass(frozen=True)
class Spoken:
    """사용자가 들은 한 문장과, 그때 판에서 일어난 일."""

    text: str
    squares: tuple[str, ...]  # 켜진 LED
    move: str | None
    fen_before: str
    fen_after: str


@dataclass(frozen=True)
class Answer:
    question: str
    layer: int | None
    concept: str | None  # 지금 설명 중인 개념
    severity: str | None
    favored: str | None
    kind: str | None  # equal | evidence | dynamic_line_only
    evidence: tuple[Evidence, ...] = ()  # 유리한 쪽의 근거. 우선순위 순서
    active: Evidence | None = None  # 이번 턴에 설명한 근거
    spoken: tuple[Spoken, ...] = ()
    error: str | None = None

    @property
    def text(self) -> str:
        return " ".join(line.text for line in self.spoken if line.text)

    @property
    def lit(self) -> frozenset[str]:
        return frozenset(s for line in self.spoken for s in line.squares)

    @property
    def demo(self) -> tuple[str, ...]:
        return tuple(line.move for line in self.spoken if line.move is not None)

    @property
    def demo_fen(self) -> str | None:
        return next((line.fen_before for line in self.spoken if line.move is not None), None)

    @property
    def concepts(self) -> tuple[str, ...]:
        """근거로 든 개념. 우선순위 순서이고, 수순으로만 기울었다고 했으면 dynamic이다."""
        found = tuple(dict.fromkeys(e.concept for e in self.evidence))
        if self.kind == "dynamic_line_only":
            return ("dynamic", *(c for c in found if c != "dynamic"))
        if self.kind == "equal" and not found:
            return ("equal",)
        return found

    def dump(self) -> dict[str, Any]:
        return asdict(self)
