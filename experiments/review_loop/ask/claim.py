"""대화의 한마디를 나타내는 하나의 모양.

코치의 설명도 사람의 반문도 "이 판에서 이 수를 두면, 상대가 이렇게 받아도, 이런 일이 생긴다. 그래서 저 수보다 좋다"는 주장이다.
질문의 종류를 나누지 않는다. 질문마다 채우는 칸이 다를 뿐이고, 이어지는 말은 앞의 주장에서 말한 칸만 바꾼다.
LLM을 얹을 때도 LLM이 할 일은 이 칸을 채우는 것과, 잰 결과를 말로 옮기는 것뿐이다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import chess

from experiments.review_loop.ask.effect import Effect, Idea, Relation


@dataclass(frozen=True)
class Claim:
    fen: str  # 수를 두기 전의 판
    move: str | None = None  # 이 수를 두면
    effect: Effect | None = None  # 이런 일이 생긴다
    reply: str | None = None  # 상대가 이렇게 받아도
    foil: str | None = None  # 이 수보다 좋다. 없으면 가장 좋은 수와 견준다

    @property
    def board(self) -> chess.Board:
        return chess.Board(self.fen)

    def turned(self, **slots: Any) -> Claim:
        """말한 칸만 바꾼다. 수가 바뀌면 그 수에 대한 상대의 응수는 잊는다."""
        if "move" in slots and "reply" not in slots and slots["move"] != self.move:
            slots["reply"] = None
        return replace(self, **slots)


def to_json(claim: Claim) -> dict[str, Any]:
    effect = claim.effect
    told = None
    if effect is not None:
        told = {
            "relation": effect.relation.value, "who": "white" if effect.who else "black", "never": effect.never,
            "square": None if effect.square is None else chess.square_name(effect.square),
            "piece": None if effect.kind is None else chess.piece_name(effect.kind),
            "file": None if effect.file is None else chess.FILE_NAMES[effect.file],
            "idea": None if effect.idea is None else effect.idea.value,
        }  # fmt: skip
    return {"fen": claim.fen, "move": claim.move, "effect": told, "reply": claim.reply, "foil": claim.foil}


def from_json(told: dict[str, Any]) -> Claim:
    """LLM이 채운 칸을 받는다. 모르는 낱말이나 없는 칸이면 ValueError."""
    chess.Board(told["fen"])
    effect, raw = None, told.get("effect")
    if raw:
        kind, file = raw.get("piece"), raw.get("file")
        effect = Effect(
            Relation(raw["relation"]), raw["who"] == "white",
            chess.parse_square(raw["square"]) if raw.get("square") else None,
            chess.PIECE_NAMES.index(kind) if kind else None,
            chess.FILE_NAMES.index(file) if file else None, bool(raw.get("never")),
            Idea(raw["idea"]) if raw.get("idea") else None,
        )  # fmt: skip
        needs = {Relation.TAKES: "square", Relation.HITS: "square", Relation.STANDS: "square", Relation.OPENS: "file", Relation.TRADES: "kind"}
        allowed = {Idea.HOLE: (Relation.STANDS,), Idea.SPACE: (Relation.STANDS,), Idea.BACKWARD: (Relation.HITS, Relation.TAKES, Relation.STANDS)}
        if effect.idea is not None and effect.relation not in allowed[effect.idea]:
            raise ValueError(f"{effect.idea.value}에는 {', '.join(r.value for r in allowed[effect.idea])}만 쓸 수 있습니다")
        if effect.idea is Idea.SPACE:
            effect = replace(effect, kind=chess.PAWN)
        if (slot := needs.get(effect.relation)) and getattr(effect, slot) is None:
            raise ValueError(f"{effect.relation.value}에는 {slot}이 있어야 합니다")
    return Claim(told["fen"], told.get("move"), effect, told.get("reply"), told.get("foil"))


__all__ = ["Claim", "from_json", "to_json"]
