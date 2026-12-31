"""채점기를 시험하는 가짜 설명기. 체스를 분석하지 않는다."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import chess


def _other(fen: str, move: str) -> str:
    return next(m.uci() for m in chess.Board(fen).legal_moves if m.uci() != move)


def reason(kind: str, side: str, *, good: bool = True, after: str = "move", **more: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"form": "feature", "kind": kind, "side": side, "good": good, "after": after} | more)


class Silent:
    """늘 기권한다."""

    def __init__(self, engine: Any) -> None: ...

    async def explain(self, fen: str, move: str) -> SimpleNamespace:
        return SimpleNamespace(verdict="unclear", against=None, reasons=())


class Parrot:
    """무엇을 물어도 같은 까닭 셋을 댄다."""

    def __init__(self, engine: Any) -> None: ...

    async def explain(self, fen: str, move: str) -> SimpleNamespace:
        side = "white" if chess.Board(fen).turn else "black"
        reasons = [reason(kind, side) for kind in ("king_attack", "passed_pawn", "center_space")]
        return SimpleNamespace(verdict="explained", against=_other(fen, move), reasons=reasons)


class Broken:
    """없는 자리의 기물을 말한다."""

    def __init__(self, engine: Any) -> None: ...

    async def explain(self, fen: str, move: str) -> SimpleNamespace:
        board = chess.Board(fen)
        empty = next(s for s in chess.SQUARES if board.piece_at(s) is None)
        piece = SimpleNamespace(square=chess.square_name(empty))
        return SimpleNamespace(
            verdict="explained", against=_other(fen, move), reasons=[reason("outpost", "white", piece=piece)]
        )
