"""판을 이해하지 않고도 그럴듯한 답. 이것들이 점수를 얻으면 시험이 잘못된 것이다."""

from __future__ import annotations

import random
from typing import Any

import chess

HOME = {chess.WHITE: (chess.B1, chess.C1, chess.F1, chess.G1), chess.BLACK: (chess.B8, chess.C8, chess.F8, chess.G8)}


def _say(*reasons: tuple[str, list[chess.Square]]) -> dict[str, Any]:
    told = [{"kind": kind, "squares": [chess.square_name(s) for s in squares]} for kind, squares in reasons]
    return {"text": " ".join([kind for kind, _ in reasons] + [s for r in told for s in r["squares"]]), "reasons": told}


def always_develop(board: chess.Board) -> dict[str, Any]:
    return _say(("develop", []), ("time", []), ("space", []))


def always_king(board: chess.Board) -> dict[str, Any]:
    return _say(("king", []), ("space", []), ("develop", []))


def _idle(board: chess.Board, side: chess.Color) -> list[chess.Square]:
    return [s for s in HOME[side] if board.color_at(s) == side and board.piece_type_at(s) in (chess.KNIGHT, chess.BISHOP)]


def looks(board: chess.Board) -> dict[str, Any]:
    """눈에 띄는 것만 본다. 덜 나온 기물이 많으면 전개, 캐슬링을 못 했으면 킹, 아니면 가장 못 움직이는 기물."""
    idle = {side: _idle(board, side) for side in chess.COLORS}
    if abs(len(idle[True]) - len(idle[False])) >= 1:
        return _say(("develop", []), ("piece", max(idle.values(), key=len)[:3]))
    home = [side for side in chess.COLORS if board.king(side) == (chess.E1 if side else chess.E8)]
    if len(home) == 1:
        return _say(("king", []))
    minors = [s for s, p in board.piece_map().items() if p.piece_type in (chess.KNIGHT, chess.BISHOP)]
    return _say(("piece", [min(minors, key=lambda s: len(board.attacks(s)))] if minors else []), ("space", []))


def anything(board: chess.Board) -> dict[str, Any]:
    dice = random.Random(board.fen())
    pieces = [s for s, p in board.piece_map().items() if p.piece_type not in (chess.PAWN, chess.KING)]
    pawns = list(board.pieces(chess.PAWN, True) | board.pieces(chess.PAWN, False))
    options = [("piece", [dice.choice(pieces)]) if pieces else ("king", []), ("pawn", [dice.choice(pawns)]) if pawns else ("king", []), ("king", []), ("space", []), ("develop", []), ("time", [])]
    return _say(*dice.sample(options, 3))
