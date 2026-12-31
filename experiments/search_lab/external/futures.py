"""설명을 처음 보는 미래에서 다시 확인한다.

정답 수를 둔 뒤와 견준 수를 둔 뒤를 심판이 직접 여러 갈래로 두어 보고, 말한 까닭이 한쪽에만 나타나는지 센다. 갈래를
고르는 난수는 심판의 것이라 설명을 만들 때 본 미래와 다르다. 특징이 판에 있는지는 제품의 position_factors로 판정한다.
따라서 이 확인이 말해 주는 것은 "그 차이가 우연이 아니다"이지 "탐지기의 뜻풀이가 옳다"가 아니다.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import NamedTuple

import chess

from app.analyzer.position_factors import Factor, position_factors
from experiments.search_lab.external.grade import Claim
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness.schema import EngineLine

FUTURES = 12  # 한쪽에 두어 보는 갈래 수
PLIES = (6, 8)  # 첫 수 뒤에 이어 두는 수
DEPTH, WIDTH = 8, 4
SPREAD_CP, WARMTH_CP = 50, 25  # 최선보다 이만큼까지 나쁜 수를, 나쁠수록 드물게 섞는다
AGREE = 0.75  # 한쪽에는 이만큼 나타나고 다른 쪽에는 이만큼 나타나지 않아야 확인된 것으로 본다
# 판 하나만 보아서는 알 수 없어 position_factors가 돌려주지 않는 요소
UNSEEN = frozenset("fork skewer discovered_attack hanging_piece tactic strong_piece weak_piece".split())

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
HASH_MB = 8  # 얕게만 보므로 작아도 되고, 물을 때마다 비우는 시간이 준다
Look = Callable[[chess.Board], list[EngineLine]]


class Future(NamedTuple):
    end: chess.Board
    factors: tuple[Factor, ...]
    plans: frozenset[tuple[str, str]]  # (지금 판에서 선 자리, 간 칸). 첫 수는 뺀다
    now: dict[str, str]  # 지금 판에서 선 자리: 마지막 판에서 선 자리. 잡힌 기물은 없다
    gain: int  # 백이 지금보다 더 얻은 기물 점수. 흑이 얻었으면 음수


def confirm(engine: Engine, fen: str, move: str, against: str, claims: Sequence[Claim], seed: str) -> list[bool | None]:
    """까닭마다 확인됨, 확인되지 않음, 확인할 수 없음(None)."""
    if all(c.kind in UNSEEN for c in claims):
        return [None] * len(claims)
    rng = random.Random(seed)
    ours, theirs = (sample(engine, fen, first, rng) for first in (move, against))
    return [None if c.kind in UNSEEN else _holds(c, ours, theirs) for c in claims]


def sample(engine: Engine, fen: str, first: str, rng: random.Random) -> list[Future]:
    known: dict[str, list[EngineLine]] = {}  # 갈래들은 앞부분이 자주 겹친다

    def look(board: chess.Board) -> list[EngineLine]:
        if board.fen() not in known:
            known[board.fen()] = engine.lines(board.fen(), depth=DEPTH, multipv=WIDTH)
        return known[board.fen()]

    return [_play(look, chess.Board(fen), first, PLIES[i % len(PLIES)], rng) for i in range(FUTURES)]


def shows(claim: Claim, future: Future) -> bool:
    if claim.form == "plan":
        return (claim.piece, claim.to) in future.plans
    if claim.kind == "checkmate":
        loser = "white" if future.end.turn else "black"
        return future.end.is_checkmate() and (claim.side == loser) != claim.good
    if claim.kind == "material":  # 이미 앞서 있던 것은 이 수의 까닭이 아니므로, 지금보다 더 얻었는지를 본다
        return (future.gain if (claim.side == "white") == claim.good else -future.gain) >= 1
    return any(
        (f.kind.value, f.side.value, f.good) == (claim.kind, claim.side, claim.good)
        and (claim.piece is None or future.now.get(claim.piece) in {p.square for p in f.pieces})
        for f in future.factors
    )


def _holds(claim: Claim, ours: Sequence[Future], theirs: Sequence[Future]) -> bool:
    here, there = (ours, theirs) if claim.after == "move" else (theirs, ours)
    seen = sum(shows(claim, f) for f in here) / len(here)
    absent = sum(not shows(claim, f) for f in there) / len(there)
    return min(seen, absent) >= AGREE


def _play(look: Look, board: chess.Board, first: str, plies: int, rng: random.Random) -> Future:
    now = {chess.square_name(s): chess.square_name(s) for s in board.piece_map()}
    plans: set[tuple[str, str]] = set()
    before = _material(board)
    _push(board, chess.Move.from_uci(first), now)
    for _ in range(plies):
        if board.is_game_over():
            break
        lines = look(board)
        side = 1 if board.turn else -1
        scores = [side * line.cp for line in lines]
        weights = [math.exp((s - scores[0]) / WARMTH_CP) if scores[0] - s <= SPREAD_CP else 0.0 for s in scores]
        move = chess.Move.from_uci(rng.choices(lines, weights)[0].pv[0])
        origin = _push(board, move, now)
        plans.add((origin, chess.square_name(move.to_square)))
    return Future(board, position_factors(board), frozenset(plans), now, _material(board) - before)


def _material(board: chess.Board) -> int:
    return sum(VALUES.get(p.piece_type, 0) * (1 if p.color else -1) for p in board.piece_map().values())


def _push(board: chess.Board, move: chess.Move, now: dict[str, str]) -> str:
    """수를 두고 기물이 옮겨 간 자리를 적는다. 움직인 기물이 처음에 섰던 자리를 돌려준다."""
    start, end = chess.square_name(move.from_square), chess.square_name(move.to_square)
    taken = chess.square_name(move.to_square + (-8 if board.turn else 8)) if board.is_en_passant(move) else end
    origin = next(k for k, v in now.items() if v == start)
    for gone in [k for k, v in now.items() if v == taken]:
        del now[gone]
    if board.is_castling(move):
        rank = start[1]
        rook = ("h", "f") if board.is_kingside_castling(move) else ("a", "d")
        now[next(k for k, v in now.items() if v == rook[0] + rank)] = rook[1] + rank
    now[origin] = end
    board.push(move)
    return origin
