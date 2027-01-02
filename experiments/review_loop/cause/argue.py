"""까닭을 댄 뒤 "그래서 왜?"를 끝까지 묻는다. 어느 이점에나 같은 물음을 쓴다.

1. 무엇을 노리나: 상대가 한 수 쉬면 나은 쪽이 무엇을 얻나.
2. 왜 대응해야 하나: 쉬면 보통의 한 수보다 많이 잃나.
3. 어떻게 막나: 막는 길이 몇 개인가.
4. 실제 손해는 무엇인가: 얻은 기물 점수를 도로 빼도 우세가 남나.
5. 진짜 원인은 무엇인가: 설명마다 그 설명만 깨는 변화를 재서, 무엇을 깨야 사라지나.

글을 쓰지 않는다. 확인한 값만 넘기고, 재지 못한 고리는 None으로 둔다.

python -m experiments.review_loop.cause.argue "FEN"
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from statistics import median

import chess

from app.analyzer.position_factors import is_passed
from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.ask.terms import TERMS, Mark, holds, undone
from experiments.review_loop.cause.change import OFFICERS, POINTS, Put, _risk, put_on, things
from experiments.review_loop.cause.weigh import START, waited

DEPTH, NEAR, PLIES, WAYS = 14, 50, 9, 6
_CAP = 1000
MIN_TRIES = 2  # 한 가지로만 바꿔 본 값은 믿지 않는다


@dataclass(frozen=True)
class Test:
    """설명 하나와, 그 설명만 깼을 때 줄어든 우세."""

    name: str
    squares: tuple[str, ...]
    drop: int
    tries: int


@dataclass(frozen=True)
class Argument:
    """점수는 모두 나은 쪽이 볼 때의 센티폰."""

    good: str
    edge: int
    first: str | None  # 나은 쪽 차례면 먼저 두는 수
    aim: tuple[str, ...]  # 상대가 쉬면 이어지는 수순
    wait_costs: int  # 상대가 쉬어서 잃는 만큼
    must_answer: bool
    answers: tuple[str, ...]  # 막는 수. WAYS개까지만 센다
    wins: int  # 그 수순에서 버는 기물 점수
    left: int | None  # 번 만큼 도로 빼도 더 남는 우세
    sources: tuple[Test, ...]  # 무엇을 바꿔야 그 노림이 줄어드나. 큰 것부터


class Asker:
    def __init__(self, engine: StockfishEngine, depth: int = DEPTH) -> None:
        self._engine, self._depth = engine, depth

    async def lines(self, board: chess.Board, good: chess.Color, count: int = 1) -> list[tuple[int, tuple[str, ...]]]:
        found = (await self._engine.analyze_position(board.fen(), count, depth=self._depth)).lines
        sign = 1 if board.turn == good else -1
        return [(sign * max(-_CAP, min(_CAP, x.score_cp)), x.pv) for x in found]

    async def cp(self, board: chess.Board, good: chess.Color) -> int:
        return (await self.lines(board, good))[0][0]


def _points(board: chess.Board, side: chess.Color) -> int:
    return sum(w * (len(board.pieces(k, side)) - len(board.pieces(k, not side))) for k, w in POINTS.items())


def _end(board: chess.Board, line: Sequence[str]) -> chess.Board:
    """수순의 끝. 주고받는 도중이면 끝날 때까지 더 간다."""
    then = board.copy(stack=False)
    for n, uci in enumerate(line):
        move = chess.Move.from_uci(uci)
        if n >= PLIES and not then.is_capture(move):
            break
        then.push(move)
    return then


async def argue(engine: StockfishEngine, board: chess.Board, depth: int = DEPTH) -> Argument | None:
    """호각이거나, 체크나 끝난 판이라 한 수 쉴 수 없으면 None."""
    ask = Asker(engine, depth)
    top = (await ask.lines(board, chess.WHITE))[0]
    if abs(top[0]) < START["even"]:
        return None
    good = top[0] > 0
    here, first = board.copy(stack=False), None
    if here.turn == good:
        first = top[1][0]
        here.push_uci(first)
    view = None if here.is_game_over() else waited(here)
    if view is None:
        return None
    replies = await ask.lines(here, good, WAYS)
    still = replies[0][0]
    passed, aim = (await ask.lines(view, good))[0]
    end = _end(view, aim)
    wins = _points(end, good) - _points(view, good)
    return Argument(
        good="white" if good else "black",
        edge=abs(top[0]),
        first=first,
        aim=aim[:PLIES],
        wait_costs=passed - still,
        must_answer=passed - still > START["tempo"],
        answers=tuple(line[0] for cp, line in replies if cp - still <= NEAR),
        wins=wins,
        left=await _left(ask, end, good, wins, still),
        sources=await _sources(ask, board, here, good, passed),
    )


async def _left(ask: Asker, end: chess.Board, good: chess.Color, wins: int, still: int) -> int | None:
    """번 점수만큼 나은 쪽에서 도로 빼 본다. 무엇을 빼느냐에 흔들리므로 모두 빼 보고 가운데 값을 쓴다."""
    kind = {1: chess.PAWN, 3: chess.KNIGHT, 5: chess.ROOK, 9: chess.QUEEN}.get(wins)
    if kind is None or end.is_game_over():
        return None
    spots = [*end.pieces(kind, good), *(end.pieces(chess.BISHOP, good) if kind == chess.KNIGHT else ())]
    found = [await ask.cp(v, good) for s in spots if not (kind == chess.PAWN and is_passed(end, s, good)) and (v := put_on(end, ((s, None),))) is not None]
    return round(median(found)) - still if len(found) >= MIN_TRIES else None


async def _sources(ask: Asker, board: chess.Board, here: chess.Board, good: chess.Color, passed: int) -> tuple[Test, ...]:
    """기물, 폰, 전개, 공간을 하나씩 바꾸고, 상대가 쉰 판을 다시 잰다."""
    found = []
    for thing in things(board, good):
        drops = []
        for put in thing.puts[:4]:
            if any(p is None and here.piece_at(s) != board.piece_at(s) for s, p in put):
                continue
            then = put_on(here, put)
            if then is not None and (view := waited(then)) is not None:
                drops.append(passed - await ask.cp(view, good))
        if drops and median(drops) >= START["even"]:
            found.append(Test(thing.kind, tuple(chess.square_name(s) for s in thing.squares), round(median(drops)), len(drops)))
    return tuple(sorted(found, key=lambda t: -t.drop)[:5])


def breaks(board: chess.Board, square: chess.Square) -> dict[str, list[chess.Board]]:
    """약한 폰이 왜 약한지의 설명마다, 그 설명만 깬 판들.

    shape: 폰은 그대로 두고 옆에서 지켜 줄 폰을 놓는다. place: 고립된 채로 같은 줄의 다른 칸에 둔다.
    attack: 그 폰을 공격하는 기물을 치운다. front: 바로 앞을 막은 기물을 치운다.
    """
    pawn = board.piece_at(square)
    key = next((k for k in ("isolated", "backward") if holds(TERMS[k], board, square, bool(pawn and pawn.color))), None)
    if pawn is None or pawn.piece_type != chess.PAWN or key is None:
        return {}
    side, term, old, ahead = pawn.color, TERMS[key], _risk(board), 8 if pawn.color else -8

    def quiet(put: Put) -> chess.Board | None:
        then = put_on(board, put)
        return then if then is not None and not _risk(then) - old else None

    place = []
    for to in (square - ahead, square + ahead, square - 2 * ahead):
        if 8 <= to < 56 and not board.piece_at(to) and (then := quiet(((square, None), (to, pawn)))) is not None and holds(term, then, to, side):
            place.append(then)
    ways = {t.squares[0]: t.puts for t in things(board, not side) if t.kind == "piece"}
    attackers = [s for s in board.attackers(not side, square) if board.piece_type_at(s) in OFFICERS]
    attack = []
    for turn in range(3):
        put, used = Put(), set[chess.Square]()
        for s in attackers:
            one = next((o for k in range(len(ways.get(s, ()))) if (o := ways[s][(turn + k) % len(ways[s])])[1][0] not in used), None)
            if one is not None:
                put, used = (*put, *one), used | {one[1][0]}
        if attackers and len(put) == 2 * len(attackers) and (then := quiet(put)) is not None:
            if not any(then.piece_type_at(s) in OFFICERS for s in then.attackers(not side, square)):
                attack.append(then)
    block = square + ahead
    front = [then for one in ways.get(block, ())[:3] if board.color_at(block) != side and (then := quiet(one)) is not None]
    return {"shape": undone(Mark(term, square, side), board), "place": place, "attack": attack, "front": front}


async def why_weak(engine: StockfishEngine, board: chess.Board, square: chess.Square, depth: int = DEPTH) -> tuple[Test, ...]:
    """약한 폰의 설명을 가른다. 값이 가장 큰 설명이 진짜 원인에 가깝다."""
    pawn, ask = board.piece_at(square), Asker(engine, depth)
    if pawn is None:
        return ()
    good, name = not pawn.color, (chess.square_name(square),)
    base = await ask.cp(board, good)
    found = [Test(k, name, round(base - median([await ask.cp(v, good) for v in views])), len(views)) for k, views in breaks(board, square).items() if views]
    return tuple(sorted(found, key=lambda t: -t.drop))


async def if_lost(engine: StockfishEngine, board: chess.Board, square: chess.Square, depth: int = DEPTH) -> tuple[int, int, tuple[int, int]] | None:
    """그 폰을 잃으면 얼마나 손해인가. (모두, 폰 하나의 값을 맞춘 뒤에도 남는 몫, 맞추는 방법에 따른 범위)"""
    pawn, ask = board.piece_at(square), Asker(engine, depth)
    gone = put_on(board, ((square, None),))
    if pawn is None or gone is None:
        return None
    good, old = not pawn.color, _risk(board) - {square}
    base, all_of_it = await ask.cp(board, good), await ask.cp(gone, good)
    even = [
        await ask.cp(v, good)
        for s in board.pieces(chess.PAWN, good)
        if not is_passed(board, s, good) and (v := put_on(board, ((square, None), (s, None)))) is not None and not _risk(v) - old
    ]
    if len(even) < MIN_TRIES:
        return None
    return all_of_it - base, round(median(even)) - base, (min(even) - base, max(even) - base)


if __name__ == "__main__":

    async def _main() -> None:
        from experiments.review_loop.cause.write import _engine

        async with _engine() as engine:
            found = await argue(engine, chess.Board(sys.argv[1]))
        print(json.dumps(asdict(found) if found else None, ensure_ascii=False, indent=1))

    asyncio.run(_main())
