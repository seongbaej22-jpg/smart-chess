"""판의 조건을 하나만 바꿔 다시 재고, 우세가 얼마나 사라지는지 적는다.

한 수에 까닭이 모이는 판이 아닐 때 쓴다. 한 수 더 주기, 기물 없애기, 기물을 다른 칸에 놓기, 앞선 폰 물리기를 모두 해 본다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from statistics import median

import chess

from app.analyzer.fact_extractor import PIECE_VALUES
from app.analyzer.stockfish_engine import StockfishEngine
from app.core.schemas import EngineLine

Params = Mapping[str, float]
_CAP = 1000


class Change(StrEnum):
    """바꿔 본 조건."""

    MOVE = "한 수"  # 나쁜 쪽에 한 수를 더 준다
    QUEENS = "퀸"
    ROOKS = "룩"
    HEAVY = "퀸과 룩"
    MINORS = "나이트와 비숍"
    PAWN = "앞선 폰"  # 좋은 쪽의 폰을 한 칸 물린다
    MINE = "좋은 쪽 기물"
    THEIRS = "나쁜 쪽 기물"


_OFF = {Change.QUEENS: (chess.QUEEN,), Change.ROOKS: (chess.ROOK,), Change.HEAVY: (chess.QUEEN, chess.ROOK), Change.MINORS: (chess.KNIGHT, chess.BISHOP)}


@dataclass(frozen=True)
class Test:
    """바꿔 본 것 하나. share는 사라진 우세의 몫이다."""

    change: Change
    share: float
    square: chess.Square | None = None  # 바꾼 기물이 있던 칸
    to: chess.Square | None = None  # 옮겨 본 칸
    line: tuple[str, ...] = ()  # 바꾼 판에서 이어지는 수순
    freed: tuple[str, tuple[str, ...]] | None = None  # 기물을 바꾸면 나쁜 쪽이 두게 되는 수: (그때의 판, 수순)


@dataclass(frozen=True)
class Scene:
    """재고 난 판. good은 나은 쪽이다."""

    board: chess.Board
    good: chess.Color
    edge: int  # 나은 쪽에서 본 점수(cp)
    lines: tuple[EngineLine, ...]  # 둘 차례인 쪽의 좋은 수들
    alone: float  # 가장 좋은 수 하나를 막으면 사라지는 우세의 몫. 나은 쪽이 둘 차례일 때만 잰다
    tests: tuple[Test, ...]


def tidy(board: chess.Board) -> chess.Board | None:
    """손으로 바꾼 판을 엔진이 읽을 수 있게 고친다. 있을 수 없는 판이면 None."""
    board.clear_stack()
    board.ep_square = None
    board.castling_rights = board.clean_castling_rights()
    return board if board.is_valid() and any(board.legal_moves) else None


def _safe(board: chess.Board, square: chess.Square, kind: chess.PieceType, side: chess.Color) -> bool:
    by = [PIECE_VALUES[board.piece_type_at(s) or chess.PAWN] or _CAP for s in board.attackers(not side, square)]
    return not by or (min(by) >= PIECE_VALUES[kind] and board.is_attacked_by(side, square))


def _hits(board: chess.Board, square: chess.Square) -> bool:
    """옮겨 놓자마자 기물을 공격하는가. 그러면 자리가 아니라 그 한 수의 이득을 재게 된다."""
    kind, side = board.piece_type_at(square), board.color_at(square)
    assert kind is not None and side is not None
    for prey in board.attacks(square) & board.occupied_co[not side] & ~board.kings:
        worth = PIECE_VALUES[board.piece_type_at(prey) or chess.PAWN]
        if worth > PIECE_VALUES[kind] or not board.is_attacked_by(not side, prey):
            return True
    return False


def _moved(board: chess.Board, square: chess.Square) -> list[tuple[chess.Square, chess.Board]]:
    """그 기물이 한 수에 갈 수 있는 안전한 칸마다, 거기 서 있는 판. 폰은 한 칸 물린다."""
    kind, side = board.piece_type_at(square), board.color_at(square)
    assert kind is not None and side is not None
    if kind == chess.PAWN:
        back = square - 8 if side == chess.WHITE else square + 8
        spots = [back] if 0 < chess.square_rank(back) < 7 and board.piece_at(back) is None else []
    else:
        spots = [s for s in board.attacks(square) if board.piece_at(s) is None]
    found = []
    for spot in spots:
        then = board.copy(stack=False)
        then.remove_piece_at(square)
        if kind != chess.PAWN and not _safe(then, spot, kind, side):
            continue
        then.set_piece_at(spot, chess.Piece(kind, side))
        if kind != chess.PAWN and _hits(then, spot):
            continue
        if (fixed := tidy(then)) is not None:
            found.append((spot, fixed))
    return found


def settled(board: chess.Board, good: chess.Color, line: tuple[str, ...]) -> chess.Board | None:
    """주고받기가 끝나고 나은 쪽이 둘 차례인 판에서, 나은 쪽이 한 수를 쉰 판."""
    idle, busy = board.copy(stack=False), False
    for uci in (*line[:7], ""):
        quiet = not uci or not idle.is_capture(chess.Move.from_uci(uci))
        if idle.turn == good and quiet and not busy and not idle.is_check():
            idle.turn = not good
            return tidy(idle)
        if not uci:
            return None
        busy = not quiet and not busy
        idle.push_uci(uci)
    return None


async def freed(
    engine: StockfishEngine, board: chess.Board, off: chess.Board, good: chess.Color, now: tuple[str, ...], then: tuple[str, ...], p: Params
) -> tuple[str, tuple[str, ...]] | None:
    """기물을 바꾸고 나면 나쁜 쪽이 둘 수 있지만 지금 두면 손해인 수. (둘 때의 판, 그 수부터의 수순)"""
    if board.turn == good:
        if len(now) < 2 or len(then) < 2 or chess.Move.from_uci(then[0]) not in off.legal_moves:
            return None
        board, off = board.copy(stack=False), off.copy(stack=False)
        board.push_uci(now[0])
        off.push_uci(then[0])
        then = then[1:]
    if not then or chess.Move.from_uci(then[0]) not in board.legal_moves or board.is_capture(chess.Move.from_uci(then[0])) or off.is_check():
        return None
    depth = int(p["depth"])
    best = (await engine.analyze_position(board.fen(), 1, depth=depth)).lines[0]
    it = (await engine.analyze_position(board.fen(), 1, depth=depth, only=[then[0]])).lines[0]
    return (off.fen(), then) if best.score_cp - it.score_cp >= p["worse"] else None


async def look(engine: StockfishEngine, fen: str, p: Params) -> Scene | None:
    """판을 재고 조건을 하나씩 바꿔 본다. 어느 쪽도 뚜렷이 낫지 않으면 None."""
    board, deep, quick = chess.Board(fen), int(p["depth"]), int(p["scan"])

    async def ask(b: chess.Board, depth: int, good: chess.Color) -> tuple[int, tuple[str, ...]]:
        line = (await engine.analyze_position(b.fen(), 1, depth=depth)).lines[0]
        cp = max(-_CAP, min(_CAP, line.score_cp))
        if depth == deep:  # 한 깊이의 점수는 들쭉날쭉해서 여러 깊이를 함께 본다
            more = [await engine.analyze_position(b.fen(), 1, depth=deep + int(p["step"]) * (n + 1)) for n in range(int(p["again"]))]
            cp = (cp + sum(max(-_CAP, min(_CAP, m.lines[0].score_cp)) for m in more)) // (len(more) + 1)
        return (cp if b.turn == good else -cp), line.pv

    lines = (await engine.analyze_position(fen, 4, depth=deep)).lines
    top = max(-_CAP, min(_CAP, lines[0].score_cp))
    good = board.turn if top >= 0 else not board.turn
    edge = abs(top)
    if p["again"]:
        edge = (await ask(board, deep, good))[0]
    if edge < p["even"]:
        return None

    def share(cp: int, base: int) -> float:
        return (base - cp) / base

    alone = 0.0
    rest = [m.uci() for m in board.legal_moves if m.uci() != lines[0].move]
    if board.turn == good and rest:
        other = (await engine.analyze_position(fen, 1, depth=deep, only=rest)).lines[0]
        alone = share(max(-_CAP, min(_CAP, other.score_cp)), edge)

    tests: list[Test] = []
    idle = settled(board, good, lines[0].pv)
    if idle is not None and (fixed := tidy(idle)) is not None:
        cp, line = await ask(fixed, deep, good)
        tests.append(Test(Change.MOVE, share(cp, edge), line=line))
    for change, kinds in _OFF.items():
        off, both = board.copy(stack=False), True
        for kind in kinds:
            mine, theirs = board.pieces(kind, good), board.pieces(kind, not good)
            both = both and (len(mine) == len(theirs) > 0 or change is Change.MINORS)
            for square in mine | theirs:
                off.remove_piece_at(square)
        if change is Change.MINORS:
            count = [sum(len(board.pieces(k, side)) for k in kinds) for side in chess.COLORS]
            both = count[0] == count[1] > 0
        if both and (fixed := tidy(off)) is not None:
            cp, line = await ask(fixed, deep, good)
            lost = share(cp, edge)
            found = await freed(engine, board, fixed, good, lines[0].pv, line, p) if lost >= p["share"] else None
            tests.append(Test(change, lost, line=line, freed=found))

    low, _ = await ask(board, quick, good)
    if low < p["even"]:
        low = edge
    rough: list[tuple[float, Change, chess.Square, chess.Square, chess.Board]] = []
    for square in chess.SquareSet(board.occupied & ~board.kings):
        side = board.color_at(square)
        if board.piece_type_at(square) == chess.PAWN and (side != good or (chess.square_rank(square) if good else 7 - chess.square_rank(square)) < 3):
            continue
        spots = [(share((await ask(b, quick, good))[0], low), to, b) for to, b in _moved(board, square)]
        if not spots:
            continue
        spots.sort(key=lambda x: (x[0], x[1]))
        if side != good:
            got, which = spots[-1], Change.THEIRS
        else:  # 내 기물은 어디로 옮겨도 나빠져야 그 자리가 까닭이다
            got, which = (spots[(len(spots) - 1) // 2], Change.PAWN if board.piece_type_at(square) == chess.PAWN else Change.MINE)
        rough.append((got[0], which, square, got[1], got[2]))
    for kind_of in (Change.THEIRS, Change.MINE, Change.PAWN):
        for _, _, square, to, b in sorted((r for r in rough if r[1] is kind_of), key=lambda r: -r[0])[: int(p["confirm"])]:
            cp, line = await ask(b, deep, good)
            tests.append(Test(kind_of, share(cp, edge), square, to, line))
    return Scene(board, good, edge, lines, alone, tuple(tests))


def usual(scenes: list[Scene]) -> dict[Change, float]:
    """조건마다 아무 판에서나 흔히 사라지는 몫(중앙값). 이보다 뚜렷이 커야 이 판의 까닭이다."""
    found: dict[Change, list[float]] = {}
    for scene in scenes:
        for change in Change:
            if got := [t.share for t in scene.tests if t.change is change]:
                found.setdefault(change, []).append(max(got))
    return {change: round(median(got), 2) for change, got in found.items()}
