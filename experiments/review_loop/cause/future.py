"""까닭이 있어서 생기는 일 찾기.

이 판에서 이어지는 좋은 수순들 끝에는 나타나고, 그 까닭만 바꾼 판에서 이어지는 수순들 끝에는 나타나지 않는 사실을 찾는다.
"좋은 미래와 그렇지 않은 미래를 가르는 사실"을 개념으로 삼는 연구(arXiv 2610.23166)의 생각을 판 하나에 줄여 쓴 것이다.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.korean import josa
from experiments.review_loop.ask.terms import TERMS, marks
from experiments.review_loop.cause.change import POINTS, put_on, skip_turn
from experiments.review_loop.cause.weigh import Cause, Weighed
from experiments.review_loop.outlook.see import side_name
from experiments.review_loop.words import piece

LINES, PLIES, DEPTH = 4, 9, 12
_FOE = ("isolated", "backward", "doubled", "king_center", "exposed_king")  # 상대에게 생기면 좋은 것
_MINE = ("passed", "protected_passer", "connected_passers", "outpost", "rook_seventh", "bishop_pair", "rook_open_file")
_Seen = tuple[str, bool, int]  # (사실, 편, 칸이나 개수)


@dataclass(frozen=True)
class Later:
    text: str
    hits: int


def _ends(board: chess.Board, lines: list[tuple[str, ...]]) -> list[chess.Board]:
    """수순 끝의 판. 주고받는 도중이면 끝날 때까지 더 간다."""
    found = []
    for line in lines:
        then, quiet = board.copy(stack=False), True
        for n, uci in enumerate(line):
            quiet = not then.is_capture(chess.Move.from_uci(uci))
            if n >= PLIES and quiet:
                break
            then.push_uci(uci)
        found.append(then)
    return found


def _seen(board: chess.Board, good: chess.Color) -> set[_Seen]:
    found: set[_Seen] = set()
    for mark in marks(board, [TERMS[k] for k in (*_FOE, *_MINE)]):
        if (mark.term.key in _MINE) == (mark.side == good):
            found.add((mark.term.key, mark.side, mark.square))
    lead = sum(POINTS[k] * (len(board.pieces(k, good)) - len(board.pieces(k, not good))) for k in POINTS)
    found |= {("points", good, n) for n in range(-20, lead + 1)}
    return found


async def _lines(engine: StockfishEngine, board: chess.Board) -> list[tuple[str, ...]]:
    found = (await engine.analyze_position(board.fen(), LINES, depth=DEPTH)).lines
    top = found[0].score_cp
    return [line.pv for line in found if top - line.score_cp <= 60]


async def later(engine: StockfishEngine, w: Weighed, cause: Cause) -> Later | None:
    """그 까닭이 있을 때만 이어지는 일 하나. 없으면 None."""
    if cause.thing.kind == "time":
        return await _spare(engine, w)
    other = put_on(w.board, cause.to) if cause.to else None
    if other is None or cause.thing.kind == "material":
        return None
    now = _seen(w.board, w.good)
    ends = [_seen(b, w.good) for b in _ends(w.board, await _lines(engine, w.board))]
    without = [_seen(b, w.good) for b in _ends(other, await _lines(engine, other))]
    if len(ends) < 2 or len(without) < 2:
        return None  # 수순이 하나뿐이면 그 까닭 덕분인지 그 수순 덕분인지 모른다
    always = set.intersection(*ends) - now - set().union(*without)
    head = f"지금 판에서는 이어지는 좋은 수순 {len(ends)}개에서 모두, 바꾼 판에서는 없던 일이 생겨요."
    gained = [s for s in always if s[0] == "points"]
    if gained:
        return Later(f"{head} {side_name(w.good)}이 기물 점수를 {len(gained)}점 더 벌어요", len(ends))
    for key in (*_FOE, *_MINE):
        for name, side, square in sorted(always):
            if name == key:
                return Later(f"{head} {_told(key, side, square)}", len(ends))
    return None


async def _spare(engine: StockfishEngine, w: Weighed) -> Later | None:
    """나쁜 쪽이 한 수를 더 둘 수 있다면 무엇을 했을까."""
    view = skip_turn(w.board, w.good, chess.Move.from_uci(w.line[0]) if w.line else None)
    if view is None or view.turn == w.good:
        return None
    move = chess.Move.from_uci((await engine.analyze_position(view.fen(), 1, depth=DEPTH)).lines[0].pv[0])
    who, to = side_name(view.turn), chess.square_name(move.to_square)
    if view.is_castling(move):
        return Later(f"{who}이 한 수를 더 둘 수 있어서 캐슬링까지 마쳤다면", 1)
    if view.is_capture(move) and view.piece_at(move.to_square):
        return Later(f"{who}이 한 수를 더 둘 수 있어서 {josa(piece(view, move.from_square), '으로/로')} {josa(piece(view, move.to_square), '을/를')} 잡았다면", 1)
    return Later(f"{who}이 한 수를 더 둘 수 있어서 {josa(piece(view, move.from_square), '을/를')} {josa(to, '으로/로')} 옮겼다면", 1)


def _told(key: str, side: bool, square: int) -> str:
    who, spot = side_name(side), chess.square_name(square)
    if key == "king_center":
        return f"{who} 킹이 가운데에 묶여요"
    if key == "exposed_king":
        return f"{who} 킹 앞이 열려요"
    if key == "bishop_pair":
        return f"{who}이 비숍 페어를 얻어요"
    if key in ("outpost", "rook_seventh", "rook_open_file"):
        what = {"outpost": "전초기지", "rook_seventh": "7랭크", "rook_open_file": "열린 파일"}[key]
        return f"{who}의 기물이 {what}인 {josa(spot, '을/를')} 차지해요" if key == "outpost" else f"{who}의 룩이 {spot}에서 {josa(what, '을/를')} 잡아요"
    what = TERMS[key].name
    if key in ("passed", "protected_passer", "connected_passers"):
        return f"{who}이 {spot}에 {josa(what, '을/를')} 갖게 돼요"
    return f"{who}의 {spot} 폰이 {josa(what, '으로/로')} 남아요"
