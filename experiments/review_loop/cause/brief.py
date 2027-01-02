"""LLM에 넘길 자료. 잰 값만 적고, 무엇이 가장 큰 까닭인지는 읽는 쪽이 고른다.

같은 판에서도 재는 법마다 다른 것이 앞에 온다. 하나로 합쳐 순서를 정하면 맞는 답이 지워지므로 나란히 넘긴다.

python -m experiments.review_loop.cause.brief "FEN"
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Iterable, Sequence

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.cause.argue import NEAR, Test, argue, evened, if_lost, only, retreats, weak_pawns, why_weak
from experiments.review_loop.cause.weigh import START, weigh
from experiments.review_loop.outlook.see import side_name
from experiments.review_loop.words import piece

_WEAK = {"shape": "옆에서 지켜 줄 폰을 놓으면", "place": "고립된 채 같은 줄의 다른 칸에 두면", "attack": "공격하는 기물을 치우면", "front": "앞을 막은 기물을 치우면"}
_MOST = 4


def _pawns(cp: int) -> str:
    return f"{cp / 100:.1f}"


def _san(board: chess.Board, line: Sequence[str], turn: chess.Color, most: int = 7) -> str:
    """turn 차례로 본 수순. 상대가 쉰 판이면 차례를 넘긴 뒤에 읽는다."""
    then, told = board.copy(stack=False), []
    if then.turn != turn:
        then.turn, then.ep_square = turn, None
    for uci in line[:most]:
        move = chess.Move.from_uci(uci)
        told.append(then.san(move))
        then.push(move)
    return " ".join(told)


def _what(board: chess.Board, kind: str, squares: Sequence[str]) -> str:
    """읽는 쪽이 그대로 까닭으로 옮길 수 있게 종류와 칸을 함께 적는다."""
    named = [f"{side_name(bool(board.color_at(s)))} {piece(board, s)}" if board.piece_at(s) else chess.square_name(s) for s in map(chess.parse_square, squares)]
    if kind == "develop":
        return f"전개({', '.join(named)})"
    if kind == "space":
        return f"공간({', '.join(named)})"
    return {"material": "기물 수", "time": "한 수의 여유", "file": f"열린 줄({', '.join(named)})"}.get(kind) or ", ".join(named)


def _rows(board: chess.Board, tests: Iterable[Test]) -> str:
    return " / ".join(f"{_what(board, t.name, t.squares)} {_pawns(t.drop)}" for t in tests)


async def brief(engine: StockfishEngine, board: chess.Board) -> str:
    """단위는 폰. 모두 나은 쪽의 우세가 줄어드는 만큼이다."""
    w = await weigh(engine, board)
    if w is None:
        return "어느 쪽도 뚜렷이 좋지 않은 판."
    good, bad = side_name(w.good), side_name(not w.good)
    told = [f"{good}이 {_pawns(w.edge)}폰 좋음."]
    now = [Test(c.thing.kind, tuple(chess.square_name(s) for s in c.thing.squares), c.cp, len(c.near) or 1) for c in w.every if c.cp >= 20 and c.thing.kind != "develop"]
    now.sort(key=lambda t: -t.drop)
    told.append("하나만 평범한 자리로 바꾸면 줄어드는 우세: " + (_rows(board, now[:_MOST + 1]) or "뚜렷한 것 없음"))
    if late := await evened(engine, board, w.good):
        told.append(f"{bad}이 {good}만큼만 전개를 마쳤다면 줄어드는 우세: {_rows(board, [late])}")
    else:
        told.append(f"전개는 {bad}이 뒤지지 않음.")
    if pulled := await retreats(engine, board, w.good):
        told.append(f"{bad} 폰이 한두 칸 덜 나와 있었다면 줄어드는 우세: {_rows(board, pulled[:_MOST])}")
    if one := await only(engine, board, w.good):
        who = side_name(board.turn)
        text = f"{who}에게 좋은 수는 하나뿐: {_san(board, one.line, board.turn)} (다음으로 좋은 수보다 {_pawns(one.gap)}폰 나음"
        text += f", 그 수순에서 기물 점수 {one.wins:+d})" if one.wins else ")"
        told.append(text + (f". 그 수가 통하게 하는 것: {_rows(board, one.sources)}" if one.sources else ""))
    a = await argue(engine, board, 12, w.good)
    if a and a.wait_costs >= NEAR:
        here = board.copy(stack=False)
        if a.first:
            here.push_uci(a.first)
        text = f"{good}이 {board.san(chess.Move.from_uci(a.first))}를 둔 뒤 " if a.first else ""
        need = "대응해야 함" if a.must_answer else "급히 대응하지 않아도 됨"
        text += f"{bad}이 한 수 쉬면 {_san(here, a.aim, w.good)} 로 {_pawns(a.wait_costs)}폰 더 잃음({need}"
        text += f", 기물 점수 {a.wins:+d})" if a.wins else ")"
        told.append(text + f". 막는 수 {len(a.answers)}개: {', '.join(here.san(chess.Move.from_uci(m)) for m in a.answers[:3])}")
        if a.sources:
            told.append(f"그 노림을 받치는 것: {_rows(board, a.sources[:_MOST])}")
    for square in weak_pawns(board, not w.good)[:2]:
        if why := await why_weak(engine, board, square, 12):
            told.append(f"{piece(board, square)}이 약한 까닭 가르기: " + " / ".join(f"{_WEAK[t.name]} {_pawns(t.drop)}" for t in why))
            if lost := await if_lost(engine, board, square, 12):
                told.append(f"그 폰을 잃으면 {_pawns(lost[0])}폰 손해, 폰 하나를 맞춰 줘도 {_pawns(lost[1])}폰 남음(재는 법에 따라 {_pawns(lost[2][0])}~{_pawns(lost[2][1])})")
    return "\n".join(f"- {t}" for t in told)


GUIDE = f"""자료 읽는 법 (단위는 폰, 줄어드는 우세가 클수록 중요):
- 재는 법마다 앞에 오는 것이 다를 수 있다. 여러 줄에서 함께 크게 나온 것을 먼저 믿는다.
- 한 번에 {START['tempo'] / 100:.1f}폰 안팎은 한 수의 값만으로도 달라진다.
- 좋은 수가 하나뿐이고 기물을 얻는 판이면, 전개처럼 오래가는 이점보다 그 수가 통하게 하는 기물과 폰이 까닭이다.
- 폰이 덜 나와 있었을 때 우세가 크게 줄면, 그 폰이 내준 칸이나 막은 길을 판에서 찾아 말한다.
- 값만 옮기지 말고 판에서 보이는 까닭을 말한다. 값과 판이 맞지 않으면 판을 믿는다."""


if __name__ == "__main__":

    async def _main() -> None:
        from experiments.review_loop.cause.write import _engine

        async with _engine() as engine:
            print(await brief(engine, chess.Board(sys.argv[1])))

    asyncio.run(_main())
