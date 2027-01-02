"""판을 말로: 양쪽이 무엇을 노리는지를 주장으로 찾아, 사람의 말을 잴 때와 같은 저울에 올린다.

끝까지 맞는 주장만 말한다. 그래서 여기서 한 말을 사람이 그대로 되물으면 "통한다"는 답이 나온다.

    python -m experiments.review_loop.ask.read "FEN"
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path

import chess

from app.coach.korean import josa
from experiments.review_loop.ask import concept
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.effect import Effect
from experiments.review_loop.ask.tell import describe, plan
from experiments.review_loop.ask.weigh import Gauge, Link, Scales, Sheet
from experiments.review_loop.ask.terms import Checked
from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.evidence import skip
from experiments.review_loop.outlook.see import side_name


@dataclass(frozen=True)
class Plan:
    """한쪽이 노리는 일 하나."""

    who: chess.Color
    sheet: Sheet
    text: str

    @property
    def claim(self) -> Claim:
        return self.sheet.claim

    @property
    def gain(self) -> int:
        """그것만 고치면 사라지는 몫."""
        return 0 if self.sheet.fixed is None else self.sheet.fixed[0] - self.sheet.fixed[1]


async def read(scales: Scales, board: chess.Board, most: int = 2) -> list[Plan]:
    """둘 차례인 쪽부터, 양쪽이 노리는 일을 중요한 차례로."""
    found: list[Plan] = []
    for who in (board.turn, not board.turn):
        now = board if who == board.turn else skip(board)
        if now is not None:
            found += await _plans(scales, now, most)
    return found


async def points(scales: Scales, board: chess.Board, most: int = 3) -> list[Checked]:
    """이 판을 가르는 모양. 체스 용어로 부르고, 그것 하나만 없애면 형세가 달라지는 것만 든다."""
    found: list[Checked] = []
    for one in await scales.telling(board):
        if len(found) < most and not any(one.mark.term.name == f.mark.term.name and one.mark.side == f.mark.side for f in found):
            found.append(one)
    return found


async def _plans(scales: Scales, board: chess.Board, most: int) -> list[Plan]:
    who = board.turn
    wants = [e for s in concept.signs(board, not who) for e in concept.aims(board, s)]
    best: dict[tuple[object, object], Plan] = {}
    for move in await scales.good(board):
        own = [e for e in wants if scales.nearer(e, board, move)]
        if (wide := concept.grown(board, move)) is not None:
            own.append(wide)
        for effect in own:
            key = (effect.idea, effect.square)
            if key in best:
                continue
            sheet = await scales.weigh(Claim(board.fen(), move.uci(), effect))
            if sheet.broken is not Link.WHOLE or sheet.sign is None:
                continue
            told = Plan(who, sheet, plan(sheet))
            if sheet.fixed is None or told.gain >= 30:  # 있어도 형세를 바꾸지 않는 것은 말하지 않는다
                best[key] = told
    return sorted(best.values(), key=lambda p: -p.gain)[:most]


def said(plans: list[Plan], who: chess.Color) -> str:
    own = [p.text for p in plans if p.who == who]
    return " ".join(own) if own else f"{josa(side_name(who), '은/는')} 지금 약한 칸이나 뒤처진 폰, 공간으로 노릴 것이 뚜렷하지 않아요."


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fen")
    parser.add_argument("--depth", type=int, default=18)
    parser.add_argument("--store", type=Path, default=Path.home() / ".cache" / "smart-chess" / "ask.sqlite")
    told = parser.parse_args()
    async with RememberingEngine(told.store) as engine:
        board = chess.Board(told.fen)
        scales = Scales(engine, Gauge(depth=told.depth))
        plans = await read(scales, board)
        for one in await points(scales, board):
            print(f"[눈여겨볼 점] {describe(one, board)}")
        for who in (board.turn, not board.turn):
            print(f"[{side_name(who)}] {said(plans, who)}")


if __name__ == "__main__":
    asyncio.run(_main())
