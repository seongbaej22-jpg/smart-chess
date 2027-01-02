"""한 판을 두고 이어지는 문답. 기억하는 것은 마지막 주장 하나와 이야기하던 대목뿐이다.

    python -m experiments.review_loop.ask.talk "FEN" --line "a6a5 d1c2 e8g8" --topic c6
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from pathlib import Path

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.ask import concept
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.listen import Ear
from experiments.review_loop.ask.name import names as term_names
from experiments.review_loop.ask.tell import barred, tell
from experiments.review_loop.ask.weigh import Gauge, Link, Scales, Sheet
from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.words import given

STORE = Path.home() / ".cache" / "smart-chess" / "ask.sqlite"


@dataclass(frozen=True)
class Answer:
    text: str
    claim: Claim
    sheet: Sheet | None = None
    barred: bool = False  # 둘 수 없는 수를 말했다


class Talk:
    def __init__(self, engine: StockfishEngine, start: chess.Board, line: tuple[str, ...] = (), topic: chess.Square | None = None, gauge: Gauge | None = None) -> None:
        self.ear, self.scales = Ear(start, line, topic), Scales(engine, gauge)
        self.claim: Claim | None = None
        self.shown: set[concept.Sign] = set()  # 이미 설명한 약점

    async def say(self, text: str) -> Answer:
        heard = self.ear.hear(text, self.claim)
        board = heard.claim.board
        if heard.barred is not None:
            return Answer(barred(board, *heard.barred), heard.claim, barred=True)
        if heard.options:
            names = [given(board, uci).removesuffix("면") for uci in heard.options[:3]]
            return Answer(f"어느 수를 말씀하시는 거예요? {', '.join(f'{n}면' for n in names)} 중에 골라 주세요.", heard.claim)
        if heard.ask:
            self.claim = heard.claim  # 말한 수는 기억해 두고, 다음 말에서 뜻만 채운다
            return Answer(heard.ask, heard.claim)
        if heard.vague:
            return Answer("어떤 수로 무엇을 하려는 생각인지 잘 못 알아들었어요. 기물이나 칸을 함께 말씀해 주세요.", heard.claim)
        self.claim = heard.claim
        if heard.claim.move is None:  # 뜻만 듣고 수를 못 읽었으면 판정하지 않는다
            return Answer("그 생각으로 어떤 수를 두려는 건가요? 기물과 가는 칸을 함께 말씀해 주세요.", heard.claim)
        sheet = await self.scales.weigh(heard.claim)
        self.ear.follow(heard.claim.fen, [line.moves for line in (sheet.mine, sheet.best, sheet.other) if line is not None and line.moves])
        known = sheet.sign in self.shown
        if sheet.sign is not None and sheet.broken is Link.WHOLE:
            self.shown.add(sheet.sign)
        text = tell(sheet, heard.fresh, heard.again, known)
        if heard.claim.effect is None and sheet.broken is Link.WHOLE and not heard.again:
            text = " ".join([text, *await term_names(self.scales, sheet, 1)])
        return Answer(text, heard.claim, sheet)


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fen")
    parser.add_argument("--line", default="")
    parser.add_argument("--topic")
    parser.add_argument("--ask", action="append", default=[])
    parser.add_argument("--store", type=Path, default=STORE)
    told = parser.parse_args()
    async with RememberingEngine(told.store) as engine:
        talk = Talk(engine, chess.Board(told.fen), tuple(told.line.split()), chess.parse_square(told.topic) if told.topic else None)
        if told.ask:
            for text in told.ask:
                print(f"Q. {text}\nA. {(await talk.say(text)).text}\n", flush=True)
            return
        while text := (await asyncio.to_thread(input, "> ")).strip():
            print((await talk.say(text)).text, flush=True)


if __name__ == "__main__":
    asyncio.run(_main())
