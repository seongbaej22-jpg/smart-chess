"""대화 하나를 통째로 받아, 한마디마다 무엇을 알아들었고 어떻게 판정했는지까지 돌려준다. LLM 없이 엔진만 쓴다.

채점기와 화면이 함께 쓰는 입출력이다.

    python -m experiments.review_loop.ask.answer "FEN" "c5 약한 칸을 차지하려고 나이트를 b3으로 보냈어" "상대가 a5로 밀면?"
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from experiments.review_loop.ask.concept import IDEA_KO
from experiments.review_loop.ask.effect import Idea, Relation
from experiments.review_loop.ask.talk import Answer, Talk
from experiments.review_loop.ask.weigh import Gauge, Link
from experiments.review_loop.engine import RememberingEngine

ASKED, UNREAD = "되묻는다", "못 알아들었다"
VERDICT = {
    Link.LEGAL: "둘 수 없다", Link.SEEN: "판이 말과 다르다", Link.LINKED: "수와 이어지지 않는다", Link.HOLDS: "상대가 막는다",
    Link.BEST: "얻는 것보다 잃는 것이 크다", Link.WHOLE: "통한다",
}  # fmt: skip


def told(answer: Answer, near: float = Gauge().near) -> dict[str, Any]:
    """{text, meant: {idea, spot, move, reply}, verdict, stop}"""
    claim, sheet, effect = answer.claim, answer.sheet, answer.claim.effect
    spot = None if effect is None or effect.square is None else effect.square
    if effect is not None and spot is not None and effect.idea is Idea.BACKWARD and effect.relation is Relation.STANDS:
        spot -= 8 if effect.who == chess.WHITE else -8  # 못 나오게 하려는 칸이 아니라 폰의 칸을 적는다
    meant = {
        "idea": IDEA_KO[effect.idea] if effect is not None and effect.idea is not None else None,
        "spot": None if spot is None else chess.square_name(spot), "move": claim.move, "reply": claim.reply,
    }  # fmt: skip
    if sheet is None:
        return {"text": answer.text, "meant": meant, "verdict": ASKED if answer.asked else UNREAD, "stop": None}
    broken = sheet.broken
    if broken is Link.WORTH:  # 이루어도 쓸모없다는 말은 수가 괜찮은지로 나눈다
        broken = Link.WHOLE if sheet.lost <= near else Link.BEST
    return {"text": answer.text, "meant": meant, "verdict": VERDICT[broken], "stop": sheet.answer if broken is Link.HOLDS else None}


async def converse(engine: StockfishEngine, fen: str, turns: Sequence[str], gauge: Gauge | None = None) -> list[dict[str, Any]]:
    """fen은 사람이 수를 두기 전의 판이고, 사람이 둘 차례다."""
    talk = Talk(engine, chess.Board(fen), gauge=gauge)
    return [told(await talk.say(text)) for text in turns]


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fen")
    parser.add_argument("turns", nargs="+")
    parser.add_argument("--depth", type=int, default=18)
    parser.add_argument("--store", type=Path, default=Path.home() / ".cache" / "smart-chess" / "ask.sqlite")
    args = parser.parse_args()
    async with RememberingEngine(args.store) as engine:
        for text, one in zip(args.turns, await converse(engine, args.fen, args.turns, Gauge(depth=args.depth)), strict=True):
            print(f"Q. {text}\n{json.dumps(one, ensure_ascii=False, indent=1)}\n")


if __name__ == "__main__":
    asyncio.run(_main())
