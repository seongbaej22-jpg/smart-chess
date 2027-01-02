"""대화 하나를 통째로 받아, 한마디마다 무엇을 알아들었고 어떻게 판정했는지까지 돌려준다. LLM 없이 엔진만 쓴다.

채점하는 쪽은 reply(Talk, 설정) → list[Reply]를 부른다. 설정은 depth, wide, near만 읽는다.

    python -m experiments.review_loop.ask.answer "FEN" "c5 약한 칸을 차지하려고 나이트를 b3으로 보냈어" "상대가 a5로 밀면?"
"""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from evals_cause.dialogue.contract import Idea as Word
from evals_cause.dialogue.contract import Meant, Reply, Verdict
from evals_cause.dialogue.contract import Talk as Told
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.concept import IDEA_KO, MINORS
from experiments.review_loop.ask.effect import Effect, Idea, Relation
from experiments.review_loop.ask.talk import Answer, Talk
from experiments.review_loop.ask.tell import tell
from experiments.review_loop.ask.weigh import Gauge, Link, Scales
from experiments.review_loop.engine import RememberingEngine

_VERDICT = {
    Link.LEGAL: Verdict.UNTRUE, Link.SEEN: Verdict.UNTRUE, Link.LINKED: Verdict.UNLINKED,
    Link.HOLDS: Verdict.STOPPED, Link.BEST: Verdict.COSTLY, Link.WHOLE: Verdict.WORKS,
}  # fmt: skip


def told(answer: Answer, fen: str, near: float) -> Reply:
    claim, sheet, effect = answer.claim, answer.sheet, answer.claim.effect
    spot = None if effect is None else effect.square
    if effect is not None and spot is not None and effect.idea is Idea.BACKWARD and effect.relation is Relation.STANDS:
        spot -= 8 if effect.who == chess.WHITE else -8  # 못 나오게 하려는 칸이 아니라 폰의 칸을 적는다
    meant = Meant(
        idea=Word(IDEA_KO[effect.idea]) if effect is not None and effect.idea is not None else None,
        spot=None if spot is None else chess.square_name(spot), move=claim.move, reply=claim.reply,
    )  # fmt: skip
    if sheet is None:
        return Reply(text=answer.text, meant=meant, verdict=Verdict.UNTRUE if answer.barred else Verdict.ASK)
    broken = sheet.broken
    if broken is Link.WORTH:  # 이루어도 쓸모없다는 말은 수가 괜찮은지로 나눈다
        broken = Link.WHOLE if sheet.lost <= near else Link.BEST
    line: tuple[str, ...] = ()
    if claim.fen == fen and sheet.mine is not None and claim.move is not None:
        pushed = sheet.follow is not None and sheet.answer is not None and broken is not Link.HOLDS and not (effect is not None and effect.never)
        line = (claim.move, sheet.answer or "", *sheet.follow.moves) if pushed and sheet.follow is not None else sheet.mine.moves
    return Reply(text=answer.text, meant=meant, verdict=_VERDICT[broken], stop=sheet.answer if broken is Link.HOLDS else None, line=line[:8])


def meant_claim(fen: str, meant: Meant) -> Claim:
    """뜻을 이미 옮겨 받은 말을 주장으로. 말을 알아듣는 일은 모델이 하고, 여기서는 판정만 한다."""
    board = chess.Board(fen)
    side, spot = board.turn, chess.parse_square(meant.spot) if meant.spot else None
    step = chess.Move.from_uci(meant.move) if meant.move else None
    effect = None
    if meant.idea is Word.SPACE and spot is None and step is not None and board.piece_type_at(step.from_square) == chess.PAWN:
        spot = step.to_square  # 공간은 미는 폰이 설 칸으로 잰다
    if meant.idea is not None and spot is not None:
        idea = next(i for i, name in IDEA_KO.items() if name == meant.idea.value)
        mover = board.piece_type_at(step.from_square) if step else None
        if idea is Idea.BACKWARD:
            mine = board.color_at(spot) == side
            effect = Effect(Relation.TAKES, not side, spot, never=True, idea=idea) if mine else Effect(Relation.HITS, side, spot, idea=idea)
        elif idea is Idea.SPACE:
            effect = Effect(Relation.STANDS, side, spot, chess.PAWN, idea=idea)
        else:
            effect = Effect(Relation.STANDS, side, spot, mover if mover in MINORS else None, idea=idea)
    return Claim(board.fen(), meant.move, effect, meant.reply)


def judge(fen: str, meant: Meant, config: Mapping[str, Any]) -> Reply:
    """뜻 하나를 재어 판정과 까닭을 돌려준다. 설정은 reply와 같다."""
    gauge = Gauge(**{k: config[k] for k in ("depth", "wide", "near") if k in config})

    async def once() -> Reply:
        async with RememberingEngine(Path(os.environ.get("ASK_STORE") or ":memory:")) as engine:
            claim = meant_claim(fen, meant)
            if claim.move is None:
                return Reply(text="그 생각으로 어떤 수를 두려는 건가요?", meant=meant, verdict=Verdict.ASK)
            sheet = await Scales(engine, gauge).weigh(claim)
            return told(Answer(tell(sheet), claim, sheet), claim.fen, gauge.near).model_copy(update={"meant": meant})

    return asyncio.run(once())


async def converse(engine: StockfishEngine, fen: str, turns: Sequence[str], gauge: Gauge | None = None) -> list[Reply]:
    """fen은 사람이 수를 두기 전의 판이고, 사람이 둘 차례다."""
    talk, start = Talk(engine, chess.Board(fen), gauge=gauge), chess.Board(fen).fen()
    return [told(await talk.say(text), start, (gauge or Gauge()).near) for text in turns]


def reply(talk: Told, config: Mapping[str, Any]) -> list[Reply]:
    """봉인된 문항이 디스크에 남지 않도록, ASK_STORE를 정하지 않으면 메모리에만 기억한다."""
    gauge = Gauge(**{k: config[k] for k in ("depth", "wide", "near") if k in config})

    async def once() -> list[Reply]:
        async with RememberingEngine(Path(os.environ.get("ASK_STORE") or ":memory:")) as engine:
            return await converse(engine, talk.fen, talk.turns, gauge)

    return asyncio.run(once())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fen")
    parser.add_argument("turns", nargs="+")
    parser.add_argument("--depth", type=int, default=Gauge().depth)
    args = parser.parse_args()
    for text, one in zip(args.turns, reply(Told(id="cli", fen=args.fen, turns=args.turns), {"depth": args.depth}), strict=True):
        print(f"Q. {text}\nA. {one.text}\n   {one.verdict.value} {one.meant.model_dump()} {one.stop or ''}\n")


if __name__ == "__main__":
    main()
