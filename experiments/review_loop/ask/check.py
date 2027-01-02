"""말과 판 사이가 어긋나지 않는지, 처음 보는 판에서 잰다. 정답을 사람이 적지 않아도 되는 것만 잰다.

- 되돌림: 판에서 주장을 뽑아 말로 적고, 그 말을 다시 들어 같은 주장이 되는가. (엔진을 쓰지 않는다)
- 흔들림: 엔진의 깊이를 바꿔도 같은 고리에서 끊기는가.

    python -m experiments.review_loop.ask.check cand.json --part 0 --of 4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter
from pathlib import Path

import chess

from app.coach.korean import josa
from experiments.review_loop.ask.claim import Claim
from experiments.review_loop.ask.effect import Effect, Relation, chances, happens
from experiments.review_loop.ask.listen import Ear
from experiments.review_loop.ask.tell import tell
from experiments.review_loop.ask.weigh import Gauge, Scales
from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.evidence import after, skip
from experiments.review_loop.words import kind_name, piece

# 수({m})와 의도({e})를 말하는 여러 말투. {m}은 '퀸을 c2로 보내', {e}는 '잡으려'처럼 끝난다
STYLES = (
    "{e}고 {mg} 건 왜 안 돼?",
    "나는 {e}는 의도로 {mp} 거야. 왜 안 통해?",
    "{mp} 건 {e}는 생각이었어. 별로야?",
    "{mi} 어때? {e}는 거야",
    "{e}면 {mi} 되지 않아?",
)


def effects(board: chess.Board, move: chess.Move) -> list[Effect]:
    """move가 정말 이루거나 이루게 해 주는 일."""
    side, then = board.turn, after(board, move.uci())
    free, was = skip(then), skip(board)
    wants = [Effect(Relation.CASTLES, side)]
    wants += [Effect(r, side, s) for s in chess.SquareSet(board.occupied_co[not side]) for r in (Relation.TAKES, Relation.HITS)]
    wants += [Effect(Relation.OPENS, side, file=f) for f in range(8)]
    wants += [Effect(Relation.STANDS, side, s, k) for s in chess.SQUARES if board.piece_at(s) is None and 24 <= s < 40 for k in (chess.KNIGHT, chess.BISHOP)]
    found = [e for e in wants if e.square is None or board.piece_type_at(e.square) != chess.KING or e.relation is Relation.HITS]
    found = [e for e in found if happens(e, board, move) or (free is not None and not chances(e, board) and chances(e, free))]
    if was is not None and not then.is_check():
        foes = [Effect(Relation.STANDS, not side, s, k, never=True) for s in chess.SQUARES if board.piece_at(s) is None for k in (chess.KNIGHT, chess.BISHOP, chess.QUEEN)]
        foes += [Effect(Relation.TAKES, not side, s, never=True) for s in chess.SquareSet(board.occupied_co[side] & ~board.kings)]
        found += [e for e in foes if chances(e, was) and not chances(e, then)]
    return found


def worded(effect: Effect, board: chess.Board) -> str:
    """'…려'로 끝나는 의도. 대답에 쓰는 말과 다르게, 사람이 하듯 줄여 말한다."""
    spot = "" if effect.square is None else chess.square_name(effect.square)
    name = "" if effect.square is None else piece(board, effect.square)
    if effect.never:
        if effect.relation is Relation.TAKES:
            return f"{josa(name, '을/를')} 지키려"
        return f"{josa(kind_name(effect.kind or chess.KNIGHT), '이/가')} {spot}에 못 오게 하려"
    if effect.relation in (Relation.TAKES, Relation.HITS):
        return f"{josa(name, '을/를')} {'잡으려' if effect.relation is Relation.TAKES else '압박하려'}"
    if effect.relation is Relation.OPENS:
        return f"{chess.FILE_NAMES[effect.file or 0]}파일을 열려"
    return "캐슬링하려" if effect.relation is Relation.CASTLES else f"{josa(kind_name(effect.kind or chess.KNIGHT), '을/를')} {spot}에 놓으려"


def spoken(move: chess.Move, effect: Effect, board: chess.Board, style: str) -> str:
    to = chess.square_name(move.to_square)
    if board.is_castling(move):
        going, past, given = "캐슬링하는", "캐슬링한", "캐슬링하면"
    elif board.is_capture(move):
        who = f"{josa(piece(board, move.from_square), '으로/로')} {to}"
        going, past, given = f"{who} 잡는", f"{who} 잡은", f"{who} 잡으면"
    else:
        who = f"{josa(piece(board, move.from_square), '을/를')} {josa(to, '으로/로')}"
        going, past, given = f"{who} 보내는", f"{who} 보낸", f"{who} 보내면"
    return style.format(e=worded(effect, board), mg=going, mp=past, mi=given)


def samples(fens: list[str], each: int, seed: int = 7) -> list[tuple[Claim, str]]:
    rng, found = random.Random(seed), []
    for fen in fens:
        board = chess.Board(fen)
        moves = [m for m in board.legal_moves if m.promotion is None]
        pairs = [(m, e) for m in rng.sample(moves, min(len(moves), 10)) for e in effects(board, m)]
        kinds = sorted({(e.relation.value, e.never) for _, e in pairs})
        for n in range(each if kinds else 0):  # 흔한 일만 뽑히지 않게 종류를 돌아가며
            want = kinds[n % len(kinds)]
            move, effect = rng.choice([p for p in pairs if (p[1].relation.value, p[1].never) == want])
            found.append((Claim(board.fen(), move.uci(), effect), spoken(move, effect, board, rng.choice(STYLES))))
    return found


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--each", type=int, default=20)
    parser.add_argument("--depths", type=int, nargs=2)
    parser.add_argument("--store", type=Path, default=Path("/tmp/ask-check.sqlite"))
    told = parser.parse_args()
    raw = json.loads(told.positions.read_text(encoding="utf-8"))
    fens = [c if isinstance(c, str) else c["fen"] if isinstance(c, dict) else c[1] for c in raw][told.part :: told.of]
    asked = samples(fens, told.each)
    if told.depths is None:
        right: Counter[str] = Counter()
        for claim, text in asked:
            heard = Ear(claim.board).hear(text).claim
            same = heard.move == claim.move and heard.effect == claim.effect
            right["맞음" if same else "틀림"] += 1
            if not same:
                print("틀림", claim.fen, text, "|", claim.move, claim.effect, "|", heard.move, heard.effect)
        print(dict(right))
        return
    async with RememberingEngine(told.store) as engine:
        low, high = (Scales(engine, Gauge(depth=d, wide=min(14, d))) for d in told.depths)
        for claim, text in asked:
            a, b = await low.weigh(claim), await high.weigh(claim)
            print("흔들림", claim.fen, "|", text, "|", a.broken.name, b.broken.name, round(a.lost, 1), round(b.lost, 1), "|", tell(b), flush=True)


if __name__ == "__main__":
    asyncio.run(_main())
