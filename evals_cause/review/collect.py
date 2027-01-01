"""사람이 둔 대국(Lichess, CC0)에서 실수를 모아 정답을 잰다.

    python -m evals_cause.review.collect --pgn 대국.pgn.zst --want 60 --none 20 --seed 7 --out sf16.jsonl
    STOCKFISH_PATH=<19> python -m evals_cause.review.collect --again sf16.jsonl --out sf19.jsonl

Lichess가 평가를 달아 둔 대국에서 크게 떨어진 수를 찾고, 정답은 facts.py로 새로 잰다. 한 대국에서 하나만 쓴다.
"""

from __future__ import annotations

import argparse
import io
import re
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from random import Random

import chess
import chess.pgn

from evals_cause.engine import Engine
from evals_cause.review.contract import Mistake
from evals_cause.review.facts import Facts, Fate, Skip, study

RATINGS = range(1500, 2200)
FIRST_PLY, DROP, EVEN = 8, 200, 250
BATCH = 24
_NAME = re.compile(r'\[Site "[^"]*/([^"/]+)"\]')


def mistakes(path: Path, random: Random, skip: float) -> Iterator[Mistake]:
    import zstandard

    with path.open("rb") as packed:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(packed), encoding="utf-8")
        head = ""
        for row in text:
            if row.startswith("["):
                head = row if row.startswith("[Event ") else head + row
            elif "%eval" in row and random.random() > skip:
                found = _pick(head, row, random)
                if found is not None:
                    yield found


def _pick(head: str, moves: str, random: Random) -> Mistake | None:
    ratings = [int(r) for r in re.findall(r'Elo "(\d+)"', head)]
    name = _NAME.search(head)
    if name is None or len(ratings) != 2 or any(r not in RATINGS for r in ratings):
        return None
    game = chess.pgn.read_game(io.StringIO(f"{head}\n{moves}\n"))
    found, scores = [], [20]
    for node in game.mainline() if game is not None else ():
        score = node.eval()
        if score is None:
            break
        scores.append(max(-1000, min(1000, score.white().score(mate_score=10_000) or 0)))
        ply, prior = len(scores) - 1, node.parent
        sign = 1 if not node.board().turn else -1
        if ply < FIRST_PLY or prior.parent is None or prior.parent.move is None and ply > 2:
            continue
        if sign * (scores[-2] - scores[-1]) >= DROP and abs(scores[-2]) <= EVEN:
            assert prior.move is not None
            found.append((prior.parent.board().fen(), prior.move.uci(), node.move.uci()))
    if not found:
        return None
    fen, theirs, mine = random.choice(found)
    return Mistake(id=f"rv-{name[1]}", fen=fen, theirs=theirs, mine=mine)


def _study(mistake: Mistake) -> Facts | Skip:
    with Engine() as engine:
        return study(engine, mistake)


def _again(first: Facts) -> Facts | Skip:
    return _study(first.mistake)


def load(path: Path) -> list[Facts]:
    return [Facts.model_validate_json(row) for row in path.read_text(encoding="utf-8").splitlines() if row]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path)
    source.add_argument("--again", type=Path)
    parser.add_argument("--want", type=int, default=60, help="상대의 아이디어가 있던 실수")
    parser.add_argument("--none", type=int, default=20, help="상대의 아이디어가 없던 실수")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip", type=float, default=0.8, help="이 비율의 대국은 보지 않는다")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w", encoding="utf-8") as out:
        if args.again:
            for facts in pool.map(_again, load(args.again)):
                if isinstance(facts, Facts):
                    out.write(facts.model_dump_json() + "\n")
                    out.flush()
            return
        left = {True: args.want, False: args.none}
        stream, seen = mistakes(args.pgn, Random(args.seed), args.skip), Counter[str]()
        while any(left.values()) and (batch := list(islice(stream, BATCH))):
            for facts in pool.map(_study, batch):
                seen[facts.value if isinstance(facts, Skip) else facts.fate.value] += 1
                if isinstance(facts, Skip) or not left[facts.fate is not Fate.OWN]:
                    continue
                left[facts.fate is not Fate.OWN] -= 1
                out.write(facts.model_dump_json() + "\n")
            out.flush()
            print(f"{seen.total()}개 봄, 남은 몫 {left[True]}, {left[False]}: {dict(seen.most_common())}", flush=True)


if __name__ == "__main__":
    main()
