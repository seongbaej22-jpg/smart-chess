"""사람이 둔 대국(Lichess, CC0)의 판에서 생각을 모으고, 통하는지 잰다.

    python -m evals_cause.dialogue.collect --pgn 대국.pgn.zst --boards 300 --seed 7 --out a16.jsonl
    python -m evals_cause.dialogue.collect --pgn 대국.pgn.zst --only "약한 칸" …      드문 개념이 정말 있는 판만 골라 잰다
    STOCKFISH_PATH=<다른 판> python -m evals_cause.dialogue.collect --again a16.jsonl --out a17.jsonl
"""

from __future__ import annotations

import argparse
import io
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from random import Random

import chess
import chess.pgn

from evals_cause.dialogue.contract import Idea
from evals_cause.dialogue.geometry import holds
from evals_cause.dialogue.truth import COST, FINE, Judge, Truth, Wish, links, wishes
from evals_cause.engine import Engine
from evals_cause.outlook.facts import is_even

LEVEL, PLIES = 120, range(18, 60)
TRIES = 2  # 한 판에서 갈래마다 이만큼까지만 잰다
# 흔한 갈래는 일부 판에서만 재서, 드문 "통한다"와 "막는다"에 시간을 쓴다
ODDS = {"good": 1.0, "fair": 1.0, "untrue": 0.5, "apart": 0.12, "poor": 0.12}
CHUNK = 4


def boards(path: Path, random: Random, skip: float, only: Idea | None = None) -> Iterator[str]:
    """평가가 달린 대국에서 비슷한 판 하나씩."""
    import zstandard

    with path.open("rb") as packed:
        for row in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(packed), encoding="utf-8"):
            if "%eval" not in row or random.random() < skip:
                continue
            game = chess.pgn.read_game(io.StringIO(f"{row}\n"))
            fit = []
            for ply, node in enumerate(game.mainline() if game is not None else ()):
                score = node.eval()
                if score is None:
                    break
                if ply in PLIES and abs(score.white().score(mate_score=10_000) or 0) <= LEVEL and is_even(node.board()):
                    fit.append(node.board().fen())
            if only:
                fit = [f for f in fit if _real(f, only)]
            if fit:
                yield random.choice(fit)


def _real(fen: str, idea: Idea) -> list[Wish]:
    """그 개념이 판에 정말 있고 수와도 이어지는 생각."""
    board = chess.Board(fen)
    return [w for w in wishes(board, []) if w.idea is idea and holds(idea, board, chess.parse_square(w.spot), board.turn)]


def _group(wish: Wish, lost: int) -> str:
    if not links(wish):
        return "apart"
    if holds(wish.idea, board := chess.Board(wish.fen), chess.parse_square(wish.spot), board.turn) is False:
        return "untrue" if lost <= FINE else "poor"
    return "good" if lost <= FINE else "fair" if lost < COST else "poor"


def _gather(task: tuple[Sequence[str], int, Idea | None]) -> list[Truth]:
    fens, seed, only = task
    found = []
    with Engine() as engine:
        judge = Judge(engine)
        for fen in fens:
            board, random = chess.Board(fen), Random(f"{seed}{fen}")
            groups = defaultdict[tuple[Idea, str], list[Wish]](list)
            loss = {m: judge.top(board)[0][1] - cp for m, cp, _ in judge.top(board)}
            tops = [m for m, lost in loss.items() if lost <= FINE]
            for wish in _real(fen, only) if only else wishes(board, tops):
                groups[wish.idea, _group(wish, loss.get(chess.Move.from_uci(wish.move), COST))].append(wish)
            for (_, name), group in groups.items():
                if random.random() < ODDS[name]:
                    most = TRIES if name in ("good", "fair") else 1
                    found += [t for w in random.sample(group, min(most, len(group))) if (t := judge.judge(w))]
    return found


def _again(task: Sequence[Wish]) -> list[Truth]:
    with Engine() as engine:
        judge = Judge(engine)
        return [t for w in task if (t := judge.judge(w))]


def load(path: Path) -> list[Truth]:
    return [Truth.model_validate_json(row) for row in path.read_text(encoding="utf-8").splitlines() if row]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path)
    source.add_argument("--again", type=Path)
    parser.add_argument("--boards", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip", type=float, default=0.9)
    parser.add_argument("--only", type=Idea, choices=list(Idea))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seen = Counter[str]()
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w", encoding="utf-8") as out:
        if args.again:
            wished = [t.wish for t in load(args.again)]
            results = pool.map(_again, [wished[i : i + 8] for i in range(0, len(wished), 8)])
        else:
            fens = list(islice(boards(args.pgn, Random(args.seed), args.skip, args.only), args.boards))
            results = pool.map(_gather, [(fens[i : i + CHUNK], args.seed, args.only) for i in range(0, len(fens), CHUNK)])
        for truths in results:
            for truth in truths:
                seen[f"{truth.wish.idea.value} {truth.verdict.value}"] += 1
                out.write(truth.model_dump_json() + "\n")
            out.flush()
    print(dict(seen.most_common()))


if __name__ == "__main__":
    main()
