"""사람이 둔 대국(Lichess, CC0)에서 구도 판을 모은다.

    python -m evals_cause.outlook.collect --pgn 대국.pgn.zst --want 50 --seed 7 --out a16.jsonl
    STOCKFISH_PATH=<다른 판> python -m evals_cause.outlook.collect --again a16.jsonl --out a17.jsonl
"""

from __future__ import annotations

import argparse
import io
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from random import Random

import chess
import chess.pgn

from evals_cause.engine import Engine
from evals_cause.outlook.contract import Position
from evals_cause.outlook.facts import LEAD, Facts, Skip, is_even, study

RATINGS = range(1500, 2300)
FIRST_PLY, STEADY = 20, 50  # 첫 몇 수는 빼고, 앞뒤 수에서 평가가 이보다 덜 흔들린 판만
AWAY = (-14, -8, -4, 4, 8, 14)  # 같은 대국에서 이만큼 떨어진 장면을 헷갈리는 판으로 쓴다
BATCH, CHUNK = 64, 4
_NAME = re.compile(r'\[Site "[^"]*/([^"/]+)"\]')
Found = tuple[Position, tuple[str, ...]]


def positions(path: Path, random: Random, skip: float) -> Iterator[Found]:
    import zstandard

    with path.open("rb") as packed:
        head = ""
        for row in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(packed), encoding="utf-8"):
            if row.startswith("["):
                head = row if row.startswith("[Event ") else head + row
            elif "%eval" in row and random.random() > skip and (found := _pick(head, row, random)):
                yield found


def _pick(head: str, moves: str, random: Random) -> Found | None:
    ratings, name = [int(r) for r in re.findall(r'Elo "(\d+)"', head)], _NAME.search(head)
    if name is None or len(ratings) != 2 or any(r not in RATINGS for r in ratings):
        return None
    game = chess.pgn.read_game(io.StringIO(f"{head}\n{moves}\n"))
    boards, scores = [], list[int]()
    for node in game.mainline() if game is not None else ():
        score = node.eval()
        if score is None:
            break
        boards.append(node.board())
        scores.append(score.white().score(mate_score=10_000) or 0)
    fit = [
        i
        for i in range(FIRST_PLY, len(boards) - 1)
        if abs(scores[i]) in LEAD and max(scores[i - 1 : i + 2]) - min(scores[i - 1 : i + 2]) <= STEADY and is_even(boards[i])
    ]
    if not fit:
        return None
    at = random.choice(fit)
    siblings = tuple(boards[at + n].fen() for n in AWAY if 0 <= at + n < len(boards))
    return Position(id=f"ol-{name[1]}", fen=boards[at].fen()), siblings


def _study(found: Sequence[Found]) -> list[Facts | Skip]:
    results: list[Facts | Skip] = []
    with Engine() as engine:
        for position, siblings in found:
            facts = study(engine, position)
            results.append(facts if isinstance(facts, Skip) else facts.model_copy(update={"siblings": siblings}))
    return results


def load(path: Path) -> list[Facts]:
    return [Facts.model_validate_json(row) for row in path.read_text(encoding="utf-8").splitlines() if row]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path)
    source.add_argument("--again", type=Path)
    parser.add_argument("--want", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip", type=float, default=0.8, help="이 비율의 대국은 보지 않는다")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    again = [(f.position, f.siblings) for f in load(args.again)] if args.again else []
    stream = iter(again) if again else positions(args.pgn, Random(args.seed), args.skip)
    left, seen = len(again) or args.want, Counter[str]()
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w", encoding="utf-8") as out:
        while left > 0 and (batch := list(islice(stream, BATCH))):
            for results in pool.map(_study, [batch[i : i + CHUNK] for i in range(0, len(batch), CHUNK)]):
                for facts in results:
                    seen[facts.value if isinstance(facts, Skip) else "구도 판"] += 1
                    if isinstance(facts, Facts) and left > 0:
                        left -= 1
                        out.write(facts.model_dump_json() + "\n")
                out.flush()
            print(f"{seen.total()}개 봄, 남은 몫 {left}: {dict(seen.most_common())}", flush=True)


if __name__ == "__main__":
    main()
