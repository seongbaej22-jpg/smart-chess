"""사람이 둔 대국(Lichess, CC0)에서 실수를 모아 정답을 잰다.

    python -m evals_cause.review.collect --pgn 대국.pgn.zst --want 60 --none 20 --seed 7 --out sf16.jsonl
    STOCKFISH_PATH=<다른 판> python -m evals_cause.review.collect --again sf16.jsonl --out sf17.jsonl
    python -m evals_cause.review.collect --quiet --pgn 대국.pgn.zst --want 60 --none 10 --out quiet16.jsonl

--quiet는 기물을 잃지 않는 작은 실수를 모아 quiet.py로 잰다.

Lichess가 평가를 달아 둔 대국에서 크게 떨어진 수를 찾고, 정답은 facts.py로 새로 잰다. 한 대국에서 하나만 쓴다.
"""

from __future__ import annotations

import argparse
import io
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain, islice
from pathlib import Path
from random import Random

import chess
import chess.pgn

from evals_cause.engine import Engine
from evals_cause.review.contract import Mistake
from evals_cause.review.facts import Facts, Fate, Judge, Skip, harvest, passed, study
from evals_cause.review.quiet import Pass, Quiet, study_quiet

RATINGS = range(1500, 2200)
FIRST_PLY, DROP, EVEN = 8, 200, 250
CALM_DROPS, CALM_EVEN = range(90, 261), 200
BATCH, CHUNK, GLANCE = 128, 4, 60_000
_NAME = re.compile(r'\[Site "[^"]*/([^"/]+)"\]')


def mistakes(path: Path, random: Random, skip: float, calm: bool = False) -> Iterator[Mistake]:
    import zstandard

    with path.open("rb") as packed:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(packed), encoding="utf-8")
        head = ""
        for row in text:
            if row.startswith("["):
                head = row if row.startswith("[Event ") else head + row
            elif "%eval" in row and random.random() > skip:
                found = _pick(head, row, random, calm)
                if found is not None:
                    yield found


def _pick(head: str, moves: str, random: Random, calm: bool) -> Mistake | None:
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
        drop, even = sign * (scores[-2] - scores[-1]), abs(scores[-2])
        assert prior.move is not None
        if calm and drop in CALM_DROPS and even <= CALM_EVEN and _is_calm(node) or not calm and drop >= DROP and even <= EVEN:
            found.append((prior.parent.board().fen(), prior.move.uci(), node.move.uci()))
    if not found:
        return None
    fen, theirs, mine = random.choice(found)
    return Mistake(id=f"rv-{name[1]}", fen=fen, theirs=theirs, mine=mine)


def _is_calm(node: chess.pgn.ChildNode) -> bool:
    """상대 수도 내 수도 기물을 잡지 않고 체크도 없다."""
    prior = node.parent
    assert prior is not None and prior.parent is not None and prior.move is not None
    now = prior.board()
    quiet = not prior.parent.board().is_capture(prior.move) and not now.is_capture(node.move)
    return quiet and not now.is_check() and not node.board().is_check()


Found = Facts | Skip | Quiet | Pass


def _study(mistakes: Sequence[Mistake], quiet: bool, only: bool | None) -> list[Found]:
    """대부분 금방 걸러지므로 엔진 하나로 여럿을 잰다. only는 아이디어가 있는 판(True)이나 없는 판(False)만 찾을 때 준다."""
    with Engine() as engine:
        if quiet:
            return [study_quiet(engine, mistake, ideas_only=only is True) for mistake in mistakes]
        return [
            Skip.VAGUE if only is False and _seems_idea(engine, mistake) else study(engine, mistake) for mistake in mistakes
        ]


def _seems_idea(engine: Engine, mistake: Mistake) -> bool:
    """내가 쉬면 기물을 잃거나, 내 수 뒤에 잃는 기물이 없나. 아이디어가 없는 판만 찾을 때 싸게 거른다."""
    judge, now = Judge(engine, GLANCE), chess.Board(mistake.fen)
    now.push_uci(mistake.theirs)
    idle, later = passed(now), now.copy(stack=False)
    later.push_uci(mistake.mine)
    if now.is_check() or later.is_game_over():
        return True
    return harvest(later, judge.line(later)) is None or harvest(idle, judge.line(idle)) is not None


def _measure(
    pool: ProcessPoolExecutor, mistakes: Sequence[Mistake], quiet: bool, only: bool | None = None
) -> Iterator[Found]:
    chunks = [mistakes[i : i + CHUNK] for i in range(0, len(mistakes), CHUNK)]
    return chain.from_iterable(pool.map(partial(_study, quiet=quiet, only=only), chunks))


def load(path: Path) -> list[Facts]:
    return [Facts.model_validate_json(row) for row in path.read_text(encoding="utf-8").splitlines() if row]


def load_quiet(path: Path) -> list[Quiet]:
    return [Quiet.model_validate_json(row) for row in path.read_text(encoding="utf-8").splitlines() if row]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path)
    source.add_argument("--again", type=Path)
    parser.add_argument("--quiet", action="store_true", help="기물을 잃지 않는 실수를 모은다")
    parser.add_argument("--want", type=int, default=60, help="상대의 아이디어가 있던 실수")
    parser.add_argument("--none", type=int, default=20, help="상대의 아이디어가 없던 실수")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip", type=float, default=0.8, help="이 비율의 대국은 보지 않는다")
    parser.add_argument("--after", type=int, default=0, help="이미 본 실수의 수. 그다음부터 본다")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w", encoding="utf-8") as out:
        if args.again:
            first = load_quiet(args.again) if args.quiet else load(args.again)
            for facts in _measure(pool, [f.mistake for f in first], args.quiet):
                if isinstance(facts, Facts | Quiet):
                    out.write(facts.model_dump_json() + "\n")
                    out.flush()
            return
        left = {True: args.want, False: args.none}
        stream, seen = mistakes(args.pgn, Random(args.seed), args.skip, args.quiet), Counter[str]()
        stream = islice(stream, args.after, None)
        while any(left.values()) and (batch := list(islice(stream, BATCH))):
            only = None if all(left.values()) else bool(left[True])
            for facts in _measure(pool, batch, args.quiet, only):
                seen[facts.value if isinstance(facts, Skip | Pass) else facts.fate.value] += 1
                if isinstance(facts, Skip | Pass) or not left[facts.fate is not Fate.OWN]:
                    continue
                left[facts.fate is not Fate.OWN] -= 1
                out.write(facts.model_dump_json() + "\n")
            out.flush()
            print(f"{seen.total()}개 봄, 남은 몫 {left[True]}, {left[False]}: {dict(seen.most_common())}", flush=True)


if __name__ == "__main__":
    main()
