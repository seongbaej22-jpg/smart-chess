"""Lichess 퍼즐(CC0)에서 전술 문항을 고른다.

    python -m evals_cause.puzzles --csv puzzles.csv.zst --want 24 --seed 1 --out tactics_sf16.jsonl
    STOCKFISH_PATH=... python -m evals_cause.puzzles --again tactics_sf16.jsonl --out tactics_sf19.jsonl

사람이 둔 대국에서 나온 국면이다. 퍼즐의 주제 꼬리표와 판에서 찾은 모양이 같고, 다른 전술이 섞이지 않은 것만 쓴다.
레이팅은 RATINGS만 쓴다. 바깥 시험(experiments/search_lab/external)의 봉인 문항과 겹치지 않게, 그쪽이 쓰는 1400 이상은 뺐다.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import chess

from evals_cause.engine import Engine
from evals_cause.measure import Record
from evals_cause.tactics import Kind, Tactic, find, settle, weigh

RATINGS = range(900, 1400)
MIN_POPULARITY, MIN_PLAYS = 85, 300
LINES = range(4, 7)  # 상대의 실수, 전술, 대응, 잡기까지 네 수에서 여섯 수
PLAIN = frozenset(
    "opening middlegame endgame knightEndgame bishopEndgame rookEndgame queenEndgame queenRookEndgame "
    "short long crushing advantage master masterVsMaster superGM".split()
)


class Puzzle(Record):
    id: str
    kind: Kind
    fen: str  # 상대가 실수한 뒤, 전술을 두기 전
    line: tuple[str, ...]
    played: bool  # 전술을 이미 둔 판을 문항으로 쓸지


class Found(Record):
    puzzle: Puzzle
    tactic: Tactic | None


def read(path: Path) -> Iterator[Puzzle]:
    import zstandard

    with path.open("rb") as packed:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(packed), encoding="utf-8")
        try:
            for row in csv.DictReader(text):
                motifs = set(row["Themes"].split()) - PLAIN
                moves = row["Moves"].split()
                if len(motifs) != 1 or motifs & set(Kind) != motifs or len(moves) not in LINES:
                    continue
                if int(row["Rating"]) not in RATINGS or int(row["Popularity"]) < MIN_POPULARITY:
                    continue
                if int(row["NbPlays"]) < MIN_PLAYS:
                    continue
                board = chess.Board(row["FEN"])
                board.push_uci(moves[0])
                yield Puzzle(id=row["PuzzleId"], kind=Kind(motifs.pop()), fen=board.fen(), line=tuple(moves[1:]), played=False)
        except (zstandard.ZstdError, csv.Error, ValueError, TypeError):
            return  # 파일의 앞부분만 받아 쓰면 마지막 줄이 잘려 있다


def check(puzzle: Puzzle) -> Found:
    before, line = chess.Board(puzzle.fen), [chess.Move.from_uci(m) for m in puzzle.line]
    with Engine() as engine:
        tactic = find(before, settle(engine, before, line), puzzle.kind)
        return Found(puzzle=puzzle, tactic=tactic and weigh(engine, before, tactic, played=puzzle.played))


def check_again(found: Found) -> Found:
    if found.tactic is None:
        return found
    with Engine() as engine:
        again = weigh(engine, chess.Board(found.puzzle.fen), found.tactic, played=found.puzzle.played)
        return found.model_copy(update={"tactic": again})


def load(path: Path) -> list[Found]:
    return [Found.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def draw(path: Path, want: int, seed: int) -> list[Puzzle]:
    """종류마다 want개. 반은 이미 둔 판, 반은 두기 전의 판으로 한다."""
    random = Random(seed)
    pool: dict[Kind, list[Puzzle]] = {kind: [] for kind in Kind}
    for puzzle in read(path):
        line = [chess.Move.from_uci(m) for m in puzzle.line]
        if find(chess.Board(puzzle.fen), line, puzzle.kind):
            pool[puzzle.kind].append(puzzle)
    print(json.dumps({kind.value: len(found) for kind, found in pool.items()}))
    chosen = []
    for kind in Kind:
        for i, puzzle in enumerate(random.sample(pool[kind], want)):
            chosen.append(puzzle.model_copy(update={"played": i % 2 == 0}))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path)
    source.add_argument("--again", type=Path)
    parser.add_argument("--want", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.again:
            found = list(pool.map(check_again, load(args.again)))
        else:
            found = list(pool.map(check, draw(args.csv, args.want, args.seed)))
    args.out.write_text("".join(f.model_dump_json() + "\n" for f in found), encoding="utf-8")
    real = [f.puzzle.kind.value for f in found if f.tactic and f.tactic.is_real]
    print(f"{len(found)}개 가운데 확인된 것 {len(real)}: " + json.dumps({k.value: real.count(k.value) for k in Kind}))


if __name__ == "__main__":
    main()
