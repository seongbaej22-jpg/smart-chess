"""사람이 둔 대국(Lichess, CC0)에서 기운 국면을 한 판에 하나씩 무작위로 뽑는다.

    python -m evals_cause.games --pgn lichess_db_standard_rated_2013-01.pgn.zst --want 80 --seed 7 --out positions.json

play.py처럼 찾기 쉬운 국면만 고르지 않는다. 받은 파일의 앞부분에서만 대국을 고른다. 사람의 대국에서는 대개 기물 차이가
원인이므로, 자리와 구조가 원인인 판을 더 모을 때는 --level로 기물 점수가 같은 국면만 고른다.
"""

from __future__ import annotations

import argparse
import io
import json
from collections.abc import Iterator
from pathlib import Path
from random import Random

import chess
import chess.pgn

from evals_cause.edits import VALUE
from evals_cause.engine import Engine
from evals_cause.play import FIRST_PLY, pick

MIN_RATING, MIN_PLIES = 1600, 40
READ, CHANCE = 20_000, 0.1  # 앞의 READ판에서 이 비율만 본다


def games(path: Path, random: Random) -> Iterator[tuple[str, list[str]]]:
    import zstandard

    with path.open("rb") as packed:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(packed), encoding="utf-8")
        for _ in range(READ):
            headers = chess.pgn.read_headers(text) if random.random() > CHANCE else None
            if headers is not None:
                continue
            game = chess.pgn.read_game(text)
            if game is None:
                return
            ratings = [game.headers.get(f"{side}Elo", "?") for side in ("White", "Black")]
            if any(not r.isdigit() or int(r) < MIN_RATING for r in ratings):
                continue
            board, seen = game.board(), []
            for move in game.mainline_moves():
                board.push(move)
                if board.ply() >= FIRST_PLY and not board.is_check() and not board.is_game_over():
                    seen.append(board.fen())
            if board.ply() >= MIN_PLIES:
                yield game.headers["Site"].rsplit("/", 1)[-1], seen


def is_level(fen: str) -> bool:
    board = chess.Board(fen)
    return sum(VALUE[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values()) == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--want", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--level", action="store_true", help="기물 점수가 같은 국면만")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    random, found = Random(args.seed), []
    with Engine() as engine:
        for name, fens in games(args.pgn, random):
            fen = pick(random, engine, [f for f in fens if is_level(f)] if args.level else fens)
            if fen:
                found.append({"id": f"human-{name}", "source": "human", "fen": fen})
            if len(found) == args.want:
                break
    args.out.write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(f"{len(found)}국면")


if __name__ == "__main__":
    main()
