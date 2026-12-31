"""실력을 낮춘 Stockfish끼리 둔 대국에서 기운 국면을 무작위로 하나씩 뽑는다.

    python -m evals_cause.play --games 40 --seed 1 --out games.json

찾기 쉬운 국면만 고르지 않는다. '핵심 원인이 뚜렷한 판이 얼마나 되는가'를 치우치지 않게 재기 위해서다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

import chess
import chess.engine

from evals_cause.engine import Engine, engine_path
from evals_cause.measure import CONFIRM_NODES, MIN_LEAD_CP

RATINGS, NODES = (1350, 1500, 1700, 1900, 2100), 5_000
FIRST_PLY, LAST_PLY, WON_CP = 14, 120, 1000


def play(
    random: Random,
    opening: Engine,
    last_ply: int = LAST_PLY,
    start: chess.Board | None = None,
    shuffles: tuple[int, ...] = (6, 8, 10),
) -> list[str]:
    board = start.copy() if start is not None else chess.Board()
    for _ in range(random.choice(shuffles)):
        quiet = [m for m in board.legal_moves if abs(_after(opening, board, m)) < 90]
        if not quiet:
            break
        board.push(random.choice(quiet))
    ratings = {side: random.choice(RATINGS) for side in chess.COLORS}
    seen = []
    with chess.engine.SimpleEngine.popen_uci(engine_path()) as player:
        while not board.is_game_over(claim_draw=True) and board.ply() < last_ply:
            player.configure({"UCI_LimitStrength": True, "UCI_Elo": ratings[board.turn]})
            move = player.play(board, chess.engine.Limit(nodes=NODES)).move
            if move is None:
                break
            board.push(move)
            if board.ply() >= FIRST_PLY and not board.is_check() and not board.is_game_over():
                seen.append(board.fen())
    return seen


def _after(engine: Engine, board: chess.Board, move: chess.Move) -> int:
    view = board.copy(stack=False)
    view.push(move)
    return engine.white_cp(view, 1_000)


def pick(random: Random, engine: Engine, fens: list[str]) -> str | None:
    """기운 국면 가운데 하나. 이미 승부가 난 판은 뺀다."""
    random.shuffle(fens)
    for fen in fens[:12]:
        if MIN_LEAD_CP <= abs(engine.white_cp(chess.Board(fen), CONFIRM_NODES)) <= WON_CP:
            return fen
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    random = Random(args.seed)
    with Engine() as engine:
        fens = [pick(random, engine, play(random, engine)) for _ in range(args.games)]
    args.out.write_text(json.dumps([f for f in fens if f], ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
