"""실력을 낮춘 Stockfish끼리 둔 대국에서, 룩이나 퀸이 열린 줄에 선 중반 국면을 모은다.

    python -m experiments.cause_combos.games --games 150 --seed 1 --out games1.jsonl

한 줄이 국면 하나이고 game은 대국 번호다. 배우는 쪽과 시험하는 쪽은 대국 단위로 나눠야 한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

import chess

from evals_cause.engine import Engine
from evals_cause.play import play
from experiments.cause_combos.conditions import holders

APART = 8  # 같은 대국에서 뽑는 두 국면 사이의 최소 수(반수)
PER_GAME = 5
LAST_PLY = 56
CROWDED = 8  # 폰과 킹을 뺀 기물이 이보다 적으면 킹이 가운데 있어도 위험하지 않은 끝내기다

# 가운데 줄이 일찍 열리는 오프닝. 처음부터 무작위로 두면 '열린 e파일 위의 캐슬링 못 한 킹'이 거의 안 나온다
OPENINGS = {
    "french_exchange": "e4 e6 d4 d5 exd5 exd5",
    "petrov": "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 d4 d5",
    "petrov_nc3": "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4 Nc3 Nxc3 dxc3",
    "berlin": "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Nxe4 Re1 Nd6 Nxe5 Be7",
    "scotch_four_knights": "e4 e5 Nf3 Nc6 Nc3 Nf6 d4 exd4 Nxd4 Bb4 Nxc6 bxc6 Bd3 d5 exd5 cxd5",
    "caro_exchange": "e4 c6 d4 d5 exd5 cxd5",
    "caro_nf6": "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Nxf6+ exf6",
    "scandinavian": "e4 d5 exd5 Qxd5 Nc3 Qa5",
    "danish": "e4 e5 d4 exd4 c3 dxc3 Nxc3",
    "center_game": "e4 e5 d4 exd4 Qxd4 Nc6 Qe3 Nf6",
    "vienna_open": "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4",
    "two_knights": "e4 e5 Nf3 Nc6 Bc4 Nf6 d4 exd4 e5 d5",
    "italian_centre": "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d4 exd4 cxd4 Bb4+",
    "qga": "d4 d5 c4 dxc4 e4 e5 Nf3 exd4",
    "sicilian_alapin": "e4 c5 c3 d5 exd5 Qxd5 d4 cxd4 cxd4",
    "slav_exchange": "d4 d5 c4 c6 cxd5 cxd5",
}


def openings() -> dict[str, chess.Board]:
    boards = {}
    for name, line in OPENINGS.items():
        board = chess.Board()
        for san in line.split():
            board.push_san(san)
        boards[name] = board
    return boards


def pick(random: Random, fens: list[str]) -> list[str]:
    """드문 국면(상대 킹이 줄 위에 있거나 아직 캐슬링하지 않은 판)을 먼저 고른다."""
    ranked = sorted((-_rarity(chess.Board(fen)), random.random(), ply) for ply, fen in enumerate(fens))
    chosen: list[int] = []
    for rarity, _, ply in ranked:
        if rarity == 0 or len(chosen) == PER_GAME:
            break
        if all(abs(ply - other) >= APART for other in chosen):
            chosen.append(ply)
    return [fens[ply] for ply in sorted(chosen)]


def _rarity(board: chess.Board) -> int:
    score = 0
    if chess.popcount(board.occupied & ~board.pawns & ~board.kings) < CROWDED:
        return 0
    for file, side in holders(board):
        king = board.king(not side)
        assert king is not None
        on_file = chess.square_file(king) == file
        home = king == (chess.E8 if side else chess.E1)
        score = max(score, 1 + 2 * on_file + home)
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    random, starts = Random(args.seed), openings()
    with Engine() as engine, args.out.open("w", encoding="utf-8") as out:
        for number in range(args.games):
            name = random.choice(sorted(starts))
            fens = play(random, engine, LAST_PLY, starts[name], (2, 4, 6))
            for fen in pick(random, fens):
                out.write(json.dumps({"game": f"{name}/{args.seed}-{number}", "fen": fen}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
