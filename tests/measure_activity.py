"""기물 활동성의 종류별 평균과 표준편차를 재는 도구. app/analyzer/activity.py의 _TYPICAL을 정할 때 쓴다.

엔진끼리 빠르게 둔 대국에서 15수째부터 6수마다 모든 기물의 점수를 모은다. 약 1분 걸린다.

    python tests/measure_activity.py [대국 수] [난수 씨앗]
"""

from __future__ import annotations

import os
import random
import statistics
import sys
from collections import defaultdict

import chess
import chess.engine

from app.analyzer.activity import activity_of

PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
OPENING_PLIES, FIRST_PLY, EVERY, MAX_PLIES = 8, 14, 6, 90


def measure(games: int, seed: int) -> dict[chess.PieceType, list[float]]:
    picker = random.Random(seed)
    scores: defaultdict[chess.PieceType, list[float]] = defaultdict(list)
    engine = chess.engine.SimpleEngine.popen_uci(os.environ.get("STOCKFISH_PATH", "stockfish"))
    with engine:
        for _ in range(games):
            board = chess.Board()
            for ply in range(MAX_PLIES):
                if board.is_game_over():
                    break
                if ply < OPENING_PLIES:  # 첫 수들은 좋은 수 여섯 개에서 골라 대국마다 다르게 한다
                    lines = engine.analyse(board, chess.engine.Limit(depth=5), multipv=6)
                    move = picker.choice([line["pv"][0] for line in lines])
                else:
                    played = engine.play(board, chess.engine.Limit(depth=7)).move
                    assert played is not None
                    move = played
                board.push(move)
                if ply >= FIRST_PLY and ply % EVERY == 0:
                    for square, piece in board.piece_map().items():
                        if piece.piece_type in PIECES:
                            scores[piece.piece_type].append(activity_of(board, square).score)
    return dict(scores)


def main() -> None:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    for kind, values in sorted(measure(games, seed).items()):
        mean, spread = statistics.mean(values), statistics.pstdev(values)
        print(f"{chess.piece_name(kind):7} {len(values):5}개  평균 {mean:.2f}  표준편차 {spread:.2f}")


if __name__ == "__main__":
    main()
