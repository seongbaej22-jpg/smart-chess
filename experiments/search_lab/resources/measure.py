"""자원마다 한 번 부르는 데 걸리는 시간을 잰다. 아무 수나 둔 판에서 재므로 문제은행을 열지 않는다.

python -m experiments.search_lab.resources.measure --out reports/resource_speed.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import chess

from experiments.search_lab.harness.resources import Engine, engine_path
from experiments.search_lab.resources import classical_hce, nnue_lut, symbolic_physics as phys
from experiments.search_lab.resources.budget import after_null
from experiments.search_lab.resources.sf_nnue import UciEval

LAB = Path(__file__).parent.parent
Call = Callable[[chess.Board], object]


def positions(count: int, seed: int = 0) -> list[chess.Board]:
    """아무 수나 둔 판 가운데, 기물 점수가 크게 벌어지지 않은 판."""
    picker = random.Random(seed)
    found: list[chess.Board] = []
    while len(found) < count:
        board = chess.Board()
        for _ in range(picker.randrange(12, 50)):
            if board.is_game_over():
                break
            board.push(picker.choice(list(board.legal_moves)))
        level = abs(phys.material(board, chess.WHITE) - phys.material(board, chess.BLACK)) <= 3
        if level and not board.is_game_over() and not board.is_check():
            found.append(board)
    return found


def clock(call: Call, boards: Sequence[chess.Board], rounds: int) -> dict[str, float]:
    spent: list[float] = []
    for _ in range(rounds):
        for board in boards:
            began = time.perf_counter()
            call(board)
            spent.append((time.perf_counter() - began) * 1000)
    spent.sort()
    return {
        "mean_ms": round(statistics.fmean(spent), 3),
        "p95_ms": round(spent[int(len(spent) * 0.95)], 3),
        "calls": len(spent),
    }


def _pressures(board: chess.Board) -> None:
    for square in chess.SQUARES:
        phys.target_pressure(board, square, not board.color_at(square) if board.piece_at(square) else board.turn)


def _pawn_pair(lut: nnue_lut.NnueLut, board: chess.Board) -> None:
    pawns = list(chess.scan_forward(board.pawns))
    if len(pawns) > 1:
        lut.pawn_pair(board, pawns[0], pawns[1])


def _after(board: chess.Board) -> chess.Board:
    view = board.copy(stack=False)
    view.push(next(iter(board.legal_moves)))
    return view


def _ask(engine: Engine, depth: int, multipv: int = 1) -> Call:
    return lambda board: engine.lines(board.fen(), depth=depth, multipv=multipv)


def measure(count: int) -> dict[str, Any]:
    boards = positions(count)
    began = time.perf_counter()
    nnue_lut.load()
    opened = (time.perf_counter() - began) * 1000
    lut = nnue_lut.NnueLut()
    some = [next(s for s in chess.scan_forward(b.occupied & ~b.kings)) for b in boards]
    spot = dict(zip((id(b) for b in boards), some, strict=True))
    cheap: dict[str, Call] = {
        "nnue_lut: 정적 점수": lut.evaluate,
        "nnue_lut: 모든 기물의 몫": lambda b: lut.shares(b, chess.SQUARES),
        "nnue_lut: 기물-칸 PSQT": lambda b: lut.psqt_share(b, spot[id(b)]),
        "nnue_lut: 킹 날개 비대칭": lambda b: lut.king_wing_asymmetry(b, spot[id(b)]),
        "nnue_lut: 폰 쌍": lambda b: _pawn_pair(lut, b),
        "classical_hce: 항목 9개": classical_hce.evaluate,
        "symbolic: TargetPressure 64칸": _pressures,
        "symbolic: KingEscapeMap 양쪽": lambda b: [phys.king_escape_map(b, c) for c in chess.COLORS],
        "symbolic: DirtySquares": lambda b: phys.dirty_squares(b, _after(b), 1),
        "symbolic: 폰 구조 약점 양쪽": lambda b: [phys.weaknesses(b, c) for c in chess.COLORS],
    }
    found: dict[str, Any] = {name: clock(call, boards, 5) for name, call in cheap.items()}
    with Engine() as engine:
        name = engine.name
        for depth in (8, 10, 12, 14):
            found[f"stockfish: 깊이 {depth}"] = clock(_ask(engine, depth), boards, 1)
        found["stockfish: 깊이 12, MultiPV 2"] = clock(_ask(engine, 12, 2), boards, 1)
        rested = [v for b in boards if (v := after_null(b)) is not None]
        found["stockfish: 한 수 쉬기, 깊이 8"] = clock(_ask(engine, 8), rested, 1)
    with UciEval(engine_path()) as table:
        found["stockfish: UCI eval 표"] = clock(lambda b: table.table(b.fen()), boards, 1)
    return {
        "engine": name,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "positions": count,
        "network_open_ms": round(opened, 1),
        "calls": found,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="자원별 호출 속도")
    parser.add_argument("--positions", type=int, default=100)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = measure(args.positions)
    for name, spent in report["calls"].items():
        print(f"{name:32} 평균 {spent['mean_ms']:8.3f}ms  p95 {spent['p95_ms']:8.3f}ms")
    if args.out:
        out = args.out if args.out.is_absolute() else LAB / args.out
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
