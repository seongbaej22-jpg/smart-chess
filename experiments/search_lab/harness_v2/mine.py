"""Stockfish 자체 대국에서 네 유형의 문항 후보를 찾는다.

    python -m experiments.search_lab.harness_v2.mine --kinds deep_trap_abstain --seconds 600 --workers 3 --pool <폴더>

대국은 두 가지로 둔다(--games). 어느 쪽에서 찾았는지에 따라 문항의 성질이 조금 다르므로, 묶음끼리 견주려면 섞는
비율을 맞춘다. README의 "문항을 찾은 방식"에 지금까지의 비율이 있다.
- slips: 최선과 조금 다른 수를 일부러 섞어 둔다.
- rated: 실력을 1350~2800으로 낮춘 Stockfish끼리 둔다. 조용한 우세가 저절로 쌓이는 국면이 많이 나온다.

국면마다 싼 검사부터 차례로 하고(얕은 수순 → 깊이 13 → 깊이 22), 마지막에 1판의 유형 조건(gate)을 모두 지킨 것만
남긴다. 한 대국에서는 하나만 뽑는다. 난수의 씨앗은 받지도 적지도 않는다. 씨앗을 알면 봉인한 문항을 다시 만들 수 있기
때문이다. 후보 파일에는 문항이 그대로 들어 있으므로 저장소 밖의 폴더에 둔다.
"""

from __future__ import annotations

import argparse
import secrets
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import SystemRandom
from typing import Literal, get_args

import chess
import chess.engine

from experiments.search_lab.harness import proofs
from experiments.search_lab.harness import validate_dataset as rules
from experiments.search_lab.harness.dataset import Category, EngineRecord
from experiments.search_lab.harness.geometry import points
from experiments.search_lab.harness.resources import Engine, engine_path
from experiments.search_lab.harness.schema import Contract, EngineLine

GLANCE, PROBE, MIDWAY = 8, 13, 17  # 대국을 두는 깊이와, 깊이 22로 재기 전에 거르는 두 깊이
STEADY = 18  # 함정이 정말 기울었는지 보는 깊이
NAIVE = 3  # 전술을 놓치는 대국을 만들 때 수를 고르는 깊이
FIRST_PLY = 14
MIDDLEGAME_OFFICERS = 9
RATINGS, NODES = (1350, 1500, 1700, 1900, 2100, 2400, 2800), (3000, 10_000, 40_000)
SAMPLES = 14  # rated 대국 하나에서 살펴보는 국면 수
Games = Literal["slips", "rated"]
RANDOM = SystemRandom()


class Found(Contract):
    """유형의 조건을 모두 지킨 후보."""

    category: Category
    fen: str
    game: str  # 같은 대국에서 나온 국면을 가려내는 표. 대국을 다시 만들 수는 없다
    record: EngineRecord


def mine(kinds: Sequence[Category], seconds: float, games: Games = "slips") -> Iterator[Found]:
    end = time.monotonic() + seconds
    with Engine(hash_mb=128) as engine:
        while time.monotonic() < end:
            kind = RANDOM.choice(kinds)
            found = _play(engine, kind, end) if games == "slips" else _watch(engine, kind)
            if found is not None:
                yield found


def _play(engine: Engine, kind: Category, end: float) -> Found | None:
    """대국 하나에서 한 유형만 찾는다. 함정은 팽팽한 대국에서, 나머지는 실수가 섞인 대국에서 나온다."""
    board, even = _opening(engine), kind is Category.TRAP
    last_ply = RANDOM.choice((40, 40, 50, 90)) if even else 110
    limit = 220 if even else 900
    while not board.is_game_over() and board.ply() < last_ply and time.monotonic() < end:
        lines = engine.lines(board.fen(), depth=GLANCE, multipv=4)
        if board.ply() >= FIRST_PLY:
            record = _check(engine, kind, board, lines)
            if record is not None:
                return Found(category=kind, fen=board.fen(), game=secrets.token_hex(6), record=record)
        if abs(lines[0].cp) > limit:
            return None
        if kind is Category.TACTICAL:
            # 얕게만 보고 두면, 몇 수 뒤에 벌을 받는 실수가 저절로 나온다
            lines = engine.lines(board.fen(), depth=NAIVE, multipv=4)
        slack = RANDOM.choice((10, 30, 60, 90, 130) if even else (20, 60, 120, 250))
        near = [x for x in lines if abs(x.cp - lines[0].cp) <= slack]
        board.push_uci(RANDOM.choice(near).pv[0])
    return None


def _watch(engine: Engine, kind: Category) -> Found | None:
    """실력을 낮춘 엔진끼리 둔 대국에서 국면을 무작위로 뽑아 본다."""
    seen = _rated_game(_opening(engine))
    for fen in RANDOM.sample(seen, min(SAMPLES, len(seen))):
        lines = engine.lines(fen, depth=PROBE, multipv=2)
        record = _check(engine, kind, chess.Board(fen), lines)
        if record is not None:
            return Found(category=kind, fen=fen, game=secrets.token_hex(6), record=record)
    return None


def _rated_game(board: chess.Board) -> list[str]:
    seen: list[str] = []
    ratings = {side: RANDOM.choice(RATINGS) for side in chess.COLORS}
    nodes = {side: RANDOM.choice(NODES) for side in chess.COLORS}
    with chess.engine.SimpleEngine.popen_uci(engine_path()) as player:
        while not board.is_game_over(claim_draw=True) and board.ply() < 150 and len(board.piece_map()) > 6:
            player.configure({"UCI_LimitStrength": True, "UCI_Elo": ratings[board.turn]})
            move = player.play(board, chess.engine.Limit(nodes=nodes[board.turn])).move
            if move is None:
                break
            board.push(move)
            if board.ply() >= FIRST_PLY and not board.is_check() and not board.is_game_over():
                seen.append(board.fen())
    return seen


def _opening(engine: Engine) -> chess.Board:
    board = chess.Board()
    for _ in range(RANDOM.choice((8, 10, 12, 14))):
        lines = engine.lines(board.fen(), depth=5, multipv=6)
        even = [x for x in lines if abs(x.cp) < 90] or lines[:1]
        if not even:
            break
        board.push_uci(RANDOM.choice(even).pv[0])
    return board


def _check(engine: Engine, kind: Category, board: chess.Board, lines: Sequence[EngineLine]) -> EngineRecord | None:
    if not _plausible(kind, board, lines):
        return None
    fen = board.fen()
    if kind is Category.TRAP:
        if not _hidden_edge(engine, board):
            return None
    elif any(rules.gate(kind, fen, rules.measure(engine, fen, depth=d)) for d in (PROBE, MIDWAY)):
        return None
    record = rules.measure(engine, fen)
    return None if rules.gate(kind, fen, record) else record


def _plausible(kind: Category, board: chess.Board, lines: Sequence[EngineLine]) -> bool:
    """대국을 두며 이미 얻은 얕은 수순만으로 가망이 없는 국면을 버린다."""
    best = lines[0]
    leader = best.cp > 0
    ahead, lead = abs(best.cp), points(board, leader) - points(board, not leader)
    match kind:
        case Category.TACTICAL:
            if board.turn != leader or len(lines) < 2:
                return False
            if best.mate_in is not None:
                return 2 <= abs(best.mate_in) <= 5 and lead <= 3
            return ahead >= 200 and abs(best.cp - lines[1].cp) >= 100 and lead <= 1
        case Category.QUIET:
            return best.mate_in is None and 100 <= ahead <= 500 and lead == 0 and not board.is_check()
        case Category.PRESSURE:
            officers = sum(len(board.pieces(k, c)) for k in proofs.OFFICERS for c in chess.COLORS)
            many = officers >= MIDDLEGAME_OFFICERS and chess.popcount(board.queens) >= 2
            return many and best.mate_in is None and 90 <= ahead <= 750 and lead <= 1
        case Category.TRAP:
            level = points(board, chess.WHITE) == points(board, chess.BLACK)
            return level and ahead <= 70 and not board.is_check()


def _hidden_edge(engine: Engine, board: chess.Board) -> bool:
    """얕게는 비슷한데 깊게 보면 기울고, 판에서 까닭을 댈 수 없는가."""
    free = {side for side in chess.COLORS if not proofs.static_edges(board, side)}
    if not free:
        return False
    fen = board.fen()
    first = engine.lines(fen, depth=10)[0]
    if abs(first.cp) < 30 or (first.cp > 0) not in free:
        return False
    second = engine.lines(fen, depth=PROBE)[0]
    side = second.cp > 0
    if side not in free or not 45 <= abs(second.cp) < 500:
        return False
    if _for(side, engine.lines(fen, depth=rules.SHALLOW_DEPTH)[0]) >= rules.EVEN_CP:
        return False
    third = engine.lines(fen, depth=STEADY)[0]
    return _for(side, third) >= rules.TRAP_EDGE - 5


def _for(side: chess.Color, line: EngineLine) -> int:
    return line.cp if side else -line.cp


# --- 후보 파일 -------------------------------------------------------------------------


def read_pool(folder: Path) -> list[Found]:
    return [
        Found.model_validate_json(line)
        for path in sorted(folder.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _work(kinds: Sequence[Category], seconds: float, games: Games, folder: Path) -> int:
    count = 0
    with (folder / f"{secrets.token_hex(4)}.jsonl").open("a", encoding="utf-8") as out:
        for found in mine(kinds, seconds, games):
            out.write(found.model_dump_json() + "\n")
            out.flush()
            count += 1
    return count


def outside_repository(folder: Path) -> Path:
    """후보와 열쇠가 실수로 커밋되지 않게, 저장소 안의 폴더는 받지 않는다."""
    root = Path(__file__).resolve().parents[3]
    if folder.resolve().is_relative_to(root):
        raise argparse.ArgumentTypeError(f"{folder}는 저장소 안에 있습니다. 바깥 폴더를 정해 주세요")
    return folder


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="자체 대국에서 문항 후보 찾기")
    parser.add_argument("--kinds", nargs="+", type=Category, default=list(Category))
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--games", choices=get_args(Games), default="slips", help="대국을 두는 방식")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pool", type=lambda t: outside_repository(Path(t)), required=True)
    args = parser.parse_args(argv)
    args.pool.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(_work, args.kinds, args.seconds, args.games, args.pool) for _ in range(args.workers)]
        print(f"후보 {sum(job.result() for job in jobs)}개를 찾았습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
