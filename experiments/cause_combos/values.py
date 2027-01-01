"""열린 줄이 실제로 얼마나 값진지, 상대가 캐슬링할 수 있느냐에 따라 그 값이 얼마나 달라지는지 잰다.

    python -m experiments.cause_combos.values --positions games.jsonl --out values.jsonl --workers 4

줄의 값은 '그 줄을 폰으로 닫으면 우세가 얼마나 주는가'다. 여러 방법으로 닫아 보고 가운데 값을 쓴다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import chess
from pydantic import BaseModel, ConfigDict

from evals_cause.edits import CLOSED, Edit, open_files
from evals_cause.engine import Engine
from experiments.cause_combos.conditions import conditions, holders

NODES = 60_000
WIDE = (*CLOSED, *((low, high) for low in (1, 2, 3) for high in (6, 5, 4) if (low, high) not in CLOSED))
LIMIT_CP, WON_CP = 1000, 600  # 이미 승부가 난 판에서는 줄 하나의 값이 보이지 않는다


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Swap(Record):
    """같은 판에서 상대의 캐슬링 권리만 바꿔 잰 줄의 값."""

    with_rights: tuple[int, ...]
    without_rights: tuple[int, ...]

    @property
    def gain(self) -> float:
        """캐슬링을 못 하면 줄의 값이 얼마나 커지는가."""
        return median(b - a for a, b in zip(self.with_rights, self.without_rights, strict=True))


class Value(Record):
    game: str
    fen: str
    file: str
    side: str
    lead: int  # 줄을 가진 쪽이 본 점수
    worth: tuple[int, ...]  # 닫는 방법마다 줄어든 우세
    conditions: dict[str, bool]
    swap: Swap | None

    @property
    def value(self) -> float:
        return median(self.worth)


def values(game: str, fen: str) -> list[Value]:
    board, found = chess.Board(fen), []
    with Engine() as engine:
        for file, side in holders(board):
            edits = next((f.edits for f in open_files(board, side, WIDE) if f.file == file), ())
            if len(edits) < 2:
                continue
            lead = _lead(engine, board, side)
            if abs(lead) > WON_CP:
                continue
            found.append(
                Value(
                    game=game,
                    fen=fen,
                    file=chess.FILE_NAMES[file],
                    side="white" if side else "black",
                    lead=lead,
                    worth=_worth(engine, board, side, edits),
                    conditions=conditions(board, file, side),
                    swap=_swap(engine, board, side, edits),
                )
            )
    return found


def _lead(engine: Engine, board: chess.Board, side: chess.Color) -> int:
    cp = max(-LIMIT_CP, min(LIMIT_CP, engine.white_cp(board, NODES)))
    return cp if side else -cp


def _worth(engine: Engine, board: chess.Board, side: chess.Color, edits: Sequence[Edit]) -> tuple[int, ...]:
    lead = _lead(engine, board, side)
    return tuple(lead - _lead(engine, edit.apply(board), side) for edit in edits)


def _swap(engine: Engine, board: chess.Board, side: chess.Color, edits: Sequence[Edit]) -> Swap | None:
    """상대 킹과 룩이 제자리에 있을 때만 권리를 주거나 뺏을 수 있다."""
    enemy = not side
    home, corners = (chess.E1, (chess.A1, chess.H1)) if enemy else (chess.E8, (chess.A8, chess.H8))
    rook = chess.Piece(chess.ROOK, enemy)
    if board.king(enemy) != home or not any(board.piece_at(s) == rook for s in corners):
        return None
    ours = chess.BB_RANK_8 if side else chess.BB_RANK_1  # 상대의 첫 줄
    able, stuck = board.copy(stack=False), board.copy(stack=False)
    able.castling_rights |= sum(chess.BB_SQUARES[s] for s in corners if board.piece_at(s) == rook)
    stuck.castling_rights &= ~ours
    return Swap(
        with_rights=_worth(engine, able, side, edits),
        without_rights=_worth(engine, stuck, side, edits),
    )


def _values(job: tuple[str, str]) -> list[Value]:
    return values(*job)


def load(path: Path) -> list[Value]:
    return [Value.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    lines = [json.loads(line) for path in args.positions for line in path.read_text().splitlines()]
    done = {v.fen for v in load(args.out)} if args.out.exists() else set()
    jobs = [(row["game"], row["fen"]) for row in lines if row["fen"] not in done]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a", encoding="utf-8") as out:
        for found in pool.map(_values, jobs, chunksize=4):
            out.writelines(v.model_dump_json() + "\n" for v in found)
            out.flush()


if __name__ == "__main__":
    main()
