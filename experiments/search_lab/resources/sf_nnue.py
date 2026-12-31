"""Stockfish 탐색(동적 점수, 수순, 여러 갈래, 상대가 쉬었을 때의 위협)과 UCI `eval` 표.

전략은 SfNnue만 쓴다. 심판의 도구를 거치므로 호출이 모두 세어진다. UciEval은 엔진을 따로 띄우는 점검용이라
전략에서 쓰지 않는다(심판의 약속: "Stockfish는 resources.analyse로만 부릅니다").
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from types import TracebackType
from typing import IO, Self

import chess

from experiments.search_lab.harness.schema import EngineLine
from experiments.search_lab.resources.budget import ResourceBudgetTracker, after_null

MAX_PV = 14


class SfNnue:
    """심판의 엔진을 감싼 창구. 점수는 백이 볼 때의 센티폰이고, 수순은 14수(반수)에서 자른다."""

    def __init__(self, tracker: ResourceBudgetTracker) -> None:
        self._tracker = tracker

    def lines(self, board: chess.Board, depth: int, multipv: int = 1) -> list[EngineLine]:
        found = self._tracker.analyse(board.fen(), depth, multipv)
        return [line.model_copy(update={"pv": line.pv[:MAX_PV]}) for line in found]

    def threat(self, board: chess.Board, depth: int) -> tuple[chess.Board, EngineLine] | None:
        """둘 차례가 한 수 쉰다면 상대가 무엇을 하는가. 체크 중이거나 둘 수가 없으면 None."""
        view = after_null(board)
        if view is None or not any(view.legal_moves):
            return None
        found = self.lines(view, depth)
        return (view, found[0]) if found else None


# --- UCI eval -----------------------------------------------------------------------


@dataclass(frozen=True)
class EvalTable:
    """`eval` 명령의 답. 값은 모두 백이 볼 때의 폰 단위이고, 엔진이 보여 주지 않은 항목은 비어 있다."""

    terms: dict[str, tuple[float, float]] = field(default_factory=dict)  # 항목 → (중반, 종반)
    pieces: dict[str, float] = field(default_factory=dict)  # 칸 → 신경망이 본 기물 값
    psqt: float | None = None
    layers: float | None = None
    classical: float | None = None
    nnue: float | None = None
    final: float | None = None

    @property
    def is_classical(self) -> bool:
        return bool(self.terms)


_TERM = re.compile(r"^\|\s*([A-Za-z ]+?)\s*\|.*\|\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*\|\s*$")
_BUCKET = re.compile(r"^\|\s*\d\s*\|\s*([+-]?)\s*(\d+\.\d+)\s*\|\s*([+-]?)\s*(\d+\.\d+)\s*\|.*<--")
_TOTAL = re.compile(r"^(Classical|NNUE|Final) evaluation\s+([+-]?\d+\.\d+)")


def parse_eval(text: str) -> EvalTable:
    terms: dict[str, tuple[float, float]] = {}
    totals: dict[str, float] = {}
    pieces: dict[str, float] = {}
    psqt = layers = None
    side = 1  # 층별 값은 둘 차례가 볼 때의 값이라 백 기준으로 바꾼다
    rows = text.splitlines()
    for i, row in enumerate(rows):
        if m := _TERM.match(row):
            terms[m[1]] = (float(m[2]), float(m[3]))
        elif "network contributions" in row:
            side = -1 if "Black to move" in row else 1
        elif m := _BUCKET.match(row):
            psqt = side * float(m[2]) * (-1 if m[1] == "-" else 1)
            layers = side * float(m[4]) * (-1 if m[3] == "-" else 1)
        elif m := _TOTAL.match(row):
            totals[m[1]] = float(m[2])
        elif "derived piece values" in row:
            pieces = _piece_values(rows[i + 1 : i + 26])
    return EvalTable(
        terms, pieces, psqt, layers, totals.get("Classical"), totals.get("NNUE"), totals.get("Final")
    )


def _piece_values(rows: list[str]) -> dict[str, float]:
    found: dict[str, float] = {}
    values = [r for r in rows if r.startswith("|")][1::2]
    for rank, row in zip(range(7, -1, -1), values, strict=False):
        for file, cell in enumerate(row.strip("|").split("|")):
            if cell.strip():
                found[chess.square_name(chess.square(file, rank))] = float(cell)
    return found


class UciEval:
    """엔진을 따로 띄워 `eval` 표를 읽는다. 자원 점검과 계산 검산에만 쓴다."""

    def __init__(self, path: str) -> None:
        self._process = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self._send("uci")
        self.name = next(
            line.removeprefix("id name ").strip()
            for line in self._until("uciok")
            if line.startswith("id name ")
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._send("quit")
        self._process.wait(timeout=10)

    def table(self, fen: str) -> EvalTable:
        self._send(f"position fen {fen}\neval\nisready")
        return parse_eval("\n".join(self._until("readyok")))

    def _send(self, text: str) -> None:
        pipe = self._pipe(self._process.stdin)
        pipe.write(text + "\n")
        pipe.flush()

    def _until(self, end: str) -> list[str]:
        lines: list[str] = []
        for line in self._pipe(self._process.stdout):
            if line.strip() == end:
                return lines
            lines.append(line.rstrip("\n"))
        raise RuntimeError("Stockfish가 답을 마치지 않고 끝났습니다")

    @staticmethod
    def _pipe(pipe: IO[str] | None) -> IO[str]:
        if pipe is None:
            raise RuntimeError("Stockfish와 연결되어 있지 않습니다")
        return pipe
