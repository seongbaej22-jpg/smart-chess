"""체스 수를 물리적 기물 이동으로 변환하고 판 전체의 상태를 추적한다.

잡은 기물은 색깔별 16칸의 보관 슬롯으로 옮긴다. 기물 세트는 색깔별로 표준 16개에
예비 퀸 1개를 더한 17개를 가정한다. 킹은 항상 판 위에 있으므로 슬롯은 부족해지지 않는다.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import chess

from app.core.fsm import Checkpoint
from app.core.schemas import (
    BoardAction,
    Location,
    MotionCommand,
    MoveAction,
    PieceSymbol,
    PieceTransfer,
    Square,
)

SLOTS_PER_COLOR = 16
_PIECE_SET = "KQQRRBBNNPPPPPPPP"  # 예비 퀸 포함


class MotionPlanningError(ValueError):
    """규칙에 어긋나거나 가진 기물로 실행할 수 없는 동작."""


@dataclass(frozen=True)
class MotionPlan:
    command: MotionCommand
    result: PhysicalBoard
    base_version: int


class PhysicalBoard:
    """논리 보드, 보관 슬롯, 이동 기록을 한 단위로 관리한다.

    plan()은 상태를 바꾸지 않는다. 하드웨어 ACK를 받은 뒤 commit()해야 반영된다.
    """

    def __init__(self, fen: str = chess.STARTING_FEN) -> None:
        self._board = chess.Board(fen)
        if not self._board.is_valid():
            raise MotionPlanningError(f"유효하지 않은 포지션입니다: {fen}")
        self._slots = _initial_slots(self._board)
        self._history: list[tuple[PieceTransfer, ...]] = []
        self._version = 0

    @property
    def fen(self) -> str:
        return self._board.fen()

    @property
    def ply(self) -> int:
        """시작 포지션 이후 이 판에서 둔 수의 개수."""
        return len(self._history)

    def board(self) -> chess.Board:
        """분석용 사본. 원본은 commit()으로만 바뀐다."""
        return self._board.copy()

    def checkpoint(self, label: str) -> Checkpoint:
        return Checkpoint(label=label, ply=self.ply, fen=self.fen)

    def occupancy(self) -> frozenset[Square]:
        return frozenset(chess.square_name(s) for s in self._board.piece_map())

    def placement(self) -> dict[Location, PieceSymbol]:
        """판 위와 보관 슬롯을 합친 모든 기물의 위치."""
        on_board = {
            chess.square_name(s): p.symbol() for s, p in self._board.piece_map().items()
        }
        return on_board | self._slots

    def copy(self) -> PhysicalBoard:
        clone = object.__new__(PhysicalBoard)
        clone._assign(self)
        clone._version = self._version
        return clone

    def plan(self, action: BoardAction) -> MotionPlan:
        result = self.copy()
        if isinstance(action, MoveAction):
            transfers = result._apply_move(action.uci)
        else:
            transfers = result._apply_undo(action.count)
        return MotionPlan(MotionCommand(transfers=transfers), result, self._version)

    def commit(self, plan: MotionPlan) -> None:
        if plan.base_version != self._version:
            raise RuntimeError("계획을 세운 뒤 보드 상태가 바뀌었습니다")
        self._assign(plan.result)
        self._version += 1

    def _assign(self, other: PhysicalBoard) -> None:
        self._board = other._board.copy()
        self._slots = dict(other._slots)
        self._history = list(other._history)

    def _apply_move(self, uci: str) -> tuple[PieceTransfer, ...]:
        move = chess.Move.from_uci(uci)
        # legal_moves에 바로 in을 쓰면 e1h1 같은 체스960식 캐슬링 표기도 통과한다.
        if move not in list(self._board.legal_moves):
            raise MotionPlanningError(f"불법 수입니다: {uci} ({self.fen})")
        transfers = self._transfers_for(move)
        for transfer in transfers:
            self._slots.pop(transfer.src, None)
            if _is_slot(transfer.dst):
                self._slots[transfer.dst] = transfer.piece
        self._board.push(move)
        self._history.append(transfers)
        return transfers

    def _apply_undo(self, count: int) -> tuple[PieceTransfer, ...]:
        if count > self.ply:
            raise MotionPlanningError(f"되돌릴 수가 부족합니다: {count} > {self.ply}")
        undone: list[PieceTransfer] = []
        for _ in range(count):
            for original in reversed(self._history.pop()):
                self._slots.pop(original.dst, None)
                if _is_slot(original.src):
                    self._slots[original.src] = original.piece
                undone.append(
                    PieceTransfer(
                        piece=original.piece, src=original.dst, dst=original.src
                    )
                )
            self._board.pop()
        return tuple(undone)

    def _transfers_for(self, move: chess.Move) -> tuple[PieceTransfer, ...]:
        board = self._board
        mover = board.piece_at(move.from_square)
        assert mover is not None  # 합법 수이므로 항상 존재한다
        src, dst = chess.square_name(move.from_square), chess.square_name(move.to_square)
        transfers: list[PieceTransfer] = []

        if board.is_capture(move):
            captured_square = (
                chess.square(
                    chess.square_file(move.to_square),
                    chess.square_rank(move.from_square),
                )
                if board.is_en_passant(move)
                else move.to_square
            )
            victim = board.piece_at(captured_square)
            assert victim is not None
            transfers.append(
                PieceTransfer(
                    piece=victim.symbol(),
                    src=chess.square_name(captured_square),
                    dst=self._free_slot(victim.color),
                )
            )

        if move.promotion is not None:
            promoted = chess.Piece(move.promotion, mover.color).symbol()
            transfers.append(
                PieceTransfer(
                    piece=mover.symbol(), src=src, dst=self._free_slot(mover.color)
                )
            )
            transfers.append(
                PieceTransfer(piece=promoted, src=self._find_spare(promoted), dst=dst)
            )
            return tuple(transfers)

        transfers.append(PieceTransfer(piece=mover.symbol(), src=src, dst=dst))
        if board.is_castling(move):
            rank = src[1]
            kingside = board.is_kingside_castling(move)
            transfers.append(
                PieceTransfer(
                    piece=chess.Piece(chess.ROOK, mover.color).symbol(),
                    src=("h" if kingside else "a") + rank,
                    dst=("f" if kingside else "d") + rank,
                )
            )
        return tuple(transfers)

    def _free_slot(self, color: chess.Color) -> Location:
        for slot in _slot_names(color):
            if slot not in self._slots:
                return slot
        raise MotionPlanningError("빈 보관 슬롯이 없습니다")

    def _find_spare(self, symbol: PieceSymbol) -> Location:
        for slot in sorted(self._slots):
            if self._slots[slot] == symbol:
                return slot
        raise MotionPlanningError(f"승격에 쓸 여분 기물이 없습니다: {symbol}")


def _slot_names(color: chess.Color) -> list[Location]:
    prefix = "W" if color == chess.WHITE else "B"
    return [f"{prefix}{i:02d}" for i in range(SLOTS_PER_COLOR)]


def _is_slot(location: Location) -> bool:
    return location[0] in "WB"


def _initial_slots(board: chess.Board) -> dict[Location, PieceSymbol]:
    slots: dict[Location, PieceSymbol] = {}
    for color in chess.COLORS:
        owned = Counter(_PIECE_SET if color == chess.WHITE else _PIECE_SET.lower())
        used = Counter(p.symbol() for p in board.piece_map().values() if p.color == color)
        if missing := used - owned:
            raise MotionPlanningError(f"기물 세트로 만들 수 없는 포지션: {dict(missing)}")
        slots.update(zip(_slot_names(color), sorted((owned - used).elements())))
    return slots
