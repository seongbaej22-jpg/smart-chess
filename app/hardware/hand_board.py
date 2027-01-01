"""사람의 손이 개입한 상태까지 다루는 PhysicalBoard와 손 이동 추적기.

BeatRunner와 PhysicalBoard를 고치지 않고 다음 세 가지를 표현한다.
- 사람이 직접 둔 합법 수: 로봇 명령 없이 논리 보드에만 반영한다.
- 손으로 옮겨 놓은 불법 수: 국면은 그대로 두고 물리 이동만 기록한다. UndoAction 하나로
  되돌릴 수 있어서 '원위치 복귀'도 평범한 Beat가 된다.
- 한 수 쉬기: 둘 차례가 아닌 쪽의 수를 가정해 볼 때 쓴다. 물리 이동이 없다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import chess

from app.core.schemas import (
    BoardAction,
    Location,
    MotionCommand,
    MoveAction,
    PieceSymbol,
    PieceTransfer,
    SensorEvent,
    Square,
    UciMove,
)
from app.hardware.motion_planner import (
    SLOTS_PER_COLOR,
    MotionPlan,
    MotionPlanningError,
    PhysicalBoard,
)


class LineAction(MoveAction):
    """여러 수를 한 번에 둔다. 중간 국면을 보여 줄 필요가 없을 때 기물을 최종 위치로 바로 옮긴다."""

    then: tuple[UciMove, ...] = ()


class HandBoard(PhysicalBoard):
    def __init__(self, fen: str = chess.STARTING_FEN) -> None:
        super().__init__(fen)
        self._displaced: tuple[PieceTransfer, ...] = ()

    @property
    def displaced(self) -> bool:
        """손으로 옮긴 불법 수가 아직 판에 남아 있으면 True."""
        return bool(self._displaced)

    @property
    def ply(self) -> int:
        # 어긋난 기물도 되돌릴 동작 하나로 센다. 그래야 Checkpoint.undo_from이 함께 되돌린다.
        return super().ply + (1 if self._displaced else 0)

    def occupancy(self) -> frozenset[Square]:
        return frozenset(loc for loc in self.placement() if loc[0].islower())

    def placement(self) -> dict[Location, PieceSymbol]:
        placement = super().placement()
        for transfer in self._displaced:
            placement[transfer.dst] = placement.pop(transfer.src)
        return placement

    def copy(self) -> HandBoard:
        clone = object.__new__(HandBoard)
        clone._assign(self)
        clone._version = self._version
        return clone

    # --- 사람의 동작 ---

    def hand_transfers(self, src: Square, dst: Square) -> tuple[PieceTransfer, ...]:
        """사람이 src의 기물을 dst로 옮길 때 실제로 움직이는 기물 전부.

        합법 수면 로봇이 두는 것과 같다(잡힌 기물, 캐슬링 룩, 승격 퀸 포함).
        """
        if self.returns_displaced(src, dst):
            return self._restoring()
        if self._displaced:
            raise MotionPlanningError("손으로 옮긴 기물을 먼저 되돌려야 합니다")
        if uci := self.legal_uci(src, dst):
            return self.plan(MoveAction(uci=uci)).command.transfers
        placement = self.placement()
        mover, victim = placement.get(src), placement.get(dst)
        if mover is None:
            raise MotionPlanningError(f"{src}에 옮길 기물이 없습니다")
        if victim is None:
            return (PieceTransfer(piece=mover, src=src, dst=dst),)
        if victim.isupper() == mover.isupper():
            raise MotionPlanningError(f"{dst}에 같은 색 기물이 있습니다")
        slot = self._free_slot(chess.WHITE if victim.isupper() else chess.BLACK)
        return (
            PieceTransfer(piece=victim, src=dst, dst=slot),
            PieceTransfer(piece=mover, src=src, dst=dst),
        )

    def legal_uci(self, src: Square, dst: Square) -> str | None:
        """두 칸으로 정해지는 합법 수. 홀 센서는 기물을 구분하지 못해 승격은 퀸으로 본다."""
        for uci in (src + dst, src + dst + "q"):
            if chess.Move.from_uci(uci) in list(self._board.legal_moves):
                return uci
        return None

    def adopt(self, uci: str) -> None:
        """이미 손으로 둔 합법 수를 논리 보드에 반영한다."""
        self.commit(self.plan(MoveAction(uci=uci)))

    def displace(self, transfers: tuple[PieceTransfer, ...]) -> None:
        """규칙에 어긋난 손 이동을 기록한다. 국면(FEN)은 바뀌지 않는다."""
        if self._displaced:
            raise MotionPlanningError("이미 되돌리지 않은 손 이동이 있습니다")
        self._displaced = transfers
        self._version += 1

    def returns_displaced(self, src: Square, dst: Square) -> bool:
        """어긋난 기물을 사람이 직접 제자리로 돌려놓는 이동이면 True."""
        if not self._displaced:
            return False
        mover = self._displaced[-1]
        return (mover.dst, mover.src) == (src, dst)

    def clear_displaced(self) -> None:
        self._displaced = ()
        self._version += 1

    def can_pass(self) -> bool:
        """체크 상태에서 한 수 쉬면 킹이 잡히는 국면이 되므로 허용하지 않는다."""
        return not self._displaced and not self._board.is_check()

    def pass_turn(self) -> None:
        if not self.can_pass():
            raise MotionPlanningError("지금은 한 수 쉴 수 없습니다")
        self._board.push(chess.Move.null())
        self._history.append(())
        self._version += 1

    def drop_trailing_passes(self) -> None:
        """뒤에 아무 수도 두지 않은 한 수 쉬기를 지운다. 물리 이동이 없어 바로 반영한다."""
        while not self._displaced and self._history and not self._history[-1]:
            self._history.pop()
            self._board.pop()
            self._version += 1

    # --- PhysicalBoard 확장 ---

    def plan(self, action: BoardAction) -> MotionPlan:
        if not isinstance(action, LineAction):
            return super().plan(action)
        result = self.copy()
        transfers: list[PieceTransfer] = []
        for uci in (action.uci, *action.then):
            transfers += result._apply_move(uci)
        command = MotionCommand(transfers=shortcut(transfers, self.placement()))
        return MotionPlan(command, result, self._version)

    def _assign(self, other: PhysicalBoard) -> None:
        super()._assign(other)
        self._displaced = other._displaced if isinstance(other, HandBoard) else ()

    def _apply_move(self, uci: str) -> tuple[PieceTransfer, ...]:
        if self._displaced:
            raise MotionPlanningError("손으로 옮긴 기물을 먼저 되돌려야 합니다")
        return super()._apply_move(uci)

    def _apply_undo(self, count: int) -> tuple[PieceTransfer, ...]:
        restored, before = self._restoring(), self.placement()
        if restored:
            self._displaced = ()
            count -= 1
        return shortcut(restored + (super()._apply_undo(count) if count else ()), before)

    def _restoring(self) -> tuple[PieceTransfer, ...]:
        return reverse_transfers(self._displaced)


def reverse_transfers(transfers: Sequence[PieceTransfer]) -> tuple[PieceTransfer, ...]:
    return tuple(
        PieceTransfer(piece=t.piece, src=t.dst, dst=t.src) for t in reversed(transfers)
    )


def shortcut(
    transfers: Sequence[PieceTransfer], placement: Mapping[Location, PieceSymbol]
) -> tuple[PieceTransfer, ...]:
    """끝난 모습은 같으면서, 여러 번 움직인 기물을 한 번에 옮기는 순서. 줄일 것이 없으면 그대로 둔다."""
    now: dict[Location, Location] = {}  # 기물이 지금 있는 곳 → 처음 있던 곳
    for transfer in transfers:
        now[transfer.dst] = now.pop(transfer.src, transfer.src)
    waiting = {start: end for end, start in now.items() if start != end}
    pieces, found = dict(placement), []
    while waiting:
        # 갈 곳이 비어 있는 기물부터. 서로 자리를 바꾸는 중이면 하나를 잠시 빈 곳에 둔다
        src = next((start for start, end in waiting.items() if end not in pieces), None)
        if src is None:
            src = next(iter(waiting))
            dst = _spare(pieces, waiting.values())
            waiting[dst] = waiting.pop(src)
        else:
            dst = waiting.pop(src)
        pieces[dst] = pieces.pop(src)
        found.append(PieceTransfer(piece=pieces[dst], src=src, dst=dst))
    return tuple(found) if 0 < len(found) < len(transfers) else tuple(transfers)


def _spare(pieces: Mapping[Location, PieceSymbol], wanted: Iterable[Location]) -> Location:
    taken = {*pieces, *wanted}
    slots = (f"{color}{n:02d}" for color in "WB" for n in range(SLOTS_PER_COLOR))
    return next(loc for loc in (*slots, *chess.SQUARE_NAMES) if loc not in taken)


@dataclass(frozen=True)
class DetectedMove:
    src: Square
    dst: Square
    uci: str
    piece: PieceSymbol
    legal: bool


class HandMoveTracker:
    """홀 센서의 들림·놓임 기록으로 사람이 둔 수를 추정한다.

    센서는 점유만 알려 주므로 '들었다가 다시 놓인 칸'을 잡힌 자리로 해석한다. 여러 기물이
    움직이는 수(앙파상, 캐슬링)는 판의 점유가 합법 수의 결과와 같아질 때 완성된 것으로 본다.
    """

    def __init__(self) -> None:
        self._occupied: set[Square] = set()
        self._refilled: set[Square] = set()
        self._lifted: set[Square] = set()
        self._active = False

    def reset(self) -> None:
        self._active = False

    def feed(self, event: SensorEvent, board: HandBoard) -> DetectedMove | None:
        if not self._active:
            self._occupied = set(board.occupancy())
            self._refilled, self._lifted = set(), set()
            self._active = True
        if not event.occupied:
            self._occupied.discard(event.square)
            self._lifted.add(event.square)
            detected = self._resolve(None, board)  # 앙파상에서 잡힌 폰을 나중에 든 경우
            if detected is not None:
                self.reset()
            return detected
        self._occupied.add(event.square)
        if event.square in self._lifted:
            self._refilled.add(event.square)
        detected = self._resolve(event.square, board)
        if detected is not None or self._occupied == board.occupancy():
            self.reset()  # 수가 완성됐거나 들었던 기물을 제자리에 내려놓았다
        return detected

    def _resolve(self, placed: Square | None, board: HandBoard) -> DetectedMove | None:
        before = board.occupancy()
        vacated = sorted(before - self._occupied)
        filled = self._occupied - before
        if not vacated:
            return None

        logical = board.board()
        for src in vacated:
            for dst in sorted(filled | self._refilled):
                uci = board.legal_uci(src, dst)
                if uci is None:
                    continue
                move = chess.Move.from_uci(uci)
                captured = logical.is_capture(move) and not logical.is_en_passant(move)
                if captured and dst not in self._refilled:
                    continue
                after = logical.copy(stack=False)
                after.push(move)
                result = {chess.square_name(s) for s in after.piece_map()}
                if result == self._occupied:
                    return _detected(board, src, dst, uci, legal=True)
                if logical.is_castling(move) or logical.is_en_passant(move):
                    return None  # 룩이나 잡힌 폰이 아직 움직이지 않았다

        # 한 칸이 비고 한 칸이 채워졌는데 합법 수가 아니면 불법 이동이다.
        if placed is not None and len(vacated) == 1 and filled <= {placed}:
            src = vacated[0]
            return _detected(board, src, placed, src + placed, legal=False)
        return None


def _detected(
    board: HandBoard, src: Square, dst: Square, uci: str, *, legal: bool
) -> DetectedMove:
    return DetectedMove(src, dst, uci, board.placement()[src], legal)
