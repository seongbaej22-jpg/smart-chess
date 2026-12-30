"""세션 상태머신과 롤백 스택.

'변화수 탐색 중'은 별도 상태가 아니라 롤백 스택의 깊이로 표현한다. 그래야 탐색 안에서
또 탐색하는 중첩 질문도 상태를 늘리지 않고 처리할 수 있다.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from pydantic import Field

from app.core.event_bus import EventBus
from app.core.schemas import Schema, SessionState, StateChanged, UndoAction


class Trigger(StrEnum):
    START = "start"
    ASK = "ask"
    CANCEL = "cancel"
    SCRIPT_READY = "script_ready"
    FINISH = "finish"
    INTERRUPT = "interrupt"
    ROLLBACK = "rollback"
    FAIL = "fail"
    RECOVER = "recover"
    END = "end"


_S = SessionState
_T = Trigger

TRANSITIONS: Mapping[tuple[SessionState, Trigger], SessionState] = {
    (_S.IDLE, _T.START): _S.READY,
    (_S.READY, _T.ASK): _S.THINKING,
    (_S.READY, _T.ROLLBACK): _S.ROLLING_BACK,
    (_S.READY, _T.FAIL): _S.FAULT,
    (_S.READY, _T.END): _S.IDLE,
    (_S.THINKING, _T.SCRIPT_READY): _S.NARRATING,
    (_S.THINKING, _T.CANCEL): _S.READY,
    (_S.THINKING, _T.FAIL): _S.FAULT,
    (_S.NARRATING, _T.FINISH): _S.READY,
    (_S.NARRATING, _T.INTERRUPT): _S.READY,
    (_S.NARRATING, _T.FAIL): _S.FAULT,
    (_S.ROLLING_BACK, _T.FINISH): _S.READY,
    (_S.ROLLING_BACK, _T.FAIL): _S.FAULT,
    (_S.FAULT, _T.RECOVER): _S.READY,
    (_S.FAULT, _T.END): _S.IDLE,
}


class InvalidTransitionError(RuntimeError):
    pass


class Checkpoint(Schema):
    label: str
    ply: int = Field(ge=0)
    fen: str

    def undo_from(self, current_ply: int) -> UndoAction | None:
        """현재 위치에서 이 지점으로 돌아가는 동작. 이미 그 지점이면 None."""
        if current_ply < self.ply:
            raise ValueError("현재 위치가 체크포인트보다 앞에 있습니다")
        if current_ply == self.ply:
            return None
        return UndoAction(count=current_ply - self.ply)


class RollbackStack:
    """탐색을 시작한 지점들의 스택.

    물리적 복귀가 끝나기 전에 pop하면 실패 시 돌아갈 곳을 잃는다.
    peek → 되돌리기 실행 → 성공하면 pop 순서로 사용한다.
    """

    def __init__(self) -> None:
        self._items: list[Checkpoint] = []

    def __len__(self) -> int:
        return len(self._items)

    def push(self, checkpoint: Checkpoint) -> None:
        self._items.append(checkpoint)

    def peek(self) -> Checkpoint:
        if not self._items:
            raise IndexError("롤백할 체크포인트가 없습니다")
        return self._items[-1]

    def pop(self) -> Checkpoint:
        checkpoint = self.peek()
        self._items.pop()
        return checkpoint

    def clear(self) -> None:
        self._items.clear()


class SessionFSM:
    def __init__(self, bus: EventBus | None = None) -> None:
        self._state = SessionState.IDLE
        self._bus = bus
        self.rollback = RollbackStack()

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def is_exploring(self) -> bool:
        return len(self.rollback) > 0

    def can(self, trigger: Trigger) -> bool:
        return (self._state, trigger) in TRANSITIONS

    def fire(self, trigger: Trigger) -> SessionState:
        previous = self._state
        target = TRANSITIONS.get((previous, trigger))
        if target is None:
            raise InvalidTransitionError(f"{previous} 상태에서 {trigger} 불가")
        self._state = target
        if target is SessionState.IDLE:
            self.rollback.clear()
        if self._bus is not None:
            self._bus.publish(StateChanged(previous=previous, current=target))
        return target
