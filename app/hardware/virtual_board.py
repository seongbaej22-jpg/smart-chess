"""2D 웹 시뮬레이터용 가상 판.

MockHardware에 사람의 손 동작과 화면 갱신 알림을 더한다. 세션은 HardwareInterface로만
다루므로, 여기의 추가 기능은 시뮬레이터(app/main.py)와 테스트만 쓴다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from app.core.schemas import (
    HardwareAck,
    Location,
    MotionCommand,
    PieceSymbol,
    PieceTransfer,
)
from app.hardware.mock_hw import MockHardware

CommandListener = Callable[[MotionCommand], None]
ChangeListener = Callable[[], None]


class VirtualBoard(MockHardware):
    def __init__(
        self, placement: Mapping[Location, PieceSymbol], *, time_scale: float = 1.0
    ) -> None:
        super().__init__(placement, time_scale=time_scale)
        self._command_listener: CommandListener | None = None
        self._change_listener: ChangeListener | None = None

    def set_command_listener(self, listener: CommandListener | None) -> None:
        """로봇 명령이 시작될 때 불린다. 화면에 움직일 기물을 미리 표시하는 데 쓴다."""
        self._command_listener = listener

    def set_change_listener(self, listener: ChangeListener | None) -> None:
        """기물 하나의 이동이 끝날 때마다 불린다. 센서가 없는 보관 슬롯도 포함한다."""
        self._change_listener = listener

    async def execute(self, command: MotionCommand) -> HardwareAck:
        if self._command_listener is not None:
            self._command_listener(command)
        return await super().execute(command)

    def set_up(self, placement: Mapping[Location, PieceSymbol]) -> None:
        """기물을 즉시 다시 배치한다. 실제 판에서는 로봇이나 사람이 해야 하는 일이다."""
        self._placement = dict(placement)
        self._halted = False
        self._fail_after = None
        self._notify_change()

    def human_move(self, transfers: Iterable[PieceTransfer]) -> None:
        """사람이 기물을 차례로 옮긴다. 하나라도 옮길 수 없으면 아무것도 바꾸지 않는다."""
        planned = tuple(transfers)
        result = dict(self._placement)
        for transfer in planned:
            if result.get(transfer.src) != transfer.piece:
                raise ValueError(f"{transfer.src}에 {transfer.piece} 기물이 없습니다")
            if transfer.dst in result:
                raise ValueError(f"{transfer.dst}에 이미 기물이 있습니다")
            result[transfer.dst] = result.pop(transfer.src)
        for transfer in planned:
            piece = self._placement.pop(transfer.src)
            if transfer.src[0].islower():
                self._emit_sensor(transfer.src, False)
            self._placement[transfer.dst] = piece
            if transfer.dst[0].islower():
                self._emit_sensor(transfer.dst, True)
        self._notify_change()

    def _apply(self, transfer: PieceTransfer) -> None:
        super()._apply(transfer)
        self._notify_change()

    def _notify_change(self) -> None:
        if self._change_listener is not None:
            self._change_listener()
