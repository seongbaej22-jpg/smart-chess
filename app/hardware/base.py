"""하드웨어 추상화 계층(HAL).

이 인터페이스 위쪽 코드는 시리얼 프로토콜, 모터 좌표, LED 색상값을 알지 못한다.
기물 간 충돌을 피하는 경로 계획도 이 계층 아래(ESP32 펌웨어 또는 드라이버)의 책임이다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from app.core.schemas import (
    HardwareAck,
    Highlight,
    Location,
    MotionCommand,
    PieceSymbol,
    SensorEvent,
    Square,
)

SensorListener = Callable[[SensorEvent], None]


class HardwareError(RuntimeError):
    """통신 두절처럼 ACK 자체를 받을 수 없는 오류."""


class HardwareInterface(ABC):
    def __init__(self) -> None:
        self._sensor_listener: SensorListener | None = None

    def set_sensor_listener(self, listener: SensorListener | None) -> None:
        """홀 센서 변화를 받을 콜백을 등록한다.

        로봇이 옮긴 기물도 센서를 건드리므로, 사람의 수인지는 받는 쪽이 구분해야 한다.
        """
        self._sensor_listener = listener

    def _emit_sensor(self, square: Square, occupied: bool) -> None:
        if self._sensor_listener is not None:
            self._sensor_listener(SensorEvent(square=square, occupied=occupied))

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def home(self) -> None:
        """원점을 다시 잡고 비상정지 상태를 해제한다."""

    @abstractmethod
    async def execute(self, command: MotionCommand) -> HardwareAck:
        """모든 이동이 물리적으로 끝난 뒤 ACK를 반환한다.

        기계적 실패는 예외가 아니라 FAILED ACK로 알리고, 통신 오류만 HardwareError로 낸다.
        """

    @abstractmethod
    async def emergency_stop(self) -> None: ...

    @abstractmethod
    async def set_highlight(self, highlight: Highlight | None) -> None:
        """LED를 새 하이라이트로 교체한다. None이면 모두 끈다."""

    @abstractmethod
    async def read_occupancy(self) -> frozenset[Square]:
        """64칸 홀 센서의 점유 칸."""

    @abstractmethod
    async def read_piece(self, location: Location) -> PieceSymbol | None:
        """헤드를 이동시켜 RFID로 기물을 식별한다. 비어 있으면 None."""
