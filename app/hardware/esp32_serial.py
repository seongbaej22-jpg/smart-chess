"""실제 ESP32 드라이버 자리. 펌웨어 프로토콜이 정해지면 구현한다."""

from __future__ import annotations

from app.core.schemas import (
    HardwareAck,
    Highlight,
    Location,
    MotionCommand,
    PieceSymbol,
    Square,
)
from app.hardware.base import HardwareInterface

_MESSAGE = "ESP32 드라이버는 아직 구현되지 않았습니다. MockHardware를 사용하세요."


class Esp32SerialHardware(HardwareInterface):
    def __init__(self, port: str, baudrate: int = 921_600) -> None:
        super().__init__()
        self.port = port
        self.baudrate = baudrate

    async def connect(self) -> None:
        raise NotImplementedError(_MESSAGE)

    async def close(self) -> None:
        raise NotImplementedError(_MESSAGE)

    async def home(self) -> None:
        raise NotImplementedError(_MESSAGE)

    async def execute(self, command: MotionCommand) -> HardwareAck:
        raise NotImplementedError(_MESSAGE)

    async def emergency_stop(self) -> None:
        raise NotImplementedError(_MESSAGE)

    async def set_highlight(self, highlight: Highlight | None) -> None:
        raise NotImplementedError(_MESSAGE)

    async def read_occupancy(self) -> frozenset[Square]:
        raise NotImplementedError(_MESSAGE)

    async def read_piece(self, location: Location) -> PieceSymbol | None:
        raise NotImplementedError(_MESSAGE)
