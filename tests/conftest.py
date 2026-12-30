from __future__ import annotations

import pytest

from app.hardware.mock_hw import MockHardware
from app.hardware.motion_planner import PhysicalBoard


@pytest.fixture
def board() -> PhysicalBoard:
    return PhysicalBoard()


@pytest.fixture
async def hardware(board: PhysicalBoard) -> MockHardware:
    hw = MockHardware(board.placement(), time_scale=0)
    await hw.connect()
    return hw
