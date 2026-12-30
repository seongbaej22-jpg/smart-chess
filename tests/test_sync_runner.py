from __future__ import annotations

import asyncio
from collections.abc import Callable

import chess
import pytest

from app.core.event_bus import EventBus
from app.core.fsm import SessionFSM, Trigger
from app.core.schemas import (
    AckStatus,
    Beat,
    BeatScript,
    Event,
    HardwareAck,
    Highlight,
    MotionCommand,
    MoveAction,
    RunOutcome,
    SessionState,
)
from app.hardware.base import HardwareError
from app.hardware.mock_hw import MockHardware
from app.hardware.motion_planner import PhysicalBoard
from app.orchestrator.sync_runner import (
    BeatRunner,
    InvalidScriptError,
    RunnerBusyError,
    RunnerConfig,
)
from app.plugins.voice_tts import MockSpeech, SpeechOutput


class GatedSpeech(SpeechOutput):
    """테스트가 끝낼 시점을 직접 정하는 TTS."""

    def __init__(self) -> None:
        self.gate = asyncio.Event()
        self.started: list[str] = []
        self.cancelled = 0

    async def speak(self, text: str) -> None:
        self.started.append(text)
        try:
            await self.gate.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


class GatedHardware(MockHardware):
    """테스트가 ACK 시점을 직접 정하는 하드웨어."""

    def __init__(self, board: PhysicalBoard) -> None:
        super().__init__(board.placement(), time_scale=0)
        self.gate = asyncio.Event()

    async def execute(self, command: MotionCommand) -> HardwareAck:
        await self.gate.wait()
        return await super().execute(command)


def move(uci: str, speak: str = "") -> Beat:
    return Beat(speak=speak, board_action=MoveAction(uci=uci))


def script(*beats: Beat) -> BeatScript:
    return BeatScript(beats=beats)


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(1):
        while not condition():
            await asyncio.sleep(0)


@pytest.fixture
async def gated(board: PhysicalBoard) -> GatedHardware:
    hw = GatedHardware(board)
    await hw.connect()
    return hw


@pytest.mark.parametrize("speech_first", [True, False])
async def test_barrier_waits_for_both_events(
    board: PhysicalBoard, gated: GatedHardware, speech_first: bool
) -> None:
    speech = GatedSpeech()
    runner = BeatRunner(gated, speech, board)
    task = asyncio.create_task(runner.run(script(move("e2e4", "하나"), Beat(speak="둘"))))
    await until(lambda: speech.started == ["하나"])

    first, second = (
        (speech.gate, gated.gate) if speech_first else (gated.gate, speech.gate)
    )
    first.set()
    await settle()
    assert speech.started == ["하나"], "한쪽만 끝났는데 다음 Beat로 넘어갔다"

    second.set()
    report = await asyncio.wait_for(task, 1)
    assert speech.started == ["하나", "둘"]
    assert (report.outcome, report.completed_beats) == (RunOutcome.COMPLETED, 2)


async def test_event_order_and_led_cleanup(
    board: PhysicalBoard, hardware: MockHardware
) -> None:
    bus = EventBus()
    sub = bus.subscribe(Event)
    beat = Beat(
        speak="중앙",
        board_action=MoveAction(uci="e2e4"),
        highlight=Highlight(squares=("e4",)),
    )
    await BeatRunner(hardware, MockSpeech(time_scale=0), board, bus).run(script(beat))
    sub.close()
    kinds = [e.model_dump()["type"] async for e in sub]
    assert kinds[0] == "beat_started"
    assert set(kinds[1:3]) == {"speech_finished", "motion_finished"}
    assert kinds[3:] == ["beat_completed", "script_finished"]
    assert hardware.highlight is None


async def test_illegal_script_is_rejected_before_anything_happens(
    board: PhysicalBoard, hardware: MockHardware
) -> None:
    speech = MockSpeech(time_scale=0)
    runner = BeatRunner(hardware, speech, board)
    with pytest.raises(InvalidScriptError, match="Beat 1"):
        await runner.run(script(move("e2e4", "좋은 수"), move("e2e4", "환각")))
    assert (speech.spoken, hardware.commands) == ([], [])
    assert not runner.busy


async def test_interrupt_cuts_speech_but_finishes_motion(
    board: PhysicalBoard, gated: GatedHardware
) -> None:
    speech = GatedSpeech()
    runner = BeatRunner(gated, speech, board)
    task = asyncio.create_task(runner.run(script(move("e2e4", "하나"), Beat(speak="둘"))))
    await until(lambda: speech.started == ["하나"])

    runner.interrupt()
    await settle()
    assert speech.cancelled == 1
    assert not task.done(), "기물이 움직이는 중에 재생이 끝났다"

    gated.gate.set()
    report = await asyncio.wait_for(task, 1)
    assert (report.outcome, report.completed_beats) == (RunOutcome.INTERRUPTED, 0)
    assert speech.started == ["하나"]
    assert board.ply == 1
    assert gated.placement == board.placement()


async def test_cancelling_run_still_waits_for_motion(
    board: PhysicalBoard, gated: GatedHardware
) -> None:
    speech = GatedSpeech()
    runner = BeatRunner(gated, speech, board)
    task = asyncio.create_task(runner.run(script(move("e2e4", "하나"))))
    await until(lambda: speech.started == ["하나"])
    task.cancel()
    await settle()
    assert runner.busy
    with pytest.raises(RunnerBusyError):
        await runner.run(script(Beat(speak="끼어들기")))

    gated.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not runner.busy
    assert gated.placement == board.placement()


async def test_motion_failure_stops_script_and_keeps_logical_board(
    board: PhysicalBoard, hardware: MockHardware
) -> None:
    speech = GatedSpeech()
    hardware.fail_next_command()
    runner = BeatRunner(hardware, speech, board)
    report = await asyncio.wait_for(
        runner.run(script(move("e2e4", "하나"), Beat(speak="둘"))), 1
    )
    assert (report.outcome, report.fault) == (RunOutcome.FAULTED, "주입된 고장")
    assert speech.started == ["하나"]
    assert board.fen == chess.STARTING_FEN


async def test_missing_ack_triggers_emergency_stop(
    board: PhysicalBoard, gated: GatedHardware
) -> None:
    config = RunnerConfig(transfer_timeout_s=0.01)
    runner = BeatRunner(gated, MockSpeech(time_scale=0), board, config=config)
    report = await runner.run(script(move("e2e4")))
    assert report.outcome is RunOutcome.FAULTED
    assert gated.halted


async def test_lost_connection_is_reported_as_fault(
    board: PhysicalBoard, hardware: MockHardware, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(command: MotionCommand) -> HardwareAck:
        raise HardwareError("USB 분리")

    monkeypatch.setattr(hardware, "execute", broken)
    report = await BeatRunner(hardware, MockSpeech(time_scale=0), board).run(
        script(move("e2e4"))
    )
    assert report.fault is not None and "USB 분리" in report.fault
    assert hardware.halted


async def test_wrong_ack_id_is_a_fault(
    board: PhysicalBoard, hardware: MockHardware, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def stale(command: MotionCommand) -> HardwareAck:
        return HardwareAck(command_id="old", status=AckStatus.OK, completed_transfers=1)

    monkeypatch.setattr(hardware, "execute", stale)
    report = await BeatRunner(hardware, MockSpeech(time_scale=0), board).run(
        script(move("e2e4"))
    )
    assert report.outcome is RunOutcome.FAULTED
    assert board.ply == 0


async def test_sensor_mismatch_is_a_fault(
    board: PhysicalBoard, hardware: MockHardware
) -> None:
    hardware.human_lift("a2")  # 누군가 기물을 치웠다
    report = await BeatRunner(hardware, MockSpeech(time_scale=0), board).run(
        script(move("e2e4"))
    )
    assert report.fault == "센서 불일치: a2"


async def test_speech_failure_does_not_stop_the_board(
    board: PhysicalBoard, hardware: MockHardware
) -> None:
    class BrokenSpeech(SpeechOutput):
        async def speak(self, text: str) -> None:
            raise OSError("스피커 없음")

    report = await BeatRunner(hardware, BrokenSpeech(), board).run(
        script(move("e2e4", "하나"), move("e7e5"))
    )
    assert report.outcome is RunOutcome.COMPLETED
    assert report.speech_failures == (0,)
    assert board.ply == 2


async def test_explore_variation_then_roll_back(
    board: PhysicalBoard, hardware: MockHardware
) -> None:
    """본선 → 변화수(잡기 포함) 탐색 → 물리적 복귀까지의 전체 흐름."""
    fsm = SessionFSM()
    runner = BeatRunner(hardware, MockSpeech(time_scale=0), board)

    async def narrate(*beats: Beat) -> None:
        fsm.fire(Trigger.ASK)
        fsm.fire(Trigger.SCRIPT_READY)
        assert (await runner.run(script(*beats))).outcome is RunOutcome.COMPLETED
        fsm.fire(Trigger.FINISH)

    fsm.fire(Trigger.START)
    await narrate(move("e2e4", "본선"), move("d7d5"))
    mainline = board.placement()
    fsm.rollback.push(board.checkpoint("본선"))
    await narrate(move("e4d5", "잡는다면"), move("d8d5"), move("b1c3"))
    assert fsm.is_exploring

    checkpoint = fsm.rollback.peek()
    undo = checkpoint.undo_from(board.ply)
    fsm.fire(Trigger.ROLLBACK)
    assert (
        await runner.run(script(Beat(board_action=undo)))
    ).outcome is RunOutcome.COMPLETED
    fsm.rollback.pop()
    fsm.fire(Trigger.FINISH)

    assert board.fen == checkpoint.fen
    assert hardware.placement == board.placement() == mainline
    assert (fsm.state, fsm.is_exploring) == (SessionState.READY, False)
