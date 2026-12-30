"""배리어 동기화 러너.

각 Beat에서 TTS와 기물 이동을 동시에 시작하고, 둘 다 끝나야 다음 Beat로 넘어간다.

안전 규칙:
- 말은 언제든 끊을 수 있지만 기물 이동은 끊지 않는다. 헤드가 기물을 쥔 채 멈추면
  실제 판과 논리 보드가 어긋나므로, 중단 요청이 와도 ACK까지 기다린다.
- 논리 보드는 ACK를 받고 홀 센서 점유가 예상과 일치한 뒤에만 갱신한다.
- 스크립트의 모든 수를 재생 전에 검증한다. 불법 수가 하나라도 있으면 시작하지 않는다.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from app.core.event_bus import EventBus
from app.core.schemas import (
    AckStatus,
    Beat,
    BeatCompleted,
    BeatScript,
    BeatStarted,
    Highlight,
    MotionFinished,
    RunOutcome,
    RunReport,
    ScriptFinished,
    SpeechFinished,
)
from app.hardware.base import HardwareInterface
from app.hardware.motion_planner import MotionPlan, MotionPlanningError, PhysicalBoard
from app.plugins.voice_tts import SpeechOutput

logger = logging.getLogger(__name__)


class RunnerBusyError(RuntimeError):
    pass


class InvalidScriptError(ValueError):
    pass


@dataclass(frozen=True)
class RunnerConfig:
    speech_timeout_s: float = 60.0
    transfer_timeout_s: float = 20.0  # 기물 하나를 옮기는 데 허용하는 시간
    io_timeout_s: float = 2.0  # LED, 센서, 비상정지


@dataclass(frozen=True)
class _BeatResult:
    speech_ok: bool
    fault: str | None
    interrupted: bool


class BeatRunner:
    def __init__(
        self,
        hardware: HardwareInterface,
        speech: SpeechOutput,
        board: PhysicalBoard,
        bus: EventBus | None = None,
        config: RunnerConfig | None = None,
    ) -> None:
        self._hardware = hardware
        self._speech = speech
        self._board = board
        self._bus = bus if bus is not None else EventBus()
        self._config = config if config is not None else RunnerConfig()
        self._stop = asyncio.Event()
        self._running = False
        self._motion: asyncio.Task[str | None] | None = None

    @property
    def busy(self) -> bool:
        """재생 중이거나, 재생이 취소됐어도 기물이 아직 움직이는 중이면 True."""
        return self._running or (self._motion is not None and not self._motion.done())

    def interrupt(self) -> None:
        """말을 즉시 멈추고, 진행 중인 기물 이동이 끝나는 대로 재생을 마친다.

        실제로 멈춘 시점은 run()이 INTERRUPTED를 반환할 때다.
        """
        if self._running:
            self._stop.set()

    async def run(self, script: BeatScript) -> RunReport:
        if self.busy:
            raise RunnerBusyError("이미 다른 해설을 실행 중입니다")
        self._validate(script)
        self._running = True
        self._stop.clear()
        try:
            report = await self._run_beats(script)
        finally:
            try:
                await self._show(None)
            finally:
                self._running = False
        self._bus.publish(ScriptFinished(report=report))
        return report

    def _validate(self, script: BeatScript) -> None:
        simulated = self._board.copy()
        for index, beat in enumerate(script.beats):
            if beat.board_action is None:
                continue
            try:
                simulated.commit(simulated.plan(beat.board_action))
            except MotionPlanningError as exc:
                raise InvalidScriptError(f"Beat {index}: {exc}") from exc

    async def _run_beats(self, script: BeatScript) -> RunReport:
        completed = 0
        speech_failures: list[int] = []

        def report(outcome: RunOutcome, fault: str | None = None) -> RunReport:
            return RunReport(
                outcome=outcome,
                completed_beats=completed,
                fen=self._board.fen,
                fault=fault,
                speech_failures=tuple(speech_failures),
            )

        for index, beat in enumerate(script.beats):
            if self._stop.is_set():
                return report(RunOutcome.INTERRUPTED)
            result = await self._run_beat(index, beat)
            if not result.speech_ok:
                speech_failures.append(index)
            if result.fault is not None:
                return report(RunOutcome.FAULTED, result.fault)
            if result.interrupted:
                return report(RunOutcome.INTERRUPTED)
            completed += 1
            self._bus.publish(BeatCompleted(index=index))
        return report(RunOutcome.COMPLETED)

    async def _run_beat(self, index: int, beat: Beat) -> _BeatResult:
        await self._show(beat.highlight)
        plan = self._board.plan(beat.board_action) if beat.board_action else None
        self._bus.publish(BeatStarted(index=index, beat=beat))

        speech = asyncio.create_task(self._say(index, beat.speak))
        motion = asyncio.create_task(self._move(index, plan))
        stop = asyncio.create_task(self._stop.wait())
        self._motion = motion
        cut_short = False
        try:
            while not (speech.done() and motion.done()):
                watched: set[asyncio.Task[bool] | asyncio.Task[str | None]] = {
                    task for task in (speech, motion, stop) if not task.done()
                }
                await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
                faulted = motion.done() and motion.result() is not None
                if (stop.done() or faulted) and not speech.done():
                    cut_short = True
                    speech.cancel()
                    await asyncio.wait({speech})
        finally:
            # run() 자체가 취소된 경우에도 기물 이동은 끝까지 기다린다.
            stop.cancel()
            speech.cancel()
            await asyncio.wait({speech, motion, stop})

        return _BeatResult(
            speech_ok=cut_short or speech.result(),
            fault=motion.result(),
            interrupted=cut_short,
        )

    async def _say(self, index: int, text: str) -> bool:
        if not text.strip():
            return True
        ok = True
        try:
            async with asyncio.timeout(self._config.speech_timeout_s):
                await self._speech.speak(text)
        except Exception:
            # 소리가 안 나도 판은 안전하므로 해설은 계속한다.
            logger.exception("Beat %d 음성 출력 실패", index)
            ok = False
        self._bus.publish(SpeechFinished(index=index, ok=ok))
        return ok

    async def _move(self, index: int, plan: MotionPlan | None) -> str | None:
        """이동을 실행하고 고장 사유를 반환한다. 정상이면 None."""
        if plan is None:
            return None
        fault = await self._execute(plan)
        if fault is None:
            self._board.commit(plan)
        else:
            logger.error("Beat %d 기물 이동 실패: %s", index, fault)
        self._bus.publish(
            MotionFinished(index=index, ok=fault is None, fen=self._board.fen)
        )
        return fault

    async def _execute(self, plan: MotionPlan) -> str | None:
        command = plan.command
        try:
            async with asyncio.timeout(
                self._config.transfer_timeout_s * len(command.transfers)
            ):
                ack = await self._hardware.execute(command)
            if ack.command_id != command.command_id:
                return await self._halt("다른 명령의 ACK를 받았습니다")
            if ack.status is not AckStatus.OK:
                return ack.error or "하드웨어가 실패를 보고했습니다"
            if ack.completed_transfers != len(command.transfers):
                return await self._halt("일부 이동만 완료됐습니다")
            async with asyncio.timeout(self._config.io_timeout_s):
                actual = await self._hardware.read_occupancy()
        except TimeoutError:
            return await self._halt("하드웨어 응답 시간 초과")
        except Exception as exc:
            return await self._halt(f"하드웨어 오류: {exc}")
        if mismatch := actual ^ plan.result.occupancy():
            return f"센서 불일치: {', '.join(sorted(mismatch))}"
        return None

    async def _halt(self, reason: str) -> str:
        try:
            async with asyncio.timeout(self._config.io_timeout_s):
                await self._hardware.emergency_stop()
        except Exception:
            logger.exception("비상정지 명령 실패")
            return f"{reason} (비상정지 명령도 실패)"
        return reason

    async def _show(self, highlight: Highlight | None) -> None:
        try:
            async with asyncio.timeout(self._config.io_timeout_s):
                await self._hardware.set_highlight(highlight)
        except Exception:
            logger.exception("LED 갱신 실패")
