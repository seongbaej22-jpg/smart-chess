"""대국과 복기 한 판을 관리하는 최상위 오케스트레이터.

발화 → 라우터 → 팩트 추출 → Beat 생성 → 배리어 동기화 재생의 순서를 책임진다.

판 상태의 규칙:
- 논리 보드(HandBoard)는 항상 실제 판과 같다. 사람이 손으로 둔 수도 센서로 알아내는
  즉시 반영한다. 다르다고 의심되면 FAULT로 멈추고 recover_from_fault()로 다시 읽는다.
- 복기 중의 모든 이동은 탐색이다. 움직이기 전에 체크포인트를 쌓아 두므로, 질문이 몇
  겹으로 이어져도 rollback_to_anchor() 한 번이면 탐색을 시작한 국면으로 돌아간다.
- 발화는 한 번에 하나만 처리한다. 새 발화가 오면 재생 중이던 해설은 말을 멈추고,
  진행 중인 기물 이동이 끝난 뒤 새 발화로 넘어간다.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar

import chess

from app.analyzer.evidence import (
    ConceptId,
    EvidenceExtractor,
    PositionDiagnosis,
    concept_of,
    static_evidence,
)
from app.analyzer.fact_extractor import FactExtractor
from app.analyzer.move_advice import AdviceConfig, MoveAdvice, MoveAdvisor
from app.analyzer.move_reasons import ContrastConfig, MoveReasoner, MoveReasons
from app.analyzer.stockfish_engine import EngineError, StockfishEngine
from app.coach.advice_lines import concept_of_purpose
from app.coach.beat_generator import BeatGenerator
from app.coach.drilldown import Subject, choose_subject
from app.coach.layers import told_at_once
from app.coach.llm_client import LlmClient
from app.coach.move_why import concerns
from app.coach.narration import BAD_GRADES, ROLLBACK_LINE
from app.coach.prepare import Preparer
from app.coach.questions import asks_why
from app.coach.review import GameMistake, PreparedReview
from app.coach.review_cue import PARTS, ReviewCue, ReviewPart, ReviewStep
from app.coach.review_scenes import closing, opening, review_scenes
from app.coach.router import Router
from app.coach.scenes import Scene, beats_of
from app.coach.utterance import squares_in
from app.coach.schemas import (
    BeatRequest,
    CoachScript,
    CoachTool,
    DecisionSource,
    DiagnosisReady,
    EvalUpdated,
    ExplanationContext,
    SpokenLine,
    FactsExtracted,
    FaultRecovered,
    HandMove,
    HandMoveDetected,
    HandPlacement,
    Layer,
    LayerExplained,
    LocationMismatch,
    ModeChanged,
    MoveAdvised,
    MovesCompared,
    Notice,
    NoticeLevel,
    RecoveryReport,
    RecoveryStatus,
    ReviewView,
    RollbackScope,
    RouterDecided,
    RouterDecision,
    RouterInput,
    ScriptPrepared,
    SessionMode,
)
from app.core.event_bus import EventBus
from app.core.fsm import Checkpoint, SessionFSM, Trigger
from app.core.schemas import (
    MATE_SCORE_CP,
    AckStatus,
    AnalysisFactBundle,
    Beat,
    BeatScript,
    BoardAction,
    Highlight,
    Location,
    MotionCommand,
    MoveAction,
    MoveAnalysis,
    MoveGrade,
    PieceSymbol,
    RunOutcome,
    RunReport,
    SensorEvent,
    SessionState,
    Side,
    Square,
    UciMove,
    UndoAction,
)
from app.hardware.base import HardwareInterface
from app.hardware.hand_board import (
    DetectedMove,
    HandBoard,
    HandMoveTracker,
    LineAction,
    reverse_transfers,
)
from app.hardware.motion_planner import SLOTS_PER_COLOR, MotionPlan, MotionPlanningError
from app.orchestrator.sync_runner import BeatRunner, InvalidScriptError, RunnerConfig
from app.plugins.voice_tts import SpeechOutput
from app.tutor.desk import KnownLine, ShownStep, Start
from app.tutor.models import TutorError
from app.tutor.tutor import Tutor, TutorAnswer, TutorFailed, TutorScene

logger = logging.getLogger(__name__)

T = TypeVar("T")

HAND_MOVE_WINDOW_S = 5.0
EVAL_DEPTH = 12

# 실제 기물을 원하는 배치로 만드는 동작. 시뮬레이터는 즉시, 실제 판은 로봇이 한다.
Arrange = Callable[[Mapping[Location, PieceSymbol]], Awaitable[None]]

_ALL_LOCATIONS: tuple[Location, ...] = (
    *chess.SQUARE_NAMES,
    *(f"{color}{slot:02d}" for color in "WB" for slot in range(SLOTS_PER_COLOR)),
)


@dataclass(frozen=True)
class SessionConfig:
    user_side: Side = Side.WHITE
    hand_window_s: float = HAND_MOVE_WINDOW_S
    analysis_depth: int | None = None  # None이면 엔진 기본값
    eval_depth: int = EVAL_DEPTH
    # 두 수의 미래를 견주는 방법. 기다릴 여유가 없는 기기에서는 None으로 꺼 둔다
    contrast: ContrastConfig | None = ContrastConfig()
    # 비슷하게 좋은 수, 상대의 계획, 다른 수의 손해를 보는 방법. None이면 언제나 엔진의 최선수를 권한다
    advice: AdviceConfig | None = AdviceConfig()
    io_timeout_s: float = 5.0  # 복구 중 하드웨어 응답을 기다리는 시간


@dataclass(frozen=True)
class _HandRecord:
    """손으로 둔 수와 그 수를 판정할 국면."""

    move: HandMove
    fen_before: str
    placement: HandPlacement
    assumed_pass: bool


@dataclass(frozen=True)
class _ToldMove:
    """코치가 방금 말한 수. '그 수가 왜 좋아?'가 가리키는 대상이다."""

    facts: AnalysisFactBundle
    shown: tuple[UciMove, ...]  # 그 수부터 지금 판까지 둔 수
    fen: str  # 말을 마쳤을 때의 국면
    concept: ConceptId | None = None  # 까닭으로 말한 개념


class SessionManager:
    # 국면을 새로 불러올 때마다 _reset_position()이 다시 만드는 상태
    _board: HandBoard
    _runner: BeatRunner
    _anchor: Checkpoint | None  # 가장 바깥 탐색이 시작된 지점
    _hand: _HandRecord | None
    _pending: UciMove | None
    _line: tuple[UciMove, ...]  # 시연하고 남은 수순
    _line_fen: str
    _shown: AnalysisFactBundle | None  # 탐색에서 마지막으로 보여 준 수
    _context: ExplanationContext | None  # 이어 가던 형세 설명
    _context_ply: int  # 그 설명을 시작한 국면의 수순 위치
    _demo_fen: str | None  # 그 설명의 수순을 시연하고 난 국면
    _last_tool: tuple[str, CoachTool] | None  # 방금 쓴 도구와 그때의 국면
    _told: _ToldMove | None
    _advice: MoveAdvice | None  # 마지막 수의 근거. _why처럼 다시 계산하지 않으려고 둔다
    _why: MoveReasons | None  # 마지막으로 견준 결과. 같은 것을 또 물으면 다시 계산하지 않는다
    # 마지막으로 진단한 국면과, 그때 분석한 최선수
    _diagnosis: tuple[AnalysisFactBundle, PositionDiagnosis] | None
    _fault: str | None
    _failed_action: BoardAction | None  # 고장 났을 때 하던 이동
    _review: GameMistake | None  # 보고 있는 실수
    _review_part: ReviewPart | None  # 그 실수에서 방금 말한 칸
    # 지난 장면으로 돌아가 있는 동안의 대국 전체. 대국으로 돌아갈 때 이 수순을 다시 둔다
    _game: tuple[UciMove, ...] | None
    _heard: list[str]  # 2층에 마지막으로 물은 뒤로 오간 말

    def __init__(
        self,
        hardware: HardwareInterface,
        speech: SpeechOutput,
        engine: StockfishEngine,
        *,
        llm: LlmClient | None = None,
        bus: EventBus | None = None,
        config: SessionConfig | None = None,
        runner_config: RunnerConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        preparer: Preparer | None = None,
        tutor: Tutor | None = None,
    ) -> None:
        self.bus = bus if bus is not None else EventBus()
        self._hardware = hardware
        self._speech = speech
        self._engine = engine
        self._extractor = FactExtractor(engine)
        self._router = Router(llm)
        self._generator = BeatGenerator(llm)
        self._config = config if config is not None else SessionConfig()
        self._evidence = EvidenceExtractor(engine, depth=self._config.analysis_depth)
        contrast = self._config.contrast
        self._reasoner = MoveReasoner(engine, contrast) if contrast is not None else None
        advice, depth = self._config.advice, self._config.analysis_depth
        if advice is not None and depth is not None:
            advice = replace(advice, depth=depth)  # 추천과 등급이 어긋나지 않게 같은 깊이로 본다
        self._advisor = MoveAdvisor(engine, advice) if advice is not None else None
        self._runner_config = runner_config
        self._clock = clock
        self._preparer = preparer  # 1층: 복기를 미리 준비한다. 없으면 물을 때마다 계산한다
        self._tutor = tutor  # 2층. 없으면 모든 질문에 1층이 답한다
        self._waiting: asyncio.Task[Any] | None = None  # 새 말이 오면 바로 그만둘 일
        self._fsm = SessionFSM(self.bus)
        self._mode = SessionMode.PLAY
        self._lock = asyncio.Lock()
        self._epoch = 0  # 새 발화나 손 이동이 오면 올라간다. 낡은 답을 버리는 데 쓴다
        self._tasks: set[asyncio.Task[None]] = set()
        self._eval_task: asyncio.Task[None] | None = None
        self._evaluation: EvalUpdated | None = None
        self._repairing = False
        self._lit = False  # 설명이 끝난 뒤에도 근거의 LED를 켜 둔 상태
        self._tracker = HandMoveTracker()
        self._reset_position(chess.STARTING_FEN)

    # --- 상태 조회 ---

    @property
    def board(self) -> HandBoard:
        """논리 보드의 사본."""
        return self._board.copy()

    @property
    def fen(self) -> str:
        return self._board.fen

    @property
    def mode(self) -> SessionMode:
        return self._mode

    @property
    def state(self) -> SessionState:
        return self._fsm.state

    @property
    def user_side(self) -> Side:
        return self._config.user_side

    @property
    def exploring_depth(self) -> int:
        """겹친 탐색의 수. 0이면 원래 국면이다."""
        return len(self._fsm.rollback)

    @property
    def anchor_fen(self) -> str | None:
        return self._anchor.fen if self._anchor is not None else None

    @property
    def pending_move(self) -> UciMove | None:
        """좌표만 말해 확정을 기다리는 수."""
        return self._pending

    @property
    def fault(self) -> str | None:
        return self._fault

    @property
    def evaluation(self) -> EvalUpdated | None:
        return self._evaluation

    @property
    def explanation(self) -> ExplanationContext | None:
        """이어 가던 형세 설명. 다른 국면으로 넘어갔으면 None."""
        return self._live_context()

    @property
    def diagnosis(self) -> PositionDiagnosis | None:
        """마지막으로 진단한 국면의 근거 자료."""
        return self._diagnosis[1] if self._diagnosis is not None else None

    @property
    def review(self) -> ReviewView | None:
        """복기의 진행. 미리 준비하지 않는 세션이면 None."""
        if self._preparer is None:
            return None
        mistakes = self._preparer.mistakes
        active = self._reviewing()
        return ReviewView(
            total=len(mistakes),
            ready=sum(self._preparer.is_ready(m) for m in mistakes),
            searching=self._preparer.searching,
            index=mistakes.index(active) if active is not None else None,
            part=self._review_part if active is not None else None,
        )

    @property
    def last_move(self) -> UciMove | None:
        """지금 판에서 마지막에 둔 수. 한 수 쉬기는 세지 않는다."""
        moves = [move for move in self._board.board().move_stack if move]
        return moves[-1].uci() if moves else None

    @property
    def recent_hand_move(self) -> HandMove | None:
        record = self._hand
        if record is None or self.hand_move_age > self._config.hand_window_s:
            return None
        return record.move

    @property
    def hand_move_age(self) -> float:
        """마지막 손 이동 뒤로 지난 시간(초)."""
        return self._clock() - self._hand.move.at if self._hand is not None else 0.0

    # --- 시작과 종료 ---

    async def start(self) -> None:
        await self._hardware.connect()
        await self._hardware.home()
        self._hardware.set_sensor_listener(self._on_sensor)
        self._fsm.fire(Trigger.START)
        self._refresh_eval()

    async def close(self) -> None:
        self.interrupt()
        self._hardware.set_sensor_listener(None)
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        async with self._lock:
            if self._fsm.can(Trigger.END):
                self._fsm.fire(Trigger.END)
        if self._preparer is not None:
            await self._preparer.close()
        if self._tutor is not None:
            await self._tutor.close()

    async def load_position(
        self, fen: str, arrange: Arrange | None = None, moves: Sequence[UciMove] = ()
    ) -> None:
        """새 국면으로 판을 다시 시작한다. 고장 상태에서도 쓸 수 있다.

        moves를 주면 fen에서 그 수들을 둔 대국으로 시작한다. 지난 수를 알아야 복기할 수 있다."""
        board = HandBoard(fen)  # 성립하지 않는 국면이면 아무것도 바꾸기 전에 실패한다
        for uci in moves:
            board.adopt(uci)
        self.interrupt()
        async with self._lock:
            if arrange is not None:
                await arrange(board.placement())
            if await self._hardware.read_occupancy() != board.occupancy():
                raise MotionPlanningError("실제 판의 기물 배치가 불러올 국면과 다릅니다")
            await self._hardware.home()
            await self._light(None)
            if self._fsm.can(Trigger.END):
                self._fsm.fire(Trigger.END)
            self._reset_position(fen, board)
            self._fsm.fire(Trigger.START)
            self._refresh_eval()

    async def set_mode(self, mode: SessionMode) -> None:
        """대국으로 돌아갈 때는 탐색하던 기물을 먼저 원래 국면으로 되돌린다."""
        self.interrupt()
        async with self._lock:
            await self._switch_mode(mode)

    # --- 사용자 입력 ---

    def interrupt(self) -> None:
        """생각 중인 답은 버리고, 재생 중인 말은 멈춘다. 움직이던 기물은 끝까지 옮긴다."""
        self._epoch += 1
        self._stop_waiting()
        self._runner.interrupt()

    async def settle_for_hand(self, src: Location, dst: Location) -> None:
        """사람이 src에서 dst로 옮겨도 되는 상태로 만든다.

        로봇이 멈출 때까지 기다리고, 앞서 잘못 옮겨 둔 기물이 있으면 먼저 되돌린다.
        """
        self.interrupt()
        async with self._lock:
            if self.state is not SessionState.READY or not self._board.displaced:
                return
            if not self._board.returns_displaced(src, dst):
                await self._rollback(RollbackScope.STEP)

    async def handle_utterance(self, text: str) -> RouterDecision:
        decision = await self._route(text)
        if decision.tool is CoachTool.IGNORE:
            return decision  # 혼잣말로 진행 중인 해설을 끊지 않는다
        routed_fen = self.fen
        self.interrupt()
        epoch = self._epoch
        async with self._lock:
            if epoch != self._epoch:
                return decision  # 기다리는 동안 더 새로운 말이 왔다
            if self.state is SessionState.FAULT:
                self._notify(NoticeLevel.WARNING, "고장 상태입니다. 먼저 RFID 복구를 실행하세요.")
                return decision
            if self.fen != routed_fen:  # 끊긴 해설이 기물을 더 옮겼다
                decision = await self._route(text)
            if self._preparer is not None:
                self._preparer.hold()  # 답하는 동안은 미리 계산하는 엔진이 CPU를 양보한다
            try:
                self._heard.append(f"사용자: {text}")
                await self._dispatch(decision, text, epoch)
            finally:
                if self._preparer is not None:
                    self._preparer.release()
        return decision

    async def rollback_to_anchor(self) -> bool:
        """탐색을 시작한 국면으로 기물을 되돌린다. 되돌릴 것이 없거나 실패하면 False."""
        self.interrupt()
        async with self._lock:
            if self.state is SessionState.FAULT:
                return False
            return await self._rollback(RollbackScope.ANCHOR)

    async def demonstrate_move(self, uci: UciMove, speak: str) -> RunReport | None:
        """분석 없이 수 하나를 탐색으로 둔다. 시뮬레이터의 고장 시험에 쓴다."""
        self.interrupt()
        async with self._lock:
            if self.state is not SessionState.READY or not self._is_legal(uci):
                return None
            self._fsm.fire(Trigger.ASK)
            self._push_checkpoint(uci)
            return await self._play(
                BeatScript(beats=(Beat(speak=speak, board_action=MoveAction(uci=uci)),))
            )

    # --- 발화 처리 ---

    async def _route(self, text: str, *, tutor: bool = True) -> RouterDecision:
        board = self._board.board()
        context = self._live_context()
        last, told = self._last_tool, self._live_told()
        request = RouterInput(
            mode=self._mode,
            turn=Side.WHITE if board.turn == chess.WHITE else Side.BLACK,
            utterance_text=text,
            recent_hand_move=self.recent_hand_move,
            current_board_fen=board.fen(),
            user_side=self.user_side,
            last_tool=last[1] if last is not None and last[0] == self.fen else None,
            shown_move=told.facts.move if told is not None else None,
            shown_fen=self._shown_fen(told),
            move_concept=told.concept if told is not None else None,
            context_layer=context.current_layer if context is not None else None,
            context_concept=context.active_concept_id if context is not None else None,
            review=self._review_cue(),
            tutor=tutor and self._tutor is not None,
        )
        started = time.perf_counter()
        decision = await self._router.route(request)
        self.bus.publish(
            RouterDecided(utterance=text, decision=decision, elapsed_ms=_ms_since(started))
        )
        return decision

    async def _dispatch(self, decision: RouterDecision, text: str, epoch: int) -> None:
        reviewing = self._mode is SessionMode.REVIEW
        match decision.tool:
            case CoachTool.IGNORE:
                return
            case CoachTool.ROLLBACK:
                if decision.target_mode is not None:
                    await self._switch_mode(decision.target_mode)
                else:
                    await self._rollback(decision.rollback_scope or RollbackScope.ANCHOR)
                return
            case CoachTool.REVIEW:
                assert decision.review is not None
                await self._tell_review(decision.review, text, epoch)
                return
            case CoachTool.COMMIT_MOVE if not reviewing:
                await self._commit_move(decision, text, epoch)
                return
            case CoachTool.CONTINUE_LINE if not reviewing and not self.exploring_depth:
                return  # 대국 중에는 보여 주던 수순이 있을 때만 기물을 움직인다
        # 여기서부터는 설명이다. 어긋난 채로 남은 손 이동은 그 수를 묻는 질문이 아니면 되돌린다.
        if self._board.displaced and not decision.from_hand:
            if not await self._rollback(RollbackScope.STEP):
                return
        match decision.tool:
            case CoachTool.COMMIT_MOVE | CoachTool.BARE_MOVE | CoachTool.WHAT_IF_MOVE:
                if decision.tool is CoachTool.BARE_MOVE and not reviewing:
                    await self._propose_move(decision, text, epoch)
                elif decision.uci is not None:
                    if decision.from_shown and not await self._rollback(RollbackScope.STEP):
                        return
                    await self._what_if(
                        decision.uci, text, epoch, from_hand=decision.from_hand
                    )
                else:
                    await self._ask_back(decision, text, epoch)
            case CoachTool.CONTINUE_LINE:
                await self._continue_line(text, epoch)
            case CoachTool.SUGGEST_BEST:
                await self._suggest(text, epoch)
            case CoachTool.EXPLAIN_MISTAKE:
                await self._explain_mistake(text, epoch)
            case CoachTool.EXPLAIN_MOVE:
                await self._explain_move(text, epoch)
            case CoachTool.ASK_TUTOR:
                await self._ask_tutor(text, epoch)
            case CoachTool.EXPLAIN_POSITION | CoachTool.EXPLAIN_LAYER:
                if decision.target_mode is not None:
                    await self._switch_mode(decision.target_mode)
                await self._explain(decision, text, epoch)
            case _:
                await self._answer(BeatRequest(tool=decision.tool, question=text), epoch)

    async def _what_if(
        self, uci: UciMove, text: str, epoch: int, *, from_hand: bool = False
    ) -> None:
        """가정한 수를 판에서 보여 주고 반박한다. 불법 수면 이유를 말하고 되돌린다."""
        record = self._hand if from_hand else None
        fen, placement, assumed = self.fen, HandPlacement.NOT_MOVED, False
        if record is not None:
            fen, placement = record.fen_before, record.placement
            assumed = record.assumed_pass
        elif passed := self._passed_fen_for(uci):
            fen, assumed = passed, True

        self._fsm.fire(Trigger.ASK)
        facts = await self._extract(fen, uci, epoch)
        if facts is None:
            return
        legal = isinstance(facts, AnalysisFactBundle)
        request = BeatRequest(
            tool=CoachTool.WHAT_IF_MOVE,
            question=text,
            facts=facts,
            placement=placement,
            assumed_pass=assumed and legal,
            why=await self._compare(facts, epoch, asked=asks_why(text)),
            advice=await self._advise(facts, epoch, asked=True) if asks_why(text) else None,
        )
        script = await self._write(request, epoch)
        if script is None:
            return
        if record is None and legal:
            self._push_checkpoint(text)
            if assumed:
                self._board.pass_turn()
        await self._demonstrate(script, facts, placement)

    async def _continue_line(self, text: str, epoch: int) -> None:
        """보여 주던 수순을 이어서 둔다. 남은 수순이 없으면 현재 국면의 최선을 둔다."""
        context = self._live_context()
        self._fsm.fire(Trigger.ASK)
        move = self._line[0] if self._line and self._line_fen == self.fen else None
        facts = await self._extract(self.fen, move, epoch)
        await self._demonstrate_best(CoachTool.CONTINUE_LINE, facts, text, epoch)
        if context is not None and self.fen != context.fen:
            # 위협 수순을 이어 본 것이므로 하던 형세 설명으로 돌아갈 수 있어야 한다.
            self._context, self._demo_fen = context, self.fen

    async def _suggest(self, text: str, epoch: int) -> None:
        # 위협을 보여 준 뒤의 '그럼 어떻게 막아?'는 시연하기 전 국면을 묻는 말이다.
        if not await self._return_to_context():
            return
        self._fsm.fire(Trigger.ASK)
        facts = await self._extract(self.fen, await self._recommend(), epoch)
        if isinstance(facts, AnalysisFactBundle) and facts.grade in BAD_GRADES:
            # 후보를 넓게 본 분석과 한 수만 본 분석이 어긋났다. 아쉬운 수를 권하지 않는다
            facts = await self._extract(self.fen, facts.best_moves[0].move, epoch)
        await self._demonstrate_best(CoachTool.SUGGEST_BEST, facts, text, epoch)

    async def _demonstrate_best(
        self, tool: CoachTool, facts: MoveAnalysis | None, text: str, epoch: int
    ) -> None:
        if facts is None:
            return
        # 대국 중의 힌트는 LED로만 알려 준다. 수는 사람이 직접 둔다.
        demonstrate = self._mode is SessionMode.REVIEW or self.exploring_depth > 0
        suggesting = tool is CoachTool.SUGGEST_BEST
        advice = await self._advise(facts, epoch) if suggesting else None
        # 추천에는 근거를 하나만 말한다. 이미 있으면 오래 걸리는 견주기는 '왜?'라고 물을 때 한다
        told = advice is not None and (advice.explains or bool(advice.similar and advice.purposes))
        request = BeatRequest(
            tool=tool,
            question=text,
            facts=facts,
            demonstrate=demonstrate,
            why=await self._compare(facts, epoch, asked=advice is not None)
            if suggesting and not told
            else None,
            advice=advice,
        )
        script = await self._write(request, epoch)
        if script is None:
            return
        if demonstrate:
            self._push_checkpoint(text)
        await self._demonstrate(script, facts, HandPlacement.NOT_MOVED)

    async def _explain_mistake(self, text: str, epoch: int) -> None:
        """탐색 중이면 방금 보여 준 수를, 아니면 본선의 마지막 수를 설명한다."""
        placement = HandPlacement.ON_BOARD
        if self.exploring_depth and self._shown is not None:
            self._fsm.fire(Trigger.ASK)
            request = BeatRequest(
                tool=CoachTool.EXPLAIN_MISTAKE,
                question=text,
                facts=self._shown,
                placement=placement,
                demonstrate=False,
                why=await self._compare(self._shown, epoch),
            )
            script = await self._write(request, epoch)
            if script is not None:
                await self._play(script)
            return
        if self.exploring_depth and self._hand is not None:
            await self._what_if(self._hand.move.uci, text, epoch, from_hand=True)
            return
        played = self._last_game_move()
        if played is None:
            await self._explain(
                RouterDecision(
                    tool=CoachTool.EXPLAIN_POSITION,
                    layer=Layer.DIAGNOSIS,
                    source=DecisionSource.RULE,
                    reason="둔 수가 없어 형세를 설명",
                ),
                text,
                epoch,
            )
            return
        fen_before, uci = played
        demonstrate = self._mode is SessionMode.REVIEW and not self.exploring_depth
        self._fsm.fire(Trigger.ASK)
        facts = await self._extract(fen_before, uci, epoch)
        if facts is None:
            return
        request = BeatRequest(
            tool=CoachTool.EXPLAIN_MISTAKE,
            question=text,
            facts=facts,
            placement=placement,
            demonstrate=demonstrate,
            why=await self._compare(facts, epoch),
        )
        script = await self._write(request, epoch)
        if script is None:
            return
        if demonstrate:
            self._push_checkpoint(text)
        await self._demonstrate(script, facts, placement)

    async def _explain_move(self, text: str, epoch: int) -> None:
        """방금 말한 수가 왜 좋은지, 없으면 본선의 마지막 수가 왜 좋은지 설명한다.

        기물은 움직이지 않는다. 시연해 둔 판 위에서 LED로 가리키는 편이 되돌리는 것보다 빠르다.
        """
        told = self._live_told()
        played = self._last_game_move()
        if told is None and (played is None or self.exploring_depth):
            # 가리키는 수를 모른다. 지금 둘 수를 추천하면서 그 까닭을 말한다
            await self._suggest(text, epoch)
            return
        self._fsm.fire(Trigger.ASK)
        if told is None:
            assert played is not None
            facts = await self._extract(*played, epoch)
            if not isinstance(facts, AnalysisFactBundle):
                return
            told = _ToldMove(facts, (facts.move,), self.fen)
        advice = await self._advise(told.facts, epoch, asked=True)
        why = await self._compare(told.facts, epoch, asked=True)
        request = BeatRequest(
            tool=CoachTool.EXPLAIN_MOVE,
            question=text,
            facts=told.facts,
            why=why,
            advice=advice,
            shown=told.shown,
            demonstrate=self._mode is SessionMode.REVIEW or self.exploring_depth > 0,
        )
        script = await self._write(request, epoch)
        if script is None:
            return
        self._context = None  # 이제 '왜?'는 형세가 아니라 이 수를 묻는 말이다
        found = concerns(why, told.shown) if why is not None else []
        concept = next((concept_of(r.factor) for r in found if r.factor is not None), None)
        concept = concept or concept_of_purpose(advice)
        self._told = replace(told, fen=self.fen, concept=concept)
        self._last_tool = self.fen, CoachTool.EXPLAIN_MOVE
        report = await self._play(script)
        if report is not None and report.outcome is RunOutcome.COMPLETED:
            await self._light(script.beats[-1].highlight)

    async def _recommend(self) -> UciMove | None:
        """THINKING 상태에서 권할 수를 고른다. 고르지 못하면 None이고, 그때는 엔진의 최선수를 쓴다."""
        if self._advisor is None:
            return None
        try:
            return await self._advisor.recommend(self.fen)
        except (EngineError, ValueError):
            logger.exception("권할 수를 고르지 못했습니다: %s", self.fen)
            return None
        except BaseException:
            self._stop_thinking()
            raise

    async def _advise(
        self, facts: MoveAnalysis | None, epoch: int, *, asked: bool = False
    ) -> MoveAdvice | None:
        """THINKING 상태에서 이 수가 꼭 필요한지, 무엇을 막는지 본다. 나쁜 수에는 묻지 않는다."""
        if self._advisor is None or epoch != self._epoch:
            return None
        if not isinstance(facts, AnalysisFactBundle) or facts.game_end is not None:
            return None
        if facts.grade in BAD_GRADES:
            return None
        if not asked and (facts.mate_in is not None or facts.material_delta_cp >= 100):
            return None  # 수순만 보아도 까닭이 분명하다
        advice = self._advice
        if advice is not None and (advice.fen, advice.move) == (facts.fen_before, facts.move):
            return advice
        if self._preparer and (ready := self._preparer.advice(facts.fen_before, facts.move)):
            return ready
        started = time.perf_counter()
        try:
            advice = await self._advisor.examine(facts)
        except (EngineError, ValueError):
            logger.exception("수의 근거를 찾지 못했습니다: %s", facts.move)
            return None
        except BaseException:
            self._stop_thinking()
            raise
        self._advice = advice
        self.bus.publish(MoveAdvised(advice=advice, elapsed_ms=_ms_since(started)))
        return advice

    async def _compare(
        self, facts: MoveAnalysis | None, epoch: int, *, asked: bool = False
    ) -> MoveReasons | None:
        """THINKING 상태에서 이 수를 다른 수와 견준다. 나쁜 수면 최선의 수와 견준다.

        수순만 보아도 까닭이 분명하면(메이트, 기물) 견주지 않는다. 견주지 못해도 답은 할 수 있으므로
        실패하면 None이다.
        """
        if self._reasoner is None or epoch != self._epoch:
            return None
        if not isinstance(facts, AnalysisFactBundle) or facts.game_end is not None:
            return None
        bad = facts.grade in BAD_GRADES
        good = asked or facts.grade is MoveGrade.BEST
        if facts.mate_in is not None or not (bad or good):
            return None
        gain = facts.material_delta_cp
        if (gain <= -100 if bad else gain >= 100 and not asked):
            return None
        against = facts.best_moves[0].move if bad else None
        why = self._why
        if why is not None and (why.fen, why.move) == (facts.fen_before, facts.move):
            return why
        if against is None and self._preparer is not None:
            if ready := self._preparer.reasons(facts.fen_before, facts.move):
                return ready
        started = time.perf_counter()
        try:
            why = await self._reasoner.explain(facts.fen_before, facts.move, against)
        except (EngineError, ValueError):
            logger.exception("두 수를 견주지 못했습니다: %s", facts.move)
            return None
        except BaseException:
            self._stop_thinking()
            raise
        self._why = why
        self.bus.publish(MovesCompared(why=why, elapsed_ms=_ms_since(started)))
        return why

    def _live_told(self) -> _ToldMove | None:
        """판이 그 수를 말했을 때 그대로거나, 그 수를 두기 전으로 되돌아왔을 때만 돌려준다."""
        told = self._told
        if told is None or self.fen == told.fen:
            return told
        return replace(told, shown=()) if self.fen == told.facts.fen_before else None

    def _shown_fen(self, told: _ToldMove | None) -> str | None:
        """한 단계 되돌리면 그 수를 두기 전 국면으로 갈 수 있을 때, 그 국면."""
        stack = self._fsm.rollback
        if told is None or not len(stack) or stack.peek().fen != told.facts.fen_before:
            return None
        return told.facts.fen_before

    # --- 1층: 미리 준비한 복기 ---

    def _reviewing(self) -> GameMistake | None:
        """실수 장면이나 거기서 뻗은 탐색을 보고 있으면 그 실수."""
        found = self._review
        if found is None or self._preparer is None or found not in self._preparer.mistakes:
            return None
        return found if self._main_ply() == found.ply else None

    def _review_cue(self) -> ReviewCue | None:
        if self._preparer is None:
            return None
        active = self._reviewing()
        return ReviewCue(
            # 아직 찾는 중이면 있을 수도 있다고 본다
            total=len(self._preparer.mistakes) or int(self._preparer.searching),
            active=active is not None,
            theirs=active.theirs if active is not None else None,
            mine=active.mine if active is not None else None,
            last=self._review_part if active is not None else None,
        )

    async def _tell_review(self, asked: ReviewStep | ReviewPart, text: str, epoch: int) -> None:
        """실수 장면으로 가서 네 칸을 차례로, 또는 물어본 한 칸만 시연한다."""
        assert self._preparer is not None
        if self._mode is not SessionMode.REVIEW:
            await self._switch_mode(SessionMode.REVIEW)
        step = asked if isinstance(asked, ReviewStep) else None
        whole = step is not None
        if whole and self._preparer.searching:
            self._notify(NoticeLevel.INFO, "대국을 훑어 실수를 찾고 있어요.")
            self._preparer.release()
            await self._interruptible(self._preparer.search())
            if epoch != self._epoch:
                return
        mistakes = self._preparer.mistakes
        current = self._reviewing()
        if not mistakes:
            self._notify(NoticeLevel.INFO, "이 대국에서는 큰 실수를 찾지 못해 형세를 설명해요.")
            await self._explain(
                RouterDecision(
                    tool=CoachTool.EXPLAIN_POSITION,
                    layer=Layer.DIAGNOSIS,
                    source=DecisionSource.RULE,
                    reason="복기할 실수가 없어 형세를 설명",
                ),
                text,
                epoch,
            )
            return
        index = mistakes.index(current) if current is not None else 0
        if current is not None and step is not None:
            index += {ReviewStep.NEXT: 1, ReviewStep.PREVIOUS: -1}.get(step, 0)
        if not 0 <= index < len(mistakes):
            last = index > 0
            line = "마지막 실수까지 모두 봤어요. 수고하셨어요." if last else "이 장면이 첫 번째 실수예요."
            await self._perform(Scene((Beat(speak=line),)), CoachTool.REVIEW, text)
            return
        mistake = mistakes[index]
        prepared = await self._interruptible(self._preparer.review(mistake))
        if prepared is None or epoch != self._epoch or not await self._go_to(mistake.ply):
            return
        if mistake != self._review:
            self._review, self._review_part = mistake, None
        parts = PARTS if whole else (ReviewPart(asked),)
        if parts == (ReviewPart.IDEA,) and prepared.cell(ReviewPart.IDEA) is None and self._tutor:
            await self._ask_tutor(text, epoch)
            return
        if whole:
            if not await self._perform(
                opening(prepared, index + 1, len(mistakes)), CoachTool.REVIEW, text
            ):
                return
        for part, scene in review_scenes(prepared, parts):
            if epoch != self._epoch:
                return
            self._review_part = part
            if not await self._perform(scene, CoachTool.REVIEW, text, back_to=mistake.ply):
                return
        if whole and epoch == self._epoch:
            await self._perform(closing(prepared), CoachTool.REVIEW, text)
        if epoch == self._epoch and self.state is SessionState.READY:
            # 이어지는 '왜 꼭 이 수야?', '다른 수는 안 돼?'는 추천 수를 묻는 말이다
            self._context = None
            self._told = _ToldMove(prepared.best, (), self.fen)
            self._last_tool = self.fen, CoachTool.SUGGEST_BEST

    async def _perform(
        self, scene: Scene, tool: CoachTool, label: str, back_to: int | None = None
    ) -> bool:
        """장면 하나를 재생한다. 기물을 움직였으면 back_to(없으면 시작한 국면)로 조용히 되돌린다.

        끊기거나 고장 나면 False."""
        begun = self._board.ply
        self._fsm.fire(Trigger.ASK)
        if any(beat.board_action is not None for beat in scene.beats):
            self._push_checkpoint(label)
            if scene.passes:
                self._board.pass_turn()
        script = CoachScript(beats=scene.beats, tool=tool)
        self.bus.publish(ScriptPrepared(script=script, elapsed_ms=0))
        report = await self._play(script)
        if report is None or report.outcome is not RunOutcome.COMPLETED:
            return False
        target = back_to if back_to is not None else begun
        if scene.stay or self._board.ply == target:
            return True
        return await self._rollback_to(target, "")

    def _main_ply(self) -> int:
        return self._anchor.ply if self._anchor is not None else self._board.ply

    def _game_line(self) -> tuple[str, tuple[UciMove, ...]]:
        """대국을 시작한 국면과 본선의 모든 수. 지난 장면을 보고 있어도 대국 전체를 돌려준다."""
        board = self._board.board()
        played = tuple(move.uci() for move in board.move_stack[: self._main_ply()])
        return board.root().fen(), self._game if self._game is not None else played

    async def _go_to(self, ply: int) -> bool:
        """본선의 ply번째 국면으로 기물을 옮긴다. 대국의 나머지 수는 기억해 둔다."""
        main = self._main_ply()
        if self._board.ply != main and not await self._rollback_to(main, ""):
            return False
        _, line = self._game_line()
        if ply < main:
            self._game = line
            await self._rollback_to(ply, "그 장면으로 돌아갈게요.")
        elif ply > main:
            self._fsm.fire(Trigger.ASK)
            action = LineAction(uci=line[main], then=line[main + 1 : ply])
            await self._play(BeatScript(beats=(Beat(board_action=action),)))
        if self._board.ply == len(line):
            self._game = None
        return self.state is SessionState.READY and self._board.ply == ply

    async def _interruptible(self, work: Coroutine[Any, Any, T]) -> T | None:
        """새 말이나 손 이동이 오면 바로 그만두고 None을 돌려준다."""
        task = asyncio.create_task(work)
        self._waiting = task
        try:
            return await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            return None
        finally:
            task.cancel()
            self._waiting = None

    def _stop_waiting(self) -> None:
        if self._waiting is not None:
            self._waiting.cancel()

    # --- 2층: 프론티어 모델 ---

    async def _ask_tutor(self, text: str, epoch: int) -> None:
        """모델의 답을 판에서 재생한다. 답하지 못하면 1층이 아는 만큼 답한다."""
        assert self._tutor is not None
        started = time.perf_counter()
        self._fsm.fire(Trigger.ASK)
        scene = self._tutor_scene(text)
        # 기다리는 동안 무엇을 두고 생각하는지 판에서 먼저 짚어 준다
        lit = scene.looking_at
        await self._light(Highlight(squares=lit) if lit else None)
        answer: TutorAnswer | None = None
        problem: TutorError | None = None
        try:
            answer = await self._interruptible(self._tutor.answer(text, scene, self.bus.publish))
        except TutorError as exc:
            problem = exc
        except Exception as exc:  # 모델 쪽의 어떤 문제로도 판이 생각 중에 멈추면 안 된다
            logger.exception("2층이 답하지 못했습니다")
            problem = TutorError(f"2층에 문제가 생겼습니다({type(exc).__name__}).")
        finally:
            self._stop_thinking()
        await self._light(None)
        if epoch != self._epoch or self.state is not SessionState.READY:
            return
        if problem is not None:
            self.bus.publish(
                TutorFailed(
                    model=self._tutor.name, reason=str(problem), elapsed_ms=_ms_since(started)
                )
            )
            self._notify(NoticeLevel.WARNING, f"{problem} 체스판이 아는 만큼 답할게요.")
            decision = await self._route(text, tutor=False)
            if decision.tool not in (CoachTool.IGNORE, CoachTool.OUT_OF_SCOPE):
                await self._dispatch(decision, text, epoch)
            return
        if answer is None:
            return
        scenes = _scenes_of(answer.steps)
        for number, steps in enumerate(scenes, start=1):
            if epoch != self._epoch:
                return
            if steps[0].start is Start.SCENE and self.exploring_depth:
                if not await self._rollback_to(self._main_ply(), ""):
                    return
            # 마지막 장면은 판에 남겨 둔다. 그 국면에서 이어 묻거나 '알겠어'로 되돌린다
            if not await self._perform(
                self._told_scene(steps, last=number == len(scenes)), CoachTool.ASK_TUTOR, text
            ):
                break
        self._heard.clear()  # 여기까지는 모델도 알고 있다
        self._context, self._told, self._shown = None, None, None
        self._last_tool = self.fen, CoachTool.ASK_TUTOR

    def _told_scene(self, steps: Sequence[ShownStep], *, last: bool) -> Scene:
        board = self._board.board()
        user = chess.WHITE if self.user_side is Side.WHITE else chess.BLACK
        passes = steps[0].pass_first
        if passes:
            board.push(chess.Move.null())
        beats: list[Beat] = []
        for step in steps:
            lit = Highlight(squares=step.squares) if step.squares else None
            beats += beats_of(step.say, board, step.moves, user=user, focus=lit)
            for uci in step.moves:
                board.push_uci(uci)
        moved = any(step.moves for step in steps)
        return Scene(tuple(beats), passes=passes and moved, stay=last)

    def _tutor_scene(self, text: str) -> TutorScene:
        mistake = self._reviewing()
        base = self.anchor_fen or self.fen
        notes: list[str] = []
        known: list[KnownLine] = []
        ready = mistake is not None and self._preparer is not None and self._preparer.is_ready(mistake)
        if mistake is not None and ready and self._preparer is not None:
            prepared = self._preparer.peek(mistake)
            notes, known = _what_is_known(prepared)
        if self._heard[:-1]:
            notes.append("방금까지 오간 말:\n" + "\n".join(self._heard[-13:-1]))
        return TutorScene(
            now=self.fen,
            user=self.user_side,
            scene=base,
            notes=tuple(notes),
            known=tuple(known),
            looking_at=self._looking_at(text),
        )

    def _looking_at(self, text: str) -> tuple[Square, ...]:
        squares = sorted(squares_in(text))
        mistake = self._reviewing()
        if not squares and mistake is not None and self.fen == mistake.fen:
            squares = [mistake.theirs[2:4], mistake.mine[:2]]
        return tuple(dict.fromkeys(squares))

    # --- 형세 설명(레이어 0~3) ---

    async def _explain(self, decision: RouterDecision, text: str, epoch: int) -> None:
        """진단 → 측정 → 가치 → 결과 가운데 물어본 레이어로 답하고, 그 문맥을 기억한다."""
        context = self._live_context()
        if context is not None and self.fen != context.fen:  # 위협 수순을 시연해 둔 판이다
            named = (context.active_concept_id, decision.concept_id, decision.piece, decision.file)
            untold = decision.layer is not Layer.DIAGNOSIS and named == (None, None, None, None)
            if untold or (decision.layer is Layer.CONSEQUENCE and decision.more):
                # 수순만으로 설명한 국면이라 더 파고들 근거가 없으면, 같은 시연을 되풀이하지 않고 잇는다
                await self._continue_line(text, epoch)
                return
            if decision.layer is Layer.DIAGNOSIS and not decision.more:
                context = None  # 눈앞에 보이는 판의 형세를 새로 묻는 말이다
            elif not await self._return_to_context():
                return
        self._fsm.fire(Trigger.ASK)
        if (idea := self._idea_only(decision)) is not None:
            await self._tell(idea, None, decision, text, epoch)
            return
        diagnosed = await self._diagnose(epoch)
        if diagnosed is not None:
            facts, found = diagnosed
            subject = choose_subject(found, context, decision, self.user_side)
            await self._tell(subject, (facts, found), decision, text, epoch)

    def _idea_only(self, decision: RouterDecision) -> Subject | None:
        """끝난 게임에서도 개념은 물어볼 수 있다. 엔진 없이 판의 모양만 보고 답한다."""
        concept = decision.concept_id
        if concept is None or decision.layer not in (Layer.MEASURE, Layer.VALUE):
            return None
        board = self._board.board()
        if any(board.legal_moves):
            return None
        return Subject(decision.layer, concept, static_evidence(board, concept))

    async def _tell(
        self,
        subject: Subject,
        diagnosed: tuple[AnalysisFactBundle, PositionDiagnosis] | None,
        decision: RouterDecision,
        text: str,
        epoch: int,
    ) -> None:
        facts, found = diagnosed if diagnosed is not None else (None, None)
        plan = subject.plan
        demonstrate = plan is not None and (
            self._mode is SessionMode.REVIEW or self.exploring_depth > 0
        )
        request = BeatRequest(
            tool=decision.tool,
            question=text,
            facts=facts,
            fen=self.fen,
            diagnosis=found,
            layer=subject.layer,
            concept=subject.concept,
            evidence=subject.evidence,
            plan=plan,
            told=subject.told,
            said=self._said(),
            more=decision.more,
            challenge=decision.challenge,
            demonstrate=demonstrate,
        )
        script = await self._write(request, epoch)
        if script is None:
            return
        self._remember(subject, found, decision, text, script)
        if plan is None or not demonstrate:
            report = await self._play(script)
            if report is not None and report.outcome is RunOutcome.COMPLETED:
                # 말이 끝나도 근거의 LED는 남겨 둔다. 초보자가 판을 보며 생각할 시간이 필요하다.
                await self._light(script.beats[-1].highlight)
            return
        before = self._board.ply
        self._push_checkpoint(text)
        if plan.assumes_pass:
            self._board.pass_turn()
            before += 1
        await self._play(script)
        self._demo_fen = self.fen
        if self.exploring_depth:  # 끊겼으면 남은 수순부터 이어서 보여 줄 수 있다
            self._shown = None
            self._line = plan.demo_moves_uci[self._board.ply - before :]
            self._line_fen = self.fen

    def _said(self) -> tuple[SpokenLine, ...]:
        """이 국면을 설명하며 이미 한 말. 판이 바뀌었으면 비어 있다."""
        context = self._context
        return context.said if context is not None and context.fen == self.fen else ()

    async def _light(self, highlight: Highlight | None) -> None:
        self._lit = highlight is not None
        try:
            await self._guard(self._hardware.set_highlight(highlight))
        except Exception:  # LED는 안내일 뿐이라 실패해도 진행한다
            logger.exception("LED 갱신 실패")

    def _remember(
        self,
        subject: Subject,
        found: PositionDiagnosis | None,
        decision: RouterDecision,
        text: str,
        script: CoachScript,
    ) -> None:
        told, said = subject.told, self._said()
        if subject.layer is Layer.DIAGNOSIS and found is not None:
            told = told + 1 if decision.more else told_at_once(found, text)
        # 진단하면서 수순까지 보여 줬으면 이미 결과 레이어까지 내려간 것이다.
        layer = subject.layer if subject.plan is None else Layer.CONSEQUENCE
        said += tuple(
            SpokenLine(layer=subject.layer, text=beat.speak)
            for beat in script.beats
            if beat.board_action is None
        )
        self._context = ExplanationContext(
            fen=self.fen,
            current_layer=layer,
            active_concept_id=subject.concept,
            active_evidence=subject.evidence,
            told=told,
            said=tuple(dict.fromkeys(said)),
        )
        self._context_ply, self._demo_fen = self._board.ply, None
        self.bus.publish(
            LayerExplained(
                question=text,
                current_layer=layer,
                active_concept_id=subject.concept,
                active_evidence=subject.evidence,
                severity=found.severity if found is not None else None,
                symbol=found.symbol if found is not None else None,
                diagnosis_kind=found.kind if found is not None else None,
            )
        )

    async def _diagnose(
        self, epoch: int
    ) -> tuple[AnalysisFactBundle, PositionDiagnosis] | None:
        """THINKING 상태에서 현재 국면을 진단한다. 같은 국면이면 다시 계산하지 않는다."""
        if self._diagnosis is not None and self._diagnosis[1].fen == self.fen:
            return self._diagnosis
        facts = await self._extract(self.fen, None, epoch)
        if not isinstance(facts, AnalysisFactBundle):
            return None
        started = time.perf_counter()
        try:
            found = await self._evidence.diagnose(facts)
        except EngineError as exc:
            logger.exception("형세의 근거를 구하지 못했습니다")
            self._stop_thinking()
            self._notify(NoticeLevel.ERROR, f"형세의 근거를 구하지 못했습니다: {exc}")
            return None
        except BaseException:
            self._stop_thinking()
            raise
        self._diagnosis = facts, found
        self.bus.publish(DiagnosisReady(diagnosis=found, elapsed_ms=_ms_since(started)))
        return self._diagnosis

    def _live_context(self) -> ExplanationContext | None:
        """판이 설명하던 국면이거나 그 수순을 시연한 뒤일 때만 꼬리 질문의 문맥이 된다."""
        context = self._context
        if context is None or self.fen not in (context.fen, self._demo_fen):
            return None
        return context

    async def _return_to_context(self) -> bool:
        """설명의 수순을 시연해 둔 상태면 설명하던 국면으로 되돌린다."""
        context = self._live_context()
        if context is None or self.fen == context.fen:
            return True
        return await self._rollback_to(self._context_ply)

    async def _ask_back(self, decision: RouterDecision, text: str, epoch: int) -> None:
        """수를 하나로 정하지 못했을 때 다시 물어본다."""
        if decision.tool is CoachTool.COMMIT_MOVE:
            self._notify(NoticeLevel.INFO, "확정할 수가 없습니다. 둘 수를 좌표로 말해 주세요.")
            return
        await self._answer(
            BeatRequest(
                tool=decision.tool,
                question=text,
                fen=self.fen,
                candidates=decision.candidates,
            ),
            epoch,
        )

    async def _propose_move(self, decision: RouterDecision, text: str, epoch: int) -> None:
        """대국 중 좌표만 말하면 두지 않고 LED로 보여 준 뒤 확정을 기다린다."""
        if decision.uci is None:
            await self._ask_back(decision, text, epoch)
        elif not self._is_legal(decision.uci):
            await self._what_if(decision.uci, text, epoch)
        else:
            self._pending = decision.uci
            await self._answer(
                BeatRequest(
                    tool=CoachTool.BARE_MOVE, question=text, fen=self.fen, move=decision.uci
                ),
                epoch,
            )

    async def _commit_move(self, decision: RouterDecision, text: str, epoch: int) -> None:
        """대국의 본선에 수를 둔다. 탐색 중이었다면 먼저 원래 국면으로 돌아간다."""
        if decision.from_hand and not self.exploring_depth and not self._board.displaced:
            self._notify(NoticeLevel.INFO, "손으로 둔 수가 이미 반영되어 있습니다.")
            return
        if self.exploring_depth or self._board.displaced:
            if not await self._rollback(RollbackScope.ANCHOR):
                return
            if decision.uci is not None:  # 본선 국면에서 수를 다시 읽는다
                decision = await self._route(text)
        uci = decision.uci if not decision.from_hand else None
        uci = uci or self._pending
        if uci is None:
            await self._ask_back(decision, text, epoch)
            return
        if not self._is_legal(uci):
            self._pending = None
            await self._what_if(uci, text, epoch)
            return
        self._pending = None
        await self._answer(
            BeatRequest(tool=CoachTool.COMMIT_MOVE, question=text, fen=self.fen, move=uci),
            epoch,
        )

    # --- 분석과 재생 ---

    async def _extract(self, fen: str, uci: UciMove | None, epoch: int) -> MoveAnalysis | None:
        """THINKING 상태에서 팩트를 구한다. uci가 없으면 엔진의 최선수를 분석한다.

        이미 끝난 국면이거나 오류가 나면 알아서 마무리하고 None을 돌려준다.
        """
        started = time.perf_counter()
        depth = self._config.analysis_depth
        try:
            if uci is None:
                lines = (await self._engine.analyze_position(fen, 1, depth=depth)).lines
                if not lines:
                    self._stop_thinking()
                    await self._answer(
                        BeatRequest(tool=CoachTool.EXPLAIN_POSITION, fen=fen), epoch
                    )
                    return None
                uci = lines[0].move
            facts = await self._extractor.extract(fen, uci, depth=depth)
        except (EngineError, ValueError) as exc:
            logger.exception("분석 실패: %s %s", fen, uci)
            self._stop_thinking()
            self._notify(NoticeLevel.ERROR, f"분석하지 못했습니다: {exc}")
            return None
        except BaseException:
            self._stop_thinking()
            raise
        self.bus.publish(FactsExtracted(facts=facts, elapsed_ms=_ms_since(started)))
        return facts

    async def _write(self, request: BeatRequest, epoch: int) -> CoachScript | None:
        """THINKING 상태에서 해설을 만든다. 그사이 새 입력이 왔으면 버리고 None."""
        started = time.perf_counter()
        try:
            script = await self._generator.generate(request)
        except BaseException:
            self._stop_thinking()
            raise
        if epoch != self._epoch:
            self._stop_thinking()
            return None
        self.bus.publish(ScriptPrepared(script=script, elapsed_ms=_ms_since(started)))
        return script

    async def _answer(self, request: BeatRequest, epoch: int) -> None:
        """분석 없이 답할 수 있는 요청을 처리한다."""
        self._fsm.fire(Trigger.ASK)
        script = await self._write(request, epoch)
        if script is not None:
            await self._play(script)

    async def _demonstrate(
        self, script: CoachScript, facts: MoveAnalysis, placement: HandPlacement
    ) -> None:
        """재생한 뒤 남은 수순을 기억해 '그다음은?'에 이어서 답할 수 있게 한다."""
        before = self._board.ply
        await self._play(script)
        if not isinstance(facts, AnalysisFactBundle):
            return
        self._context = None  # 이제 '왜?'는 형세가 아니라 이 수를 묻는 말이다
        if script.tool is not None:
            self._last_tool = self.fen, script.tool
        played = self._board.ply - before + (1 if placement is HandPlacement.ON_BOARD else 0)
        line = (facts.move, *facts.refutation_pv)
        self._told = _ToldMove(facts, line[:played], self.fen)
        if self.exploring_depth:
            self._shown = facts
            self._line = line[played:]
            self._line_fen = self.fen

    async def _play(self, script: BeatScript, *, rolling_back: bool = False) -> RunReport | None:
        self._tracker.reset()
        if self._preparer is not None:
            self._preparer.release()  # 말하고 움직이는 동안은 미리 계산해도 된다
        if said := " ".join(beat.speak for beat in script.beats if beat.speak and not rolling_back):
            self._heard.append(f"코치: {said}")
        self._fsm.fire(Trigger.ROLLBACK if rolling_back else Trigger.SCRIPT_READY)
        before = self._board.ply
        try:
            report = await self._runner.run(script)
        except InvalidScriptError as exc:
            # 생각하는 동안 사람이 기물을 옮기면 계획이 낡을 수 있다. 움직이기 전이라 안전하다.
            logger.warning("실행할 수 없는 해설: %s", exc)
            self._fsm.fire(Trigger.FINISH)
            self._forget_empty_explorations()
            self._notify(NoticeLevel.WARNING, "판이 바뀌어 해설을 멈췄습니다. 다시 말해 주세요.")
            return None
        except BaseException:
            self._fsm.fire(Trigger.FINISH)
            raise
        if self._board.ply != before:
            self._hand = None  # 로봇이 판을 바꿨으므로 '방금 옮긴 수'가 아니다
        if report.outcome is RunOutcome.FAULTED:
            self._enter_fault(report, script)
            return report
        interrupted = report.outcome is RunOutcome.INTERRUPTED and not rolling_back
        self._fsm.fire(Trigger.INTERRUPT if interrupted else Trigger.FINISH)
        self._forget_empty_explorations()
        self._refresh_eval()
        return report

    # --- 탐색과 되돌리기 ---

    def _push_checkpoint(self, label: str) -> None:
        checkpoint = self._board.checkpoint(label)
        if self._anchor is None:
            self._anchor = checkpoint
        self._fsm.rollback.push(checkpoint)

    def _forget_empty_explorations(self) -> None:
        """이미 돌아왔거나 기물을 움직이지 않은 탐색의 체크포인트를 지운다."""
        self._board.drop_trailing_passes()
        stack = self._fsm.rollback
        while len(stack) and stack.peek().ply >= self._board.ply:
            stack.pop()
        if not len(stack):
            self._anchor = None
            self._shown = None
            self._line = ()

    async def _rollback(self, scope: RollbackScope) -> bool:
        """되돌릴 것이 없으면 아무 일도 하지 않고, 실제로 되돌렸을 때만 True를 돌려준다."""
        self._pending, pending = None, self._pending
        target = self._rollback_target(scope, had_pending=pending is not None)
        if scope is RollbackScope.START:
            self._game, self._review = None, None  # 대국을 처음부터 다시 둔다
        return await self._rollback_to(target)

    async def _rollback_to(self, target: int, speak: str = ROLLBACK_LINE) -> bool:
        count = self._board.ply - target
        if count <= 0:
            return False
        script = BeatScript(
            beats=(Beat(speak=speak, board_action=UndoAction(count=count)),)
        )
        await self._play(script, rolling_back=True)
        return self.state is SessionState.READY and self._board.ply == target

    def _rollback_target(self, scope: RollbackScope, *, had_pending: bool) -> int:
        ply = self._board.ply
        if scope is RollbackScope.START:
            return 0
        if self._board.displaced and scope is RollbackScope.STEP:
            return ply - 1
        if self._anchor is not None:
            stack = self._fsm.rollback
            return self._anchor.ply if scope is RollbackScope.ANCHOR else stack.peek().ply
        if self._board.displaced:
            return ply - 1
        # 대국 중 '취소'는 확정 대기 중인 수를 먼저 지우고, 없으면 마지막 수를 무른다.
        if scope is RollbackScope.STEP and self._mode is SessionMode.PLAY and not had_pending:
            return max(0, ply - 1)
        return ply

    async def _switch_mode(self, mode: SessionMode) -> None:
        if self.state is SessionState.FAULT:
            self._notify(NoticeLevel.WARNING, "고장 상태에서는 모드를 바꿀 수 없습니다.")
            return
        if mode is SessionMode.PLAY and (self.exploring_depth or self._board.displaced):
            if not await self._rollback(RollbackScope.ANCHOR):
                return
        if mode is SessionMode.PLAY and self._game is not None:
            self._notify(NoticeLevel.INFO, "대국을 멈춘 국면으로 기물을 옮길게요.")
            if not await self._go_to(len(self._game)):
                return
        self._pending = None
        if mode is not self._mode:
            self._mode = mode
            self.bus.publish(ModeChanged(mode=mode))

    # --- 손 이동 ---

    def _on_sensor(self, event: SensorEvent) -> None:
        # 로봇이 옮기는 기물도 센서를 건드린다. 고장 중의 변화는 복구할 때 한꺼번에 읽는다.
        if self._runner.busy or self._repairing or self.state is SessionState.FAULT:
            return
        detected = self._tracker.feed(event, self._board)
        if detected is not None:
            self._accept_hand_move(detected)

    def _accept_hand_move(self, detected: DetectedMove) -> None:
        self._epoch += 1  # 옛 국면을 두고 생각하던 답은 버린다
        self._stop_waiting()
        if self._lit:
            self._spawn(self._light(None))
        self._pending = None
        board, src, dst = self._board, detected.src, detected.dst
        if board.returns_displaced(src, dst):
            board.clear_displaced()
            self._hand = None
            self._forget_empty_explorations()
            return
        if board.displaced:
            # 두 기물이 어긋난 상태는 추적할 수 없다. 멈추고 RFID로 다시 읽는다.
            self._fault = "되돌리지 않은 기물이 있는데 다른 기물을 옮겼습니다"
            if self._fsm.can(Trigger.FAIL):
                self._fsm.fire(Trigger.FAIL)
            self._notify(NoticeLevel.ERROR, self._fault)
            return
        exploring = self._mode is SessionMode.REVIEW or self.exploring_depth > 0
        uci, assumed = detected.uci, False
        if not detected.legal and exploring:
            if passed := self._legal_after_pass(src, dst):
                uci, assumed = passed, True
        legal = detected.legal or assumed
        if exploring:
            self._push_checkpoint(uci)
        if assumed:
            board.pass_turn()
        fen_before = board.fen
        if legal:
            board.adopt(uci)
        else:
            board.displace(board.hand_transfers(src, dst))
        hand = HandMove(uci=uci, piece=detected.piece, legal=legal, at=self._clock())
        self._hand = _HandRecord(
            move=hand,
            fen_before=fen_before,
            placement=HandPlacement.ON_BOARD if legal else HandPlacement.DISPLACED,
            assumed_pass=assumed,
        )
        self.bus.publish(HandMoveDetected(move=hand))
        self._refresh_eval()
        if not legal and not exploring:
            self._spawn(self._reject_hand_move())

    async def _reject_hand_move(self) -> None:
        """대국 중 손으로 둔 불법 수는 묻지 않아도 이유를 설명하고 되돌린다."""
        epoch = self._epoch
        async with self._lock:
            record = self._hand
            if epoch != self._epoch or record is None or not self._board.displaced:
                return
            self._fsm.fire(Trigger.ASK)
            facts = await self._extract(record.fen_before, record.move.uci, epoch)
            if facts is None:
                return
            request = BeatRequest(
                tool=CoachTool.WHAT_IF_MOVE, facts=facts, placement=record.placement
            )
            script = await self._write(request, epoch)
            if script is not None:
                await self._play(script)

    def _passed_fen_for(self, uci: UciMove) -> str | None:
        """둘 차례가 아닌 쪽의 수라면, 한 수 쉰 것으로 가정한 국면을 돌려준다."""
        piece = self._board.board().piece_at(chess.parse_square(uci[:2]))
        if piece is None or piece.color == self._board.board().turn or not self._board.can_pass():
            return None
        passed = self._board.copy()
        passed.pass_turn()
        legal = chess.Move.from_uci(uci) in list(passed.board().legal_moves)
        return passed.fen if legal else None

    def _legal_after_pass(self, src: str, dst: str) -> UciMove | None:
        """상대가 한 수 쉬면 합법이 되고, 손으로 옮긴 결과도 그 수와 같으면 그 수."""
        if not self._board.can_pass():
            return None
        passed = self._board.copy()
        passed.pass_turn()
        uci = passed.legal_uci(src, dst)
        if uci is None or passed.hand_transfers(src, dst) != self._board.hand_transfers(src, dst):
            return None
        return uci

    # --- 고장 복구 ---

    async def recover_from_fault(self) -> RecoveryReport:
        """안전 정지 → RFID 전체 스캔 → 논리 보드와 실제 판 맞추기.

        - 실제 판이 그대로거나 이동이 끝나 있었으면 논리 보드를 실제 판에 맞춘다.
        - 이동 도중에 멈췄으면 옮긴 기물만 되돌려 이동 전 국면으로 돌아간다.
        - 설명할 수 없는 차이가 있으면 움직이지 않고 어긋난 칸을 알린다. 사람이 고친 뒤
          다시 부르면 된다.
        """
        self.interrupt()
        async with self._lock:
            if self._fsm.can(Trigger.FAIL):
                self._fsm.fire(Trigger.FAIL)  # 고장이 아니어도 판을 다시 확인할 수 있다
            self._repairing = True
            try:
                report = await self._resynchronize()
            except Exception as exc:
                logger.exception("고장 복구 실패")
                report = self._recovery(
                    RecoveryStatus.HARDWARE_ERROR, f"하드웨어가 응답하지 않습니다: {exc}", 0
                )
            finally:
                self._repairing = False
            self._finish_recovery(report)
            return report

    async def _resynchronize(self) -> RecoveryReport:
        await self._guard(self._hardware.emergency_stop())
        await self._guard(self._hardware.home())  # RFID를 읽으려면 헤드가 움직여야 한다
        actual, unreadable = await self._scan()
        scanned = len(_ALL_LOCATIONS)
        if unreadable:
            squares = ", ".join(unreadable)
            return self._recovery(
                RecoveryStatus.MISMATCH,
                f"홀 센서와 RFID의 값이 다릅니다: {squares}",
                scanned,
                self._differences(self._board.placement(), actual),
            )
        if actual == self._board.placement():
            return self._recovery(
                RecoveryStatus.IN_SYNC, "실제 판과 논리 보드가 같습니다.", scanned
            )

        plan = self._interrupted_plan()
        if plan is None:
            return self._mismatch(actual, [self._board.placement()], scanned)
        if actual == plan.result.placement():
            self._board.commit(plan)
            return self._recovery(
                RecoveryStatus.COMMITTED, "이동이 끝나 있어 논리 보드에 반영했습니다.", scanned
            )
        stages = _stages(self._board.placement(), plan)
        for done in range(1, len(stages) - 1):
            if actual != stages[done]:
                continue
            undo = reverse_transfers(plan.command.transfers[:done])
            command = MotionCommand(transfers=undo)
            timeout = 20.0 * len(undo)
            ack = await asyncio.wait_for(self._hardware.execute(command), timeout)
            repaired, _ = await self._scan()
            if ack.status is not AckStatus.OK or repaired != stages[0]:
                await self._guard(self._hardware.emergency_stop())
                return self._mismatch(repaired, [stages[0]], scanned * 2)
            return self._recovery(
                RecoveryStatus.REPAIRED,
                f"중간에 멈춘 이동 {done}개를 되돌려 이동 전 국면으로 맞췄습니다.",
                scanned * 2,
            )
        return self._mismatch(actual, stages, scanned)

    async def _scan(self) -> tuple[dict[Location, PieceSymbol], list[Location]]:
        """64칸과 보관 슬롯 32곳의 RFID를 모두 읽고, 홀 센서와 어긋난 칸을 함께 돌려준다."""
        found: dict[Location, PieceSymbol] = {}
        for location in _ALL_LOCATIONS:
            piece = await self._guard(self._hardware.read_piece(location))
            if piece is not None:
                found[location] = piece
        occupancy = await self._guard(self._hardware.read_occupancy())
        seen = {location for location in found if location[0].islower()}
        return found, sorted(occupancy ^ seen)

    async def _guard(self, call: Awaitable[T]) -> T:
        return await asyncio.wait_for(call, self._config.io_timeout_s)

    def _interrupted_plan(self) -> MotionPlan | None:
        if self._failed_action is None:
            return None
        try:
            return self._board.plan(self._failed_action)
        except MotionPlanningError:
            return None

    def _mismatch(
        self,
        actual: Mapping[Location, PieceSymbol],
        candidates: list[dict[Location, PieceSymbol]],
        scanned: int,
    ) -> RecoveryReport:
        """가장 가까운 상태와 비교해 사람이 고칠 칸을 가장 적게 알려 준다."""
        differences = min(
            (self._differences(expected, actual) for expected in candidates), key=len
        )
        listed = ", ".join(d.location for d in differences[:6])
        return self._recovery(
            RecoveryStatus.MISMATCH,
            f"실제 판이 기록과 다릅니다. {listed}을(를) 확인한 뒤 다시 복구하세요.",
            scanned,
            differences,
        )

    @staticmethod
    def _differences(
        expected: Mapping[Location, PieceSymbol], actual: Mapping[Location, PieceSymbol]
    ) -> tuple[LocationMismatch, ...]:
        return tuple(
            LocationMismatch(location=loc, expected=expected.get(loc), actual=actual.get(loc))
            for loc in _ALL_LOCATIONS
            if expected.get(loc) != actual.get(loc)
        )

    def _recovery(
        self,
        status: RecoveryStatus,
        detail: str,
        scanned: int,
        mismatches: tuple[LocationMismatch, ...] = (),
    ) -> RecoveryReport:
        return RecoveryReport(
            status=status,
            fault=self._fault,
            fen=self.fen,
            scanned_locations=scanned,
            mismatches=mismatches,
            detail=detail,
        )

    def _finish_recovery(self, report: RecoveryReport) -> None:
        if report.recovered:
            self._fault = None
            self._failed_action = None
            self._hand = None
            self._line = ()
            self._tracker.reset()
            self._fsm.fire(Trigger.RECOVER)
            self._forget_empty_explorations()
            self._refresh_eval()
        self.bus.publish(FaultRecovered(report=report))
        level = NoticeLevel.INFO if report.recovered else NoticeLevel.ERROR
        self._notify(level, report.detail)

    def _enter_fault(self, report: RunReport, script: BeatScript) -> None:
        self._fault = report.fault or "알 수 없는 고장"
        self._failed_action = script.beats[report.completed_beats].board_action
        self._fsm.fire(Trigger.FAIL)
        self._notify(NoticeLevel.ERROR, "로봇이 멈췄습니다. RFID 복구를 실행하세요.")

    # --- 내부 도우미 ---

    def _reset_position(self, fen: str, board: HandBoard | None = None) -> None:
        self._board = board if board is not None else HandBoard(fen)
        self._runner = BeatRunner(
            self._hardware, self._speech, self._board, self.bus, self._runner_config
        )
        self._tracker.reset()
        self._anchor = None
        self._hand = None
        self._pending = None
        self._line, self._line_fen = (), ""
        self._shown = None
        self._context, self._context_ply, self._demo_fen = None, 0, None
        self._last_tool = None
        self._told = None
        self._why = None
        self._advice = None
        self._diagnosis = None
        self._fault = None
        self._failed_action = None
        self._review, self._review_part = None, None
        self._game = None
        self._heard = []
        if self._tutor is not None:
            self._tutor.forget()

    def _stop_thinking(self) -> None:
        # 생각하는 동안 판이 어긋나 이미 FAULT로 넘어갔을 수 있다.
        if self.state is SessionState.THINKING:
            self._fsm.fire(Trigger.CANCEL)

    def _is_legal(self, uci: UciMove) -> bool:
        return chess.Move.from_uci(uci) in list(self._board.board().legal_moves)

    def _last_game_move(self) -> tuple[str, UciMove] | None:
        """본선의 마지막 수와 그 직전 국면. 탐색하며 둔 수는 빼고 찾는다."""
        board = self._board.board()
        keep = self._anchor.ply if self._anchor is not None else len(board.move_stack)
        while len(board.move_stack) > keep:
            board.pop()
        if not board.move_stack:
            return None
        move = board.pop()
        return board.fen(), move.uci()

    def _notify(self, level: NoticeLevel, text: str) -> None:
        self.bus.publish(Notice(level=level, text=text))

    def _spawn(self, work: Coroutine[None, None, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _refresh_eval(self) -> None:
        """평가 막대를 현재 국면에 맞춘다. 이미 계산 중이면 끝나는 대로 다시 확인한다."""
        if self._preparer is not None:
            self._preparer.watch(*self._game_line(), self.user_side)
        if self._eval_task is None or self._eval_task.done():
            self._eval_task = self._spawn(self._evaluate())

    async def _evaluate(self) -> None:
        while self._evaluation is None or self._evaluation.fen != self.fen:
            board = self._board.board()
            sign = 1 if board.turn == chess.WHITE else -1
            try:
                analysis = await self._engine.analyze_position(
                    board.fen(), 1, depth=self._config.eval_depth
                )
            except (EngineError, ValueError) as exc:
                self._notify(NoticeLevel.ERROR, f"평가하지 못했습니다: {exc}")
                return
            if analysis.lines:
                cp, mate = sign * analysis.lines[0].score_cp, analysis.lines[0].mate_in
                white_mate = sign * mate if mate is not None else None
            else:
                cp = -sign * MATE_SCORE_CP if board.is_checkmate() else 0
                white_mate = None
            self._evaluation = EvalUpdated(
                fen=board.fen(), white_cp=cp, white_mate_in=white_mate
            )
            self.bus.publish(self._evaluation)


def _scenes_of(steps: Sequence[ShownStep]) -> list[list[ShownStep]]:
    """앞 단계에서 이어 두는 단계끼리 묶는다."""
    found: list[list[ShownStep]] = []
    for step in steps:
        if step.start is Start.CONTINUE and found:
            found[-1].append(step)
        else:
            found.append([step])
    return found


def _what_is_known(prepared: PreparedReview) -> tuple[list[str], list[KnownLine]]:
    """1층이 준비한 복기를 2층에 넘길 글과, 엔진이 이미 본 수순."""
    mistake, best, mine = prepared.mistake, prepared.best, prepared.mine
    after = chess.Board(mistake.fen)
    idle = None if after.is_check() else chess.Board(mistake.fen)
    if idle is not None:
        idle.push(chess.Move.null())
    after.push_uci(mistake.mine)
    starts = {
        ReviewPart.IDEA: (idle.fen() if idle is not None else None, "scene에서 사용자가 한 수 쉰 뒤"),
        ReviewPart.MISTAKE: (after.fen(), f"scene에서 {mistake.mine}을 둔 뒤"),
        ReviewPart.ANSWER: (mistake.fen, "scene에서"),
        ReviewPart.GAIN: (mistake.fen, "scene에서"),
    }
    notes = [
        f"scene은 상대가 {mistake.theirs}을 둔 직후다. 대국에서 사용자는 여기서 {mistake.mine}을 두었고 이것이 실수였다.",
        f"추천 수는 {best.move}이다.",
    ]
    known = [
        KnownLine(mistake.fen, (best.move, *best.refutation_pv)),
        KnownLine(mistake.fen, (mine.move, *mine.refutation_pv)),
    ]
    for part, cell in prepared.review.cells.items():
        fen, where = starts[part]
        line = f" (수순: {where} {' '.join(cell.line)})" if cell.line else ""
        notes.append(f"체스판이 준비한 설명[{_PART_NAMES[part]}]: {cell.text}{line}")
        if fen is not None:
            known.append(KnownLine(fen, cell.line))
    return notes, known


_PART_NAMES = {
    ReviewPart.IDEA: "상대의 아이디어",
    ReviewPart.MISTAKE: "사용자의 수",
    ReviewPart.ANSWER: "추천 수의 대응",
    ReviewPart.GAIN: "얻는 것",
}


def _stages(
    before: dict[Location, PieceSymbol], plan: MotionPlan
) -> list[dict[Location, PieceSymbol]]:
    """이동을 하나씩 마칠 때마다의 배치. 첫 항목은 이동 전, 마지막은 이동 후다."""
    stages = [dict(before)]
    for transfer in plan.command.transfers:
        current = dict(stages[-1])
        current[transfer.dst] = current.pop(transfer.src)
        stages.append(current)
    return stages


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
