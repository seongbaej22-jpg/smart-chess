"""코치, 라우터, 웹 API 전용 스키마.

기존 app/core/schemas.py의 타입을 재사용하고, 여기서는 3단계에 새로 필요한 것만 정의한다.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from app.core.schemas import (
    BeatScript,
    Event,
    Location,
    MoveAnalysis,
    PieceSymbol,
    PositionalFact,
    Schema,
    SessionState,
    Side,
    Square,
    UciMove,
)

# 한 Beat의 말 길이. 기물 이동 한 번과 박자가 맞는 한 문장이다.
MIN_SPEAK_CHARS = 15
MAX_SPEAK_CHARS = 35


class SessionMode(StrEnum):
    PLAY = "PLAY"
    REVIEW = "REVIEW"


class Actor(StrEnum):
    ME = "me"
    OPPONENT = "opponent"


class CoachTool(StrEnum):
    IGNORE = "IGNORE"
    COMMIT_MOVE = "COMMIT_MOVE"
    BARE_MOVE = "BARE_MOVE"
    EXPLAIN_POSITION = "EXPLAIN_POSITION"
    EXPLAIN_MISTAKE = "EXPLAIN_MISTAKE"
    WHAT_IF_MOVE = "WHAT_IF_MOVE"
    SUGGEST_BEST = "SUGGEST_BEST"
    CONTINUE_LINE = "CONTINUE_LINE"
    ROLLBACK = "ROLLBACK"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class RollbackScope(StrEnum):
    ANCHOR = "anchor"  # 탐색을 시작한 원래 국면까지
    STEP = "step"  # 탐색 한 단계 또는 대국의 마지막 한 수
    START = "start"  # 판을 시작한 국면까지


# --- 라우터 ------------------------------------------------------------------


class HandMove(Schema):
    """홀 센서로 알아낸, 사람이 손으로 옮긴 수."""

    uci: UciMove
    piece: PieceSymbol
    legal: bool
    at: float  # 세션 시계(monotonic) 기준 초


class RouterInput(Schema):
    mode: SessionMode
    turn: Side  # current_board_fen에서 둘 차례인 쪽
    utterance_text: str
    recent_hand_move: HandMove | None = None  # 최근 5초 이내의 손 이동만 넣는다
    current_board_fen: str
    user_side: Side = Side.WHITE  # actor의 me/opponent를 정하는 기준


class DecisionSource(StrEnum):
    FILTER = "filter"  # 1차 규칙 필터. LLM을 부르지 않았다
    RULE = "rule"
    LLM = "llm"


class RouterDecision(Schema):
    tool: CoachTool
    actor: Actor | None = None
    uci: UciMove | None = None
    # 수가 하나로 정해지지 않을 때의 후보. 이때 uci는 비어 있다.
    candidates: tuple[UciMove, ...] = ()
    from_hand: bool = False  # uci를 손 이동에서 가져왔으면 True
    rollback_scope: RollbackScope | None = None
    target_mode: SessionMode | None = None
    source: DecisionSource
    reason: str


# --- 해설 --------------------------------------------------------------------


class ScriptSource(StrEnum):
    RULE = "rule"
    LLM = "llm"


class CoachScript(BeatScript):
    """BeatRunner가 그대로 실행하는 해설. 출처와 도구만 덧붙인다."""

    tool: CoachTool | None = None
    source: ScriptSource = ScriptSource.RULE


class HandPlacement(StrEnum):
    """해설을 시작할 때 분석한 수가 실제 판에 어떻게 놓여 있는지."""

    NOT_MOVED = "not_moved"  # 아직 두지 않았다. 로봇이 옮긴다
    ON_BOARD = "on_board"  # 이미 두어졌다
    DISPLACED = "displaced"  # 불법 수를 손으로 옮겨 놓아 되돌려야 한다


class BeatRequest(Schema):
    tool: CoachTool
    question: str = ""
    facts: MoveAnalysis | None = None
    position: PositionalFact | None = None  # 현재 국면. EXPLAIN_POSITION에서 쓴다
    # 엔진 분석 없이 답하는 도구(COMMIT_MOVE, BARE_MOVE, 끝난 국면 설명)가 쓴다
    fen: str | None = None
    move: UciMove | None = None
    candidates: tuple[UciMove, ...] = ()
    placement: HandPlacement = HandPlacement.NOT_MOVED
    # 둘 차례가 아닌 쪽의 수를 보려고 한 수 쉰 것으로 가정했으면 True
    assumed_pass: bool = False
    # False면 기물을 움직이지 않고 말과 LED로만 설명한다
    demonstrate: bool = True


# --- 관찰용 이벤트 -------------------------------------------------------------


class RouterDecided(Event):
    type: Literal["router_decided"] = "router_decided"
    utterance: str
    decision: RouterDecision
    elapsed_ms: float


class FactsExtracted(Event):
    type: Literal["facts_extracted"] = "facts_extracted"
    facts: MoveAnalysis
    elapsed_ms: float


class ScriptPrepared(Event):
    type: Literal["script_prepared"] = "script_prepared"
    script: CoachScript
    elapsed_ms: float


class HandMoveDetected(Event):
    type: Literal["hand_move_detected"] = "hand_move_detected"
    move: HandMove


class ModeChanged(Event):
    type: Literal["mode_changed"] = "mode_changed"
    mode: SessionMode


class EvalUpdated(Event):
    """평가 막대용 점수. 항상 백 관점이다."""

    type: Literal["eval_updated"] = "eval_updated"
    fen: str
    white_cp: int
    white_mate_in: int | None = None


class NoticeLevel(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Notice(Event):
    type: Literal["notice"] = "notice"
    level: NoticeLevel
    text: str


# --- 고장 복구 ----------------------------------------------------------------


class RecoveryStatus(StrEnum):
    IN_SYNC = "in_sync"  # 실제 판이 논리 보드와 같았다
    COMMITTED = "committed"  # 이동은 끝나 있어서 논리 보드를 실제 판에 맞췄다
    REPAIRED = "repaired"  # 중간에 멈춘 이동을 되돌려 실제 판을 논리 보드에 맞췄다
    MISMATCH = "mismatch"  # 스스로 맞출 수 없어 사람이 고쳐야 한다
    HARDWARE_ERROR = "hardware_error"  # 판을 읽거나 움직일 수 없다


class LocationMismatch(Schema):
    location: Location
    expected: PieceSymbol | None
    actual: PieceSymbol | None


class RecoveryReport(Schema):
    status: RecoveryStatus
    fault: str | None  # 복구를 시작하게 만든 고장 사유
    fen: str
    scanned_locations: int = Field(ge=0)
    mismatches: tuple[LocationMismatch, ...] = ()
    detail: str

    @property
    def recovered(self) -> bool:
        return self.status not in (
            RecoveryStatus.MISMATCH,
            RecoveryStatus.HARDWARE_ERROR,
        )


class FaultRecovered(Event):
    type: Literal["fault_recovery"] = "fault_recovery"
    report: RecoveryReport


# --- 웹 소켓 -----------------------------------------------------------------


class UtteranceMessage(Schema):
    type: Literal["utterance"]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class HandMoveMessage(Schema):
    type: Literal["hand_move"]
    src: Location
    dst: Location


class SetModeMessage(Schema):
    type: Literal["set_mode"]
    mode: SessionMode


class LoadSampleMessage(Schema):
    type: Literal["load_sample"]
    sample_id: str


class InterruptMessage(Schema):
    type: Literal["interrupt"]


class InjectFaultMessage(Schema):
    type: Literal["inject_fault"]


class RecoverMessage(Schema):
    type: Literal["recover"]


class TtsDoneMessage(Schema):
    type: Literal["TTS_DONE"]
    id: str
    ok: bool = True


ClientMessage = Annotated[
    UtteranceMessage
    | HandMoveMessage
    | SetModeMessage
    | LoadSampleMessage
    | InterruptMessage
    | InjectFaultMessage
    | RecoverMessage
    | TtsDoneMessage,
    Field(discriminator="type"),
]


class SamplePosition(Schema):
    id: str
    title: str
    description: str
    fen: str
    # 예시 실행 버튼이 손으로 옮길 수(없을 수 있음)와 이어서 물을 질문
    hand_move: tuple[Square, Square] | None
    question: str


class BoardSnapshot(Schema):
    """화면이 그려야 할 상태 전체. 바뀔 때마다 통째로 보낸다."""

    type: Literal["state"] = "state"
    fen: str
    placement: dict[Location, PieceSymbol]  # 실제(가상) 판에 놓인 기물
    mode: SessionMode
    session: SessionState
    user_side: Side
    exploring_depth: int = Field(ge=0)
    anchor_fen: str | None
    recent_hand_move: HandMove | None
    hand_move_age_s: float | None
    pending_move: UciMove | None
    last_move: UciMove | None
    fault: str | None
    evaluation: EvalUpdated | None
    coach: str  # 지금 쓰는 코치: 모델 이름 또는 '규칙 기반'
    sample_id: str | None
