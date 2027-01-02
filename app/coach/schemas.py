"""코치, 라우터, 웹 API 전용 스키마.

기존 app/core/schemas.py의 타입을 재사용하고, 여기서는 3단계에 새로 필요한 것만 정의한다.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Annotated, Literal

from pydantic import Field, StringConstraints

from app.analyzer.evidence import (
    ConceptId,
    DiagnosisKind,
    EvidenceItem,
    Layer3Plan,
    PositionDiagnosis,
)
from app.analyzer.move_advice import MoveAdvice
from app.analyzer.move_reasons import MoveReasons
from app.analyzer.proof import LedGroup
from app.analyzer.severity import Severity
from app.coach.review_cue import ReviewCue, ReviewPart, ReviewStep
from app.core.schemas import (
    Beat,
    BeatScript,
    Event,
    Highlight,
    Location,
    MoveAnalysis,
    PieceKind,
    PieceSymbol,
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
    EXPLAIN_MOVE = "EXPLAIN_MOVE"  # 방금 보여 준 수가 다른 수보다 왜 좋은지
    WHAT_IF_MOVE = "WHAT_IF_MOVE"
    SUGGEST_BEST = "SUGGEST_BEST"
    CONTINUE_LINE = "CONTINUE_LINE"
    EXPLAIN_LAYER = "EXPLAIN_LAYER"  # 형세의 근거나 개념을 레이어 1~3으로 파고드는 질문
    ROLLBACK = "ROLLBACK"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    REVIEW = "REVIEW"  # 실수 장면을 옮기거나, 미리 써 둔 복기의 한 칸을 말한다
    ASK_TUTOR = "ASK_TUTOR"  # 미리 준비할 수 없는 질문. 2층의 프론티어 모델이 답한다


class RollbackScope(StrEnum):
    ANCHOR = "anchor"  # 탐색을 시작한 원래 국면까지
    STEP = "step"  # 탐색 한 단계 또는 대국의 마지막 한 수
    START = "start"  # 판을 시작한 국면까지


class Layer(IntEnum):
    """설명의 깊이. '왜?'라고 되물을 때마다 하나씩 내려간다."""

    DIAGNOSIS = 0  # 누가 얼마나 유리한지와 큰 근거
    MEASURE = 1  # 판에서 셀 수 있는 수치와 LED
    VALUE = 2  # 그게 왜 중요한지
    CONSEQUENCE = 3  # 그대로 두면 벌어질 일을 판에서 시연


class LayeredHighlight(Highlight):
    """칸마다 뜻이 다른 여러 색 LED.

    BeatRunner와 하드웨어는 Highlight로 다룬다. 여러 색을 낼 수 있는 구현만 groups를 쓴다.
    """

    groups: tuple[LedGroup, ...]


class BeatRole(StrEnum):
    """형세 설명에서 그 Beat가 맡은 일. 결론 → 제약 → 돌파 위협 → 도피 차단 순서로 말한다."""

    DIAGNOSIS = "diagnosis"  # 유불리의 정도와, 어디에 누가 겹쳤는지
    PRESSURE = "pressure"  # 누가 무엇을 겨누는지
    CONSTRAINT = "constraint"  # 그래서 상대가 무엇을 못 하는지
    BREACH = "breach"  # 어떻게 무너지고 무엇을 잃는지
    ESCAPE = "escape"  # 왜 피하지도 못하는지


class BeatTag(Schema):
    """같은 말을 두 번 하지 않으려고 붙이는 이름표."""

    concept_id: ConceptId
    target_square: Square | None
    role: BeatRole


class CausalBeat(Beat):
    """이름표가 붙은 Beat. BeatRunner와 하드웨어는 Beat로 다룬다."""

    tag: BeatTag


class SpokenLine(Schema):
    """이 국면을 설명하며 이미 한 말."""

    layer: Layer
    text: str


class ExplanationContext(Schema):
    """방금 한 형세 설명. '왜?', '그게 왜 문제야?'가 가리키는 대상이다."""

    fen: str
    current_layer: Layer
    active_concept_id: ConceptId | None = None
    active_evidence: EvidenceItem | None = None
    told: int = 0  # 지금까지 말한 근거의 수. '다른 이유는?'에 이어서 답할 때 쓴다
    said: tuple[SpokenLine, ...] = ()  # 이 국면에서 이미 한 말. 더 깊은 레이어에서 되풀이하지 않는다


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
    last_tool: CoachTool | None = None  # 이 국면에서 방금 쓴 도구
    # 방금 보여 준 수와 그 직전 국면. 수를 시연해 판이 나아간 뒤에도 '왜 e4는 안 돼?'를 그 국면에서
    # 읽는다. 되돌리면 그 국면으로 갈 수 있을 때만 shown_fen이 있다
    shown_move: UciMove | None = None
    shown_fen: str | None = None
    move_concept: ConceptId | None = None  # 방금 그 수의 까닭으로 말한 개념
    # 이 국면에 대해 이어 가던 형세 설명. '왜?'가 무엇을 가리키는지 정한다
    context_layer: Layer | None = None
    context_concept: ConceptId | None = None
    review: ReviewCue | None = None  # 대국에서 찾은 실수와 지금 보고 있는 장면
    tutor: bool = False  # 2층에 물어볼 수 있으면 True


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
    from_shown: bool = False  # uci가 수를 시연하기 전 국면(shown_fen)의 수면 True
    rollback_scope: RollbackScope | None = None
    target_mode: SessionMode | None = None
    layer: Layer | None = None  # EXPLAIN_POSITION은 0, EXPLAIN_LAYER는 1~3
    concept_id: ConceptId | None = None  # 말로 콕 집은 개념. 없으면 직전 설명의 개념이다
    piece: PieceKind | None = None  # '내 비숍이 왜 못 움직여?'처럼 기물을 물은 질문
    square: Square | None = None
    file: str | None = Field(default=None, pattern=r"^[a-h]$")  # 'e파일이 왜 문제야?'의 e
    challenge: bool = False  # '괜찮은 거 아니야?'처럼 설명에 반문했으면 True
    more: bool = False  # 앞에서 말하지 않은 다른 근거를 물었으면 True
    review: ReviewStep | ReviewPart | None = None  # REVIEW 전용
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
    # 엔진 분석 없이 답하는 도구(COMMIT_MOVE, BARE_MOVE, 끝난 국면 설명)가 쓴다
    fen: str | None = None
    move: UciMove | None = None
    candidates: tuple[UciMove, ...] = ()
    # EXPLAIN_POSITION, EXPLAIN_LAYER가 쓰는 형세 설명 자료
    diagnosis: PositionDiagnosis | None = None
    layer: Layer = Layer.DIAGNOSIS
    concept: ConceptId | None = None
    evidence: EvidenceItem | None = None  # 지금 판에서 찾은 근거. 없으면 개념만 설명한다
    plan: Layer3Plan | None = None  # 레이어 3에서 시연할 수순
    told: int = 0
    said: tuple[SpokenLine, ...] = ()
    more: bool = False
    challenge: bool = False
    placement: HandPlacement = HandPlacement.NOT_MOVED
    # 둘 차례가 아닌 쪽의 수를 보려고 한 수 쉰 것으로 가정했으면 True
    assumed_pass: bool = False
    # False면 기물을 움직이지 않고 말과 LED로만 설명한다
    demonstrate: bool = True
    # facts의 수가 다른 수보다 왜 좋은지(또는 못한지). 견주지 않았으면 None
    why: MoveReasons | None = None
    # facts의 수가 막는 계획, 다른 수의 손해, 비슷하게 좋은 수. 물어보지 않았으면 None
    advice: MoveAdvice | None = None
    # EXPLAIN_MOVE: facts의 수부터 지금 판까지 이미 둔 수. LED와 기물 이름을 지금 판에 맞춘다
    shown: tuple[UciMove, ...] = ()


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


class DiagnosisReady(Event):
    type: Literal["diagnosis_ready"] = "diagnosis_ready"
    diagnosis: PositionDiagnosis
    elapsed_ms: float


class MovesCompared(Event):
    """두 수의 미래를 견준 결과."""

    type: Literal["moves_compared"] = "moves_compared"
    why: MoveReasons
    elapsed_ms: float


class MoveAdvised(Event):
    """권하거나 설명하는 수를 다른 수, 상대의 계획과 견준 결과."""

    type: Literal["move_advised"] = "move_advised"
    advice: MoveAdvice
    elapsed_ms: float


class LayerExplained(Event):
    """형세 설명을 시작할 때마다 알린다. 화면의 레이어 배지와 채점 도구가 쓴다."""

    type: Literal["layer_explained"] = "layer_explained"
    question: str
    current_layer: Layer
    active_concept_id: ConceptId | None
    active_evidence: EvidenceItem | None
    severity: Severity | None
    symbol: str | None
    diagnosis_kind: DiagnosisKind | None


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
    moves: tuple[UciMove, ...] = ()  # fen에서 시작해 이미 둔 수. 복기할 대국이면 있다


class ReviewView(Schema):
    """화면에 보일 복기의 진행."""

    total: int = Field(ge=0)
    ready: int = Field(ge=0)  # 설명까지 준비된 실수의 수
    searching: bool
    index: int | None = None  # 보고 있는 실수(0부터)
    part: ReviewPart | None = None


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
    explanation: ExplanationContext | None
    coach: str  # 지금 쓰는 코치: 모델 이름 또는 '규칙 기반'
    sample_id: str | None
    review: ReviewView | None = None
    tutor: str | None = None  # 2층 모델의 이름. 없으면 꺼져 있다
    tutor_problem: str | None = None  # 켜려고 했는데 켜지 못한 까닭
