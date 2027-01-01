"""모듈 경계를 넘나드는 모든 데이터의 Pydantic 스키마.

LLM 출력도 이 스키마로 파싱하므로 정의되지 않은 필드는 거부하고(extra="forbid"),
생성 후에는 변경할 수 없게 한다(frozen).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Square = Annotated[str, StringConstraints(pattern=r"^[a-h][1-8]$")]
UciMove = Annotated[str, StringConstraints(pattern=r"^[a-h][1-8][a-h][1-8][qrbn]?$")]
PieceSymbol = Annotated[str, StringConstraints(pattern=r"^[PNBRQKpnbrqk]$")]
# 체스 칸(a1~h8) 또는 판 밖 보관 슬롯(W00~W15, B00~B15)
Location = Annotated[
    str, StringConstraints(pattern=r"^(?:[a-h][1-8]|[WB](?:0[0-9]|1[0-5]))$")
]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- 해설 스크립트 -----------------------------------------------------------


class MoveAction(Schema):
    type: Literal["move"] = "move"
    uci: UciMove


class UndoAction(Schema):
    type: Literal["undo"] = "undo"
    count: int = Field(default=1, ge=1)


BoardAction = Annotated[MoveAction | UndoAction, Field(discriminator="type")]


class HighlightTone(StrEnum):
    """LED 색의 '의미'. 실제 RGB 값은 하드웨어 구현이 정한다."""

    INFO = "info"
    GOOD = "good"
    BAD = "bad"
    THREAT = "threat"


class Highlight(Schema):
    squares: tuple[Square, ...] = Field(min_length=1, max_length=64)
    tone: HighlightTone = HighlightTone.INFO


class Beat(Schema):
    """해설의 최소 단위. 말과 기물 이동이 모두 끝나야 다음 Beat로 넘어간다."""

    speak: str = ""
    board_action: BoardAction | None = None
    highlight: Highlight | None = None

    @model_validator(mode="after")
    def _has_barrier_event(self) -> Beat:
        # LED만 있는 Beat는 기다릴 이벤트가 없어 즉시 지나가 버린다.
        if not self.speak.strip() and self.board_action is None:
            raise ValueError("Beat에는 speak 또는 board_action이 필요합니다")
        return self


class BeatScript(Schema):
    beats: tuple[Beat, ...] = Field(min_length=1)


# --- 하드웨어 ----------------------------------------------------------------


class PieceTransfer(Schema):
    """기물 하나를 src에서 dst로 옮기는 물리 동작."""

    piece: PieceSymbol
    src: Location
    dst: Location

    @model_validator(mode="after")
    def _moves_somewhere(self) -> PieceTransfer:
        if self.src == self.dst:
            raise ValueError("src와 dst가 같습니다")
        return self


class MotionCommand(Schema):
    command_id: str = Field(default_factory=lambda: uuid4().hex)
    transfers: tuple[PieceTransfer, ...] = Field(min_length=1)


class AckStatus(StrEnum):
    OK = "ok"
    FAILED = "failed"


class HardwareAck(Schema):
    command_id: str
    status: AckStatus
    completed_transfers: int = Field(ge=0)
    error: str | None = None


class SensorEvent(Schema):
    """홀 센서 변화. 점유 여부만 알 수 있고 기물 종류는 알 수 없다."""

    square: Square
    occupied: bool


# --- 세션 상태 ---------------------------------------------------------------


class SessionState(StrEnum):
    IDLE = "idle"
    READY = "ready"
    THINKING = "thinking"
    NARRATING = "narrating"
    ROLLING_BACK = "rolling_back"
    FAULT = "fault"


class RunOutcome(StrEnum):
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAULTED = "faulted"


class RunReport(Schema):
    outcome: RunOutcome
    completed_beats: int = Field(ge=0)
    fen: str
    fault: str | None = None
    speech_failures: tuple[int, ...] = ()


# --- 이벤트 버스 -------------------------------------------------------------


class Event(Schema):
    pass


class BeatStarted(Event):
    type: Literal["beat_started"] = "beat_started"
    index: int
    beat: Beat


class SpeechFinished(Event):
    type: Literal["speech_finished"] = "speech_finished"
    index: int
    ok: bool


class MotionFinished(Event):
    type: Literal["motion_finished"] = "motion_finished"
    index: int
    ok: bool
    fen: str


class BeatCompleted(Event):
    type: Literal["beat_completed"] = "beat_completed"
    index: int


class ScriptFinished(Event):
    type: Literal["script_finished"] = "script_finished"
    report: RunReport


class StateChanged(Event):
    type: Literal["state_changed"] = "state_changed"
    previous: SessionState
    current: SessionState


# --- 분석 팩트 ---------------------------------------------------------------
#
# 점수 규약: 모든 cp와 mate 값은 '수를 둔 쪽' 관점이다. 양수면 둔 쪽이 유리하다.
# 메이트는 cp로 ±(MATE_SCORE_CP - 메이트까지의 수)로 환산한다.
# mate_in은 분석한 수를 1수째로 센다. +1은 그 수가 바로 메이트, -1은 상대가 다음
# 수에 메이트한다는 뜻이다.

MATE_SCORE_CP = 10_000


class Side(StrEnum):
    WHITE = "white"
    BLACK = "black"


class PieceKind(StrEnum):
    PAWN = "pawn"
    KNIGHT = "knight"
    BISHOP = "bishop"
    ROOK = "rook"
    QUEEN = "queen"
    KING = "king"


class PieceRef(Schema):
    """특정 칸에 있는 특정 기물."""

    side: Side
    kind: PieceKind
    square: Square


class EngineLine(Schema):
    """엔진이 계산한 수순 하나. pv는 move부터 시작한다."""

    move: UciMove
    san: str
    score_cp: int
    mate_in: int | None = None
    pv: tuple[UciMove, ...] = Field(min_length=1)


class PositionAnalysis(Schema):
    """점수는 둘 차례인 쪽 관점. 이미 끝난 국면이면 lines가 비어 있다."""

    fen: str
    depth: int = Field(ge=0)
    lines: tuple[EngineLine, ...]
    # Stockfish 15 고전 평가(eval 명령)를 붙일 자리. 지금은 항상 None이다.
    classic_eval_breakdown: dict[str, float] | None = None


class MoveEvaluation(Schema):
    before: PositionAnalysis
    played: EngineLine
    cp_loss: int = Field(ge=0)


class NullMoveThreat(Schema):
    """수를 두는 쪽이 한 수 쉰다면 상대가 둘 최선의 수."""

    move: UciMove
    san: str
    pv: tuple[UciMove, ...] = Field(max_length=4)
    eval_cp: int
    mate_in: int | None = None
    # 쉬어서 나빠지는 정도. 내 좋은 기회를 놓친 손해도 섞여 있어 위협의 근거로 쓰지 않는다.
    swing_cp: int
    material_gain_cp: int  # 이 수순으로 상대가 얻는 기물 가치(음수면 상대의 손해)
    # 상대가 실제로 기물을 얻거나 메이트할 때만 True. False면 '위협'이라고 말하지 않는다.
    is_serious: bool


class MoveGrade(StrEnum):
    BEST = "best"
    GOOD = "good"
    INACCURACY = "inaccuracy"
    MISTAKE = "mistake"
    BLUNDER = "blunder"


class TacticalTag(StrEnum):
    HANGING_PIECE = "hanging_piece"
    FORK = "fork"
    PIN = "pin"
    MATE_THREAT = "mate_threat"
    CAPTURE_GAIN = "capture_gain"


class TacticalFact(Schema):
    tag: TacticalTag
    side: Side  # 이 전술로 이득을 보는 쪽
    ply: int = Field(ge=0)  # 0: 둔 수 직후, n: 반박 수순의 n번째 수 직후
    actor: PieceRef | None = None  # 공격하는 기물
    targets: tuple[PieceRef, ...] = ()
    pinned_to: PieceRef | None = None  # PIN 전용: 뒤에 있는 기물
    absolute_pin: bool | None = None  # PIN 전용: 뒤의 기물이 킹이면 True
    material_cp: int | None = None
    mate_in: int | None = Field(default=None, ge=1)
    # 엔진 수순에서 실제로 기물을 잡거나 메이트로 이어지면 True.
    # False는 모양만 있는 전술이므로 해설에서 단정하면 안 된다.
    realized: bool
    description: str


class CastlingStatus(StrEnum):
    AVAILABLE = "available"  # 권리가 남아 있음(지금 당장 가능하다는 뜻은 아님)
    CASTLED_KINGSIDE = "castled_kingside"
    CASTLED_QUEENSIDE = "castled_queenside"
    LOST = "lost"


class KingFileLine(Schema):
    """킹 편 폰이 없는 킹 근처 파일에 선 상대 룩이나 퀸과, 그 사이를 막는 기물."""

    file: str
    attacker: PieceRef
    blockers: tuple[PieceRef, ...]  # 공격하는 기물에서 가까운 순서. 양쪽 기물 모두 포함한다
    immediate: bool  # 막는 기물이 없어 지금 바로 위협이 되면 True
    half_open: bool = False  # 그 파일에 공격하는 쪽의 폰은 있으면 True


class SidePosition(Schema):
    castling: CastlingStatus
    # FEN에는 과거 수가 없어 '캐슬링 완료'를 킹과 룩의 배치로 추정했으면 True.
    castling_inferred: bool
    kingside_right: bool
    queenside_right: bool
    king_square: Square
    in_check: bool
    king_on_open_file: bool
    open_files_near_king: tuple[str, ...]  # 킹의 파일과 양옆 중 폰이 없거나, 킹 편 폰만 없고 상대의 길이 트인 파일
    enemy_heavy_pieces_on_those_files: tuple[PieceRef, ...]  # 막는 기물이 있어도 포함한다
    king_file_lines: tuple[KingFileLine, ...] = ()  # 위 기물마다 사이가 막혔는지 구분한 기록
    mobility: int = Field(ge=0)
    isolated_pawn_count: int = Field(ge=0)
    isolated_pawns: tuple[Square, ...]
    doubled_pawn_count: int = Field(ge=0)  # 같은 파일에서 하나를 뺀 나머지 폰의 수
    doubled_pawn_files: tuple[str, ...]


class PositionalFact(Schema):
    white: SidePosition
    black: SidePosition
    mobility_diff: int  # 백 - 흑


class GameEnd(StrEnum):
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    INSUFFICIENT_MATERIAL = "insufficient_material"


class AnalysisFactBundle(Schema):
    """합법 수 하나에 대해 검증된 팩트 전체. LLM은 여기 없는 내용을 말하지 않는다."""

    kind: Literal["analysis"] = "analysis"
    fen_before: str
    fen_after: str
    side: Side
    move: UciMove
    san: str
    depth: int
    eval_before_cp: int
    eval_after_cp: int
    cp_loss: int = Field(ge=0)
    mate_in_before: int | None = None
    mate_in: int | None = None
    grade: MoveGrade
    game_end: GameEnd | None = None
    best_moves: tuple[EngineLine, ...] = Field(min_length=1)
    refutation_pv: tuple[UciMove, ...] = Field(max_length=4)
    refutation_san: tuple[str, ...] = Field(max_length=4)
    # 둔 수부터 반박 수순과 이어지는 교환이 끝날 때까지의 기물 증감
    material_delta_cp: int
    null_move_threat: NullMoveThreat | None = None
    tactics: tuple[TacticalFact, ...]
    positional: PositionalFact  # 둔 수 직후의 국면
    classic_eval_breakdown: dict[str, float] | None = None


class IllegalReason(StrEnum):
    NO_PIECE = "no_piece"
    NOT_YOUR_TURN = "not_your_turn"
    OWN_PIECE_ON_TARGET = "own_piece_on_target"
    PATH_BLOCKED = "path_blocked"
    PIECE_CANNOT_MOVE_THERE = "piece_cannot_move_there"
    PROMOTION_REQUIRED = "promotion_required"
    PROMOTION_NOT_ALLOWED = "promotion_not_allowed"
    CHECK_NOT_RESOLVED = "check_not_resolved"
    PINNED_PIECE = "pinned_piece"
    KING_INTO_CHECK = "king_into_check"
    EXPOSES_KING = "exposes_king"
    CASTLING_RIGHT_LOST = "castling_right_lost"
    CASTLING_BLOCKED = "castling_blocked"
    CASTLING_OUT_OF_CHECK = "castling_out_of_check"
    CASTLING_THROUGH_CHECK = "castling_through_check"


class IllegalMoveFact(Schema):
    kind: Literal["illegal_move"] = "illegal_move"
    fen: str
    move: UciMove
    reason: IllegalReason
    piece: PieceRef | None = None
    king: PieceRef | None = None
    attackers: tuple[PieceRef, ...] = ()  # 이 수를 불법으로 만드는 상대 기물
    description: str


MoveAnalysis = Annotated[
    AnalysisFactBundle | IllegalMoveFact, Field(discriminator="kind")
]
