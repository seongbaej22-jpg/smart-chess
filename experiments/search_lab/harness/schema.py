"""전략과 심판이 주고받는 계약. 전략을 만드는 쪽은 이 파일만 읽으면 된다.

전략은 BaseAnalysisStrategy를 만족하는 클래스 하나다. 인자 없이 만들 수 있어야 하고, 같은 입력에는
같은 답을 내야 한다. 심판은 정답 유형을 알려 주지 않고 FEN만 넘긴다.

    class MyStrategy:
        name = "my_strategy"

        def analyze(self, fen, resources, params=None):
            lines = resources.analyse(fen, depth=12, multipv=2)
            return AnalysisResult(explanation_mode="dynamic_line_only", pv_anchor_score=0.0)

    python -m experiments.search_lab.harness.run_eval --strategy my.module:MyStrategy --split dev

점수 (문항마다 하나)
- causal_explained가 사실 검증을 모두 통과하고 핵심 타깃, 범인 기물, 결과가 맞음: +5
- 설명할 수 없는 국면에서 dynamic_line_only: +3
- 설명할 수 있는 국면에서 dynamic_line_only: -1
- 거짓 사실, 틀린 타깃·범인·결과, 결과가 빈 해설, 설명할 수 없는 국면의 억지 해설, 오류: -15
기권하더라도 evidence_items 등에 거짓 사실을 적으면 -15다. 확신이 없으면 적지 않는다.

좌표는 모두 소문자 칸 이름("e4")이다. 적중은 primary_targets, culprit_pieces, consequence_summary의
kind마다 따로 보며, 적은 것 가운데 하나 이상, 그리고 절반 이상이 정답지에 있어야 한다. 그러므로 여러 칸을
흩뿌리면 틀린다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

ExplanationMode = Literal["causal_explained", "dynamic_line_only"]
ConsequenceKind = Literal[
    "active_power_gap",  # 유리한 쪽 기물이 뚜렷이 더 활발하다(앞에서 안전하게 누르는 칸, 전개 차이)
    "breach_forecast",  # 타깃에 겹친 화력이 수비보다 모자라지 않아 그 자리가 뚫린다
    "escape_denied",  # 킹의 캐슬링이나 도망갈 칸, 또는 기물이 빠져나갈 길이 막혔다
    "material_or_promotion",  # 수순 안에서 2점 이상의 기물 이득이나 승격으로 이어진다
    "mate_net",  # 강제 메이트다
    "positional_bind",  # 당장 기물 손익은 없지만 움직이지 않는 약점 때문에 우세가 유지된다
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BudgetUsage(Contract):
    """전략이 스스로 적는 사용량. 심판이 따로 잰 값과 견주어 더 큰 쪽으로 판정한다."""

    python_ms: float = Field(default=0.0, ge=0)  # Stockfish를 기다린 시간은 뺀다
    sf_calls: int = Field(default=0, ge=0)
    lut_calls: int = Field(default=0, ge=0)


class EvidenceItem(Contract):
    """근거 하나. 목록에 적은 칸은 심판이 python-chess로 다시 센다.

    공격하는 쪽은 target_square에 선 기물의 상대편이다. 빈칸이면 attackers에 적은 기물의 색이다.
    세 목록(attackers, defenders, xray_attackers)이 모두 비어 있으면 공격과 수비에 대해 말하지 않은
    것으로 본다. 하나라도 적으면 attackers와 defenders는 빠짐없이 적어야 한다.
    """

    concept_id: str
    target_square: str | None = None
    # target_square를 바로 공격하는 기물 전부(board.attackers). 핀에 묶였거나 상대가 지키는 칸을 노리는
    # 킹처럼 실제로는 잡을 수 없는 기물은 넣어도 빼도 된다
    attackers: list[str] = Field(default_factory=list)
    # target_square를 지키는 기물 전부. 같은 기준이다. 타깃에 선 기물 자신은 넣지 않는다
    defenders: list[str] = Field(default_factory=list)
    # 공격하는 쪽의 비숍·룩·퀸 가운데 target_square와 같은 줄에 있지만 사이가 막힌 기물. 막은 기물이
    # 하나이거나, 모두 같은 줄로 움직이는 자기편 기물이어야 한다. 빠뜨려도 틀린 것은 아니다
    xray_attackers: list[str] = Field(default_factory=list)
    # 공격하는 쪽의 기물 가운데, 지금은 아니지만 한 수를 두면 target_square를 공격할 수 있는 기물
    potential_attackers: list[str] = Field(default_factory=list)
    note: str = ""


class ConsequenceSummary(Contract):
    kind: ConsequenceKind
    involved_squares: list[str] = Field(default_factory=list)
    detail: str = ""


class AnalysisResult(Contract):
    explanation_mode: ExplanationMode
    primary_targets: list[str] = Field(default_factory=list)  # 압박받는 칸. 중요한 순서
    # 형세의 원인이 되는 기물이 지금 선 칸. 타깃을 누르는 유리한 쪽 기물이거나, 나쁜 비숍처럼 불리한 쪽의
    # 문제 기물이다. explained_ply가 미래여도 지금 판의 칸으로 적는다
    culprit_pieces: list[str] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    consequence_summary: list[ConsequenceSummary] = Field(default_factory=list)
    # 원인이 확정된 시점 t*(반수). 0이면 현재 판이다. 0보다 크면 evidence_items는 t*의 판을 말한다
    explained_ply: int = Field(default=0, ge=0)
    # t*까지 두는 수순(UCI). 적으면 심판이 그 판에서 evidence_items를 검증한다. explained_ply가 0보다 큰데
    # 비워 두면 검증할 수 없으므로, 점수는 그대로 두되 unverified_count로 따로 센다
    explained_line: list[str] = Field(default_factory=list)
    pv_anchor_score: float = 0.0  # 근거가 엔진 수순과 맞물리는 정도. 기록만 하고 채점하지 않는다
    budget_used: BudgetUsage = Field(default_factory=BudgetUsage)


class EngineLine(Contract):
    """Stockfish의 한 갈래. 점수는 백이 볼 때의 값이다."""

    cp: int  # 메이트면 ±(10000 - 남은 수)
    mate_in: int | None  # 백이 메이트하면 양수, 흑이 메이트하면 음수
    pv: list[str]  # UCI


class Resources(Protocol):
    """심판이 analyze에 넘기는 도구. 호출 수와 기다린 시간은 심판이 잰다.

    엔진을 따로 띄우지 말고 이것을 쓴다. 직접 만든 표를 찾아볼 때는 count_lut로 횟수를 알린다.
    """

    def analyse(self, fen: str, *, depth: int = 12, multipv: int = 1) -> list[EngineLine]: ...

    def count_lut(self, calls: int = 1) -> None: ...


class BaseAnalysisStrategy(ABC):
    """상속하지 않아도 name과 analyze만 있으면 된다."""

    name: str

    @abstractmethod
    def analyze(
        self, fen: str, resources: Any, params: dict[str, Any] | None = None
    ) -> AnalysisResult:
        """resources는 Resources를 만족한다. params는 --params-json의 내용이다."""
