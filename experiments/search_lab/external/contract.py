"""설명을 만드는 쪽이 지켜야 할 약속. 이 파일과 README.md만 읽으면 된다.

`--explainer 모듈:클래스`를 주면 `클래스(engine)`을 만들고 문항마다 `await explain(fen, move)`를 부른다. engine은 심판이 열어
둔 app.analyzer.stockfish_engine.StockfishEngine이고, move는 늘 문제의 정답 수다. 답은 아래 이름의 속성만 읽으므로 이
클래스들을 물려받지 않아도 된다. 문자열 자리에는 값이 문자열인 StrEnum을 넣어도 된다.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class Piece(Protocol):
    @property
    def square(self) -> str: ...


class Reason(Protocol):
    """까닭 하나. form이 "plan"이면 특징이 아니라 앞으로 두어질 수다."""

    @property
    def form(self) -> str: ...  # "plan"이 아니면 모두 특징으로 읽는다

    @property
    def kind(self) -> str | None: ...  # app.analyzer.position_factors.FactorKind의 값. plan이면 None

    @property
    def side(self) -> str: ...  # 특징을 가진 쪽, plan이면 그 수를 두는 쪽. "white" 또는 "black"

    @property
    def good(self) -> bool: ...  # 특징이 side에게 이로우면 True. plan에서는 보지 않는다

    @property
    def after(self) -> str: ...  # "move"면 이 수를 둔 뒤에, "against"면 견준 수를 둔 뒤에 나타남

    @property
    def piece(self) -> Piece | None: ...  # 주인공 기물이 지금 판에서 선 자리

    @property
    def to(self) -> str | None: ...  # plan에서 그 기물이 가는 칸


class Reasons(Protocol):
    @property
    def verdict(self) -> str: ...  # "explained", "unclear"(까닭이 뚜렷하지 않음), "close"(견줄 만한 차이가 없음)

    @property
    def against(self) -> str | None: ...  # 견준 수(UCI). explained면 꼭 적는다

    @property
    def reasons(self) -> Sequence[Reason]: ...  # 중요한 순서로 최대 3개


class Explainer(Protocol):
    def __init__(self, engine: Any) -> None: ...

    async def explain(self, fen: str, move: str) -> Reasons: ...
