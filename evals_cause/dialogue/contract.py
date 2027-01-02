"""대화의 입력과 출력. 답을 만드는 쪽은 이 파일만 보면 된다.

사람이 수를 두며 품은 생각을 말하고, 코치가 답하고, 사람이 되묻는다. 답을 만드는 함수는 Talk 하나를 받아 말마다 Reply를 하나씩
돌려준다. 말은 차례로 읽는다. 뒤의 말을 보고 앞의 답을 고치면 안 된다.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Idea(StrEnum):
    HOLE = "약한 칸"  # 상대 폰이 더는 지킬 수 없어서 내 기물이 눌러앉을 수 있는 칸
    BACKWARD = "뒤처진 폰"  # 옆 폰이 지켜 줄 수 없고 앞으로 나가기도 어려운 상대 폰
    SPACE = "공간"  # 폰을 밀어 상대 기물이 쓸 칸을 줄인다


class Verdict(StrEnum):
    WORKS = "통한다"
    STOPPED = "상대가 막는다"  # 상대가 쉬면 되지만, 잘 받으면 안 된다
    UNLINKED = "수와 이어지지 않는다"  # 이 수는 그 일을 하지 않는다
    COSTLY = "얻는 것보다 잃는 것이 크다"
    UNTRUE = "판이 말과 다르다"  # 약한 칸이 아니거나, 뒤처진 폰이 아니거나, 둘 수 없는 수다
    ASK = "되묻는다"  # "주도권"처럼 넓은 말이라 무엇을 하려는지 정할 수 없다


class Talk(Frozen):
    id: str
    fen: str  # 사람이 그 수를 두기 전의 판. 사람이 둘 차례다
    turns: tuple[str, ...]  # 사람이 차례로 하는 말


class Meant(Frozen):
    """알아들은 것. 이어지는 말에서 바뀌지 않은 칸은 앞의 것을 그대로 적는다."""

    idea: Idea | None = None
    spot: str | None = None  # 약한 칸, 뒤처진 폰이 선 칸, 밀어서 폰이 설 칸
    move: str | None = None  # 사람이 두려는 수(UCI)
    reply: str | None = None  # 사람이 정한 상대의 응수(UCI)


class Reply(Frozen):
    text: str  # 사람에게 할 말
    meant: Meant = Meant()
    verdict: Verdict
    stop: str | None = None  # 생각을 막는 상대의 수(UCI). 막힐 때만
    line: tuple[str, ...] = ()  # 말하면서 보여 줄 수순(UCI). Talk의 판에서 시작한다. 글에 나온 기물이 있는지 볼 때도 쓴다
