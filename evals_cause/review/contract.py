"""복기 설명의 입력과 출력. 설명을 만드는 쪽은 이 파일만 보면 된다.

복기 한 편은 네 칸이다: 상대 수의 아이디어, 내 수가 그것을 어떻게 했나, 추천 수의 대응, 내가 얻는 것.
채점기는 문장을 읽어 점수를 매긴다. 사실을 따로 적는 칸은 두지 않는다. 지금 코치의 답과 사람이 쓴 답도 같은 자로
재야 하고, 사실은 맞는데 말하지 않은 답에 점수를 주면 안 되기 때문이다.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Mistake(_Frozen):
    """입력. 설명을 만드는 쪽은 이것과 Stockfish만 본다."""

    id: str
    fen: str  # 상대가 수를 두기 직전
    theirs: str  # 상대가 둔 수(UCI)
    mine: str  # 그 뒤에 내가 둔 나쁜 수(UCI)


class Cell(_Frozen):
    text: str  # 소리 내어 말할 문장. 칸은 e8처럼, 기물은 룩처럼 적는다
    line: tuple[str, ...] = ()  # 말하면서 보여 줄 수순(UCI). 없으면 비운다


class Review(_Frozen):
    """출력. 모르는 칸은 None으로 비운다. 비운 칸은 0점이고, 지어낸 칸은 점수를 잃는다.

    line이 시작하는 국면은 칸마다 다르다.
    - idea: 상대 수 뒤에 내가 한 수 쉬었다고 친 국면. 상대가 둘 차례
    - mistake: 내 수를 둔 뒤. 상대가 둘 차례
    - answer, gain: 상대 수 뒤. 내가 둘 차례이고 첫 수는 추천 수다
    """

    idea: Cell | None = None  # 상대 수가 무엇으로, 무엇을 노려, 무엇을 얻으려는가
    mistake: Cell | None = None  # 내 수가 그것을 그대로 뒀나, 도왔나
    answer: Cell | None = None  # 추천 수가 그것에 어떻게 대응하나
    gain: Cell | None = None  # 그래서 내가 얻거나 지키는 것
    best: str | None = None  # 추천 수(UCI). answer를 채웠으면 꼭 적는다
