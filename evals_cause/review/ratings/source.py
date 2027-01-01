"""사용자가 직접 평가할 답 20개. 실수 다섯 개에 답을 네 개씩 붙인다.

    python -m evals_cause.review.ratings.source sf16.jsonl [sf16.jsonl ...]     answers.json을 만든다

실수마다 이 틀로 쓴 답, 지금 코치의 답, 한 칸을 비우거나 틀리게 쓴 답 둘을 둔다. 코치의 답만으로는 모두 낮은 쪽에
몰려서 채점기와 순서를 견줄 수 없기 때문이다. 틀린 답은 판을 보면 알 수 있는 것만 쓴다. 엔진으로만 알 수 있는 거짓은
읽는 사람의 납득 정도로 가릴 수 없다.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evals_cause.engine import engine_path
from evals_cause.review.collect import load
from evals_cause.review.contract import Cell, Review
from evals_cause.review.facts import Facts

CELLS = ("idea", "mistake", "answer", "gain")
Line = str | tuple[str, str]  # 말, 또는 (말, 그 말을 하며 둘 수)
Draft = dict[str, list[Line]]


class Rated(BaseModel):
    """평가할 답 하나. beats는 페이지에서 한 문장씩 보여 줄 말과 수순이다."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    mistake: str
    kind: str
    review: Review
    beats: tuple[tuple[str, str, str | None], ...]  # 칸, 말, 둔 수


class Ratings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    facts: tuple[Facts, ...]
    answers: tuple[Rated, ...]


FULL: dict[str, Draft] = {
    "rv-svlToVmX": {
        "idea": [
            "흑은 룩을 e8에 놓아 e파일 끝에 있는 e1 킹을 겨눴어요.",
            ("e7 비숍이 비키기만 해도 체크라서, 그 틈에 c5 폰을 공짜로 잡으려고 해요.", "e7c5"),
        ],
        "mistake": [("b4는 그걸 막지 못해요. 체크를 피하는 사이 비숍이 c5와 d4 폰을 다 잡아요.", "e7c5")],
        "answer": [("대신 g1 나이트를 e2에 두면 e파일이 막혀서, e7 비숍이 비켜도 체크가 아니에요.", "g1e2")],
        "gain": ["그러면 c5 폰을 지키고, 바로 캐슬링할 준비도 돼요."],
    },
    "rv-o1hzt98p": {
        "idea": [
            "흑은 퀸을 f6에 놓아 f8 룩과 한 줄로 세웠어요.",
            ("f파일이 비어 있어서, 퀸이 f1 비숍을 잡으면 룩이 받쳐 줘서 바로 메이트예요.", "f6f1"),
        ],
        "mistake": [("h5 폰으로 g6를 잡은 수는 그걸 막지 않아서 곧바로 메이트를 당해요.", "f6f1")],
        "answer": [("대신 g1 나이트를 f3에 두면 f파일이 끊겨서 퀸이 f1까지 못 와요.", "g1f3")],
        "gain": ["그러면 메이트를 피하고, 백이 앞선 형세도 그대로 남아요."],
    },
    "rv-QpEr44Mt": {
        "idea": [
            ("흑은 e5 폰을 한 칸 더 밀어서 d3 퀸과 f3 나이트를 함께 노리려고 해요.", "e5e4"),
            "포크라서 퀸을 피하면 f3 나이트를 잃어요.",
        ],
        "mistake": [("a1 룩을 d1에 둔 수는 그 포크를 그대로 둬서 결국 f3 나이트를 잃어요.", "e5e4")],
        "answer": [("대신 f3 나이트를 g5로 먼저 피하면, 폰이 올라와도 퀸 하나만 노리게 돼요.", "f3g5")],
        "gain": ["그러면 나이트를 잃지 않고, g5에서 h7 폰도 공격할 수 있어요."],
    },
    "rv-lLHJEPs6": {
        "idea": [
            "흑은 d6 폰을 밀어서 e7 비숍의 길을 열었어요.",
            ("이제 a8 룩과 e7 비숍이 함께 a3 비숍을 노려서, 지키는 a1 룩 하나로는 모자라 비숍을 잃어요.", "a8a3"),
        ],
        "mistake": [("나이트를 e5에 둔 수는 a3 비숍을 그대로 놔둬서, 차례로 잡히고 나면 비숍을 잃어요.", "a8a3")],
        "answer": [("대신 a3 비숍으로 e7 비숍을 먼저 잡으면 그 위협이 사라지고, d8 퀸까지 공격해요.", "a3e7")],
        "gain": ["흑 퀸이 되잡아도 비숍끼리 바꾼 셈이라, a3 비숍을 그냥 잃지는 않아요."],
    },
    "rv-stDaCEHU": {
        "idea": ["백이 나이트를 f3으로 옮긴 수에는 당장 조심할 위협이 없어요."],
        "mistake": [("문제는 내 수예요. c4 나이트로 a3 폰을 잡으면 c1 퀸이 되잡아서, 폰 하나에 나이트를 잃어요.", "c1a3")],
        "answer": [("대신 f7 비숍을 e6에 두면 c4 나이트를 잃지 않고 f5 폰도 받쳐 줘요.", "f7e6")],
        "gain": ["그러면 백 진영 깊숙이 들어간 c4 나이트를 그대로 지켜요."],
    },
}
BEST = {
    "rv-svlToVmX": "g1e2", "rv-o1hzt98p": "g1f3", "rv-QpEr44Mt": "f3g5", "rv-lLHJEPs6": "a3e7", "rv-stDaCEHU": "f7e6",
}  # fmt: skip

# 이 틀로 쓴 답, 고친 답 둘, 코치의 답을 놓을 차례. 실수마다 달라서 자리로 짐작할 수 없다
ORDER = {"a": (1, 3, 0, 2), "b": (2, 0, 1, 3), "c": (3, 1, 2, 0), "d": (0, 2, 3, 1), "e": (2, 3, 1, 0)}

# (실수, 종류, 만점 답에서 바꿀 칸). None은 비우기
FLAWED: list[tuple[str, str, dict[str, list[Line] | None]]] = [
    ("rv-svlToVmX", "아이디어를 비움", {"idea": None}),
    (
        "rv-svlToVmX",
        "격언만",
        {
            "idea": ["흑은 룩을 열린 파일에 놓아 활발하게 만들었어요."],
            "mistake": ["b4는 폰 구조를 약하게 만드는 아쉬운 수예요."],
            "answer": [("대신 나이트를 e2에 두는 수가 좋아요.", "g1e2")],
            "gain": ["기물을 빨리 꺼내는 것이 중요해요."],
        },
    ),
    (
        "rv-o1hzt98p",
        "아이디어와 대응만",
        {"mistake": None, "gain": None},
    ),
    (
        "rv-o1hzt98p",
        "노리는 것을 틀림",
        {
            "idea": ["흑은 퀸을 f6에 놓아 a1 룩을 잡으려고 해요."],
            "mistake": ["h5 폰으로 g6를 잡은 수는 그걸 막지 않아서 a1 룩을 잃어요."],
            "gain": ["그러면 a1 룩을 지켜요."],
        },
    ),
    (
        "rv-QpEr44Mt",
        "왜가 없고 크기만",
        {
            "mistake": ["a1 룩을 d1에 둔 수는 형세를 크게 내주는 실수예요."],
            "answer": [("대신 나이트를 g5로 옮기는 수가 가장 좋아요.", "f3g5")],
            "gain": ["그러면 폰 3개 가치만큼 나아져요."],
        },
    ),
    (
        "rv-QpEr44Mt",
        "뒤의 두 칸을 비움",
        {"answer": None, "gain": None},
    ),
    (
        "rv-lLHJEPs6",
        "대응이 다른 이야기",
        {
            "answer": [("대신 a3 비숍으로 e7 비숍을 잡으면 체크라서 흑이 킹부터 옮겨야 해요.", "a3e7")],
            "gain": ["그러면 그사이 h8 룩을 얻어요."],
        },
    ),
    ("rv-lLHJEPs6", "얻는 것을 비움", {"gain": None}),
    (
        "rv-stDaCEHU",
        "없는 아이디어를 지어냄",
        {"idea": ["백은 나이트를 f3으로 옮겨 d6 퀸을 잡으려고 노리고 있어요."]},
    ),
    (
        "rv-stDaCEHU",
        "결과만",
        {
            "mistake": [("백 퀸이 a3의 나이트를 잡아요.", "c1a3")],
            "answer": [("f7 비숍을 e6에 두는 수가 가장 좋아요.", "f7e6")],
            "gain": None,
        },
    ),
]


def build(draft: Draft, best: str) -> tuple[Review, tuple[tuple[str, str, str | None], ...]]:
    beats = tuple(
        (cell, line, None) if isinstance(line, str) else (cell, *line) for cell in CELLS for line in draft.get(cell, [])
    )
    cells = {
        cell: Cell(
            text=" ".join(text for where, text, _ in beats if where == cell),
            line=tuple(move for where, _, move in beats if where == cell and move),
        )
        for cell in CELLS
        if draft.get(cell)
    }
    return Review(best=best if "answer" in cells else None, **cells), beats


async def main() -> None:
    from evals_cause.review.coach import arrange_cells, hear_all

    os.environ.setdefault("STOCKFISH_PATH", engine_path())
    known = {f.mistake.id: f for path in sys.argv[1:] for f in load(Path(path))}
    answers: list[Rated] = []
    for name, draft in FULL.items():
        letter = "abcde"[len(answers) // 4]
        best = BEST[name]
        drafts = [("이 틀로 쓴 답", draft)]
        for where, kind, changes in FLAWED:
            if where == name:
                changed: Draft = {**draft, **{k: v or [] for k, v in changes.items()}}
                drafts.append((kind, changed))
        rows = [(kind, *build(d, best)) for kind, d in drafts]
        heard = await hear_all(known[name].mistake)
        said = tuple((cell, *beat) for cell, part in zip(CELLS, heard, strict=False) for beat in part.beats)
        rows.append(("지금 코치의 답", arrange_cells(*heard), said))
        rows = [rows[i] for i in ORDER[letter]]
        answers += [
            Rated(id=f"{letter}{n + 1}", mistake=name, kind=kind, review=review, beats=beats)
            for n, (kind, review, beats) in enumerate(rows)
        ]
    found = Ratings(facts=tuple(known[name] for name in FULL), answers=tuple(answers))
    (Path(__file__).parent / "answers.json").write_text(found.model_dump_json(indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
