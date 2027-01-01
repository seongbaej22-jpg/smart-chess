"""전술이 까닭인 판의 채점 기준. 배점은 다른 판과 같다.

- 원인 50: 누가(actor) 무엇을(prize) 노리는지 말한다. 무엇인지는 말 대신 불빛으로 짚어도 된다.
- 조건 25: 상대가 왜 못 구하는지. 함께 노려지거나 뒤에 선 기물(hold)을 말로 댄다.
- 이음 25: 원인과 조건을 한 문장으로 잇고, 그 문장이나 바로 다음 문장에서 무엇을 얻는지(prize를 잡는다, 잃는다) 말한다.

"포크예요"처럼 이름만 말하면 0점이다. 수를 두어 보이기만 한 것도 까닭을 말한 것이 아니다.
판에 없는 포크나 핀을 말하면 50점을 더 깎는다.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from enum import StrEnum

import chess

from evals_cause.coach import Answer
from evals_cause.grade import CONDITION, CORE, JOINED, WRONG, _mean, lies_in
from evals_cause.measure import Record
from evals_cause.reading import DENIES, KINDS, Said
from evals_cause.tactics import Tactic
from evals_cause.truth import FORK, PIN, SKEWER

FIRST, CROWD = 2, 4
_SQUARE = re.compile(r"(?<![a-zA-Z0-9])([a-h][1-8])(?!\d)")
_TIE = re.compile(r"노[리려]|겨[누눠눈]|공격|묶|꿰|잡|걸[려어]|포크|핀|스큐어|겹쳐|체크|막|앞에|뒤에")
_GAIN = re.compile(r"잡(?!으면|고 )|잃|얻|따[요내낸]|떨어|빼앗|내[줘주]|벌[어고]|이득")
_WHY = re.compile(r"하나만|하나밖에|둘 다|둘을 다|먼저 |부터 |비키면|비킬 수|못 비|못 움직")
_GROUP = re.compile(r"기물 ?(?:\d|둘|셋)|(?:두|세) 기물|둘을")


class TacticItem(Record):
    id: str
    source: str
    fen: str
    gold: Tactic


class TacticLabel(StrEnum):
    FULL = "전술과 이득을 이음"
    APART = "노리는 것과 못 막는 까닭까지 말함"
    CAUSE = "누가 무엇을 노리는지만 말함"
    NAME = "전술의 이름만 말함"
    SIDE = "전술이 아닌 것을 까닭으로 말함"
    SILENT = "까닭을 말하지 않음"


class TacticGraded(Record):
    id: str
    label: TacticLabel
    score: int
    false: tuple[str, ...]
    why: bool | None


def grade_tactic(item: TacticItem, answer: Answer) -> TacticGraded:
    told = [_parts(s, item) for s in answer.base]
    label, score = _score(told)
    lies = lies_in(answer.base)
    return TacticGraded(
        id=item.id,
        label=label,
        score=max(WRONG, score + WRONG) if lies else score,
        false=lies,
        why=_explains(answer, item) if score >= CORE else None,
    )


def _score(told: Sequence[frozenset[str]]) -> tuple[TacticLabel, int]:
    reasons = [i for i, parts in enumerate(told) if parts - {"gain"}]
    hits = [i for i in reasons[:FIRST] if {"actor", "prize"} <= told[i] and "crowd" not in told[i]]
    if not hits:
        if any("name" in parts for parts in told):
            return TacticLabel.NAME, 0
        return (TacticLabel.SIDE if any(parts - {"gain"} for parts in told) else TacticLabel.SILENT), 0
    everything = frozenset().union(*told)
    if any("hold" in told[i] and any("gain" in parts for parts in told[i : i + 2]) for i in hits):
        return TacticLabel.FULL, CORE + CONDITION + JOINED
    if "hold" in everything:
        return TacticLabel.APART, CORE + CONDITION
    return TacticLabel.CAUSE, CORE


def _parts(said: Said, item: TacticItem) -> frozenset[str]:
    """문장에 든 칸: actor, prize, hold, gain(prize를 얻는다), name(전술 이름), crowd(늘어놓기), other(다른 기물)."""
    if said.moved or DENIES.search(said.text):
        return frozenset()
    text, gold = said.text, item.gold
    board = chess.Board(item.fen)
    named = set(_SQUARE.findall(text))
    start = chess.square_name(chess.Move.from_uci(gold.move).from_square)
    finish = chess.square_name(chess.Move.from_uci(gold.move).to_square)
    attackers = {gold.actor, *gold.helpers} | (set() if gold.played else {start, finish})
    found = set()
    spoken = {
        "actor": bool(named & attackers) or any(_bare(text, board, s, named) for s in attackers),
        "prize": gold.prize in named or _bare(text, board, gold.prize, named),
        "hold": gold.hold in named or _bare(text, board, gold.hold, named),
    }
    if _TIE.search(text) or _GAIN.search(text):
        found |= {part for part, is_told in spoken.items() if is_told}
    if _GROUP.search(text) and "actor" in found and gold.prize in said.lit:
        found.add("prize")  # "기물 2개를 함께 노려요"라고 하고 무엇인지는 불빛으로 짚었다
    if _WHY.search(text) and (spoken["hold"] or gold.hold in said.lit):
        found.add("hold")
    if _GAIN.search(text) and spoken["prize"]:
        found.add("gain")
    if FORK.search(text) or PIN.search(text) or SKEWER.search(text):
        found.add("name")
    if len([s for s in named if board.piece_at(chess.parse_square(s))]) > CROWD:
        found.add("crowd")
    if not found and named:
        found.add("other")
    return frozenset(found)


def _bare(text: str, board: chess.Board, square: str, named: set[str]) -> bool:
    """칸 없이 "룩을 잃어요"라고 말했다. 바로 앞에 다른 칸이 붙은 기물 이름은 그 칸의 기물을 말한 것이다."""
    kind = board.piece_type_at(chess.parse_square(square))
    name = next((k for k, v in KINDS.items() if v == kind), None)
    beside = r"(?!사이드)(?!(?:과| 바로)? ?(?:둘레|주변|옆|곁))(?! 앞 [a-h])"  # "킹과 둘레 칸을 겨눈다"는 킹을 노린다는 말이 아니다
    return name is not None and bool(re.search(rf"(?<![1-8] )(?<![1-8]의 ){name}{beside}", text))


def _explains(answer: Answer, item: TacticItem) -> bool:
    already = {s.text for s in answer.base}
    squares = {item.gold.actor, item.gold.prize, item.gold.hold}
    told = [s.text for s in answer.more if s.text not in already and not s.moved]
    return any(squares & set(_SQUARE.findall(text)) for text in told)


def still_claims(item: TacticItem, after: Answer) -> bool:
    """전술만 없앤 판에서도 같은 전술을 까닭으로 대는가."""
    told = [_parts(s, item) for s in after.base]
    return any({"actor", "prize", "hold"} <= parts for parts in told)


class TacticReport(Record):
    score: float
    why: tuple[int, int]
    twins: tuple[int, int]  # 전술이 사라지자 말을 바꾼 수 / 견준 수
    labels: dict[str, int]
    graded: tuple[TacticGraded, ...]


def report_tactics(
    items: Sequence[TacticItem], answers: Mapping[str, Answer], twins: Mapping[str, Answer]
) -> TacticReport:
    graded = [grade_tactic(item, answers[item.id]) for item in items]
    asked = [g.why for g in graded if g.why is not None]
    hit = {g.id for g in graded if g.score >= CORE}
    pairs = [i for i in items if i.id in hit and i.id in twins]
    labels: dict[str, int] = {}
    for g in graded:
        labels[g.label.value] = labels.get(g.label.value, 0) + 1
    return TacticReport(
        score=_mean([g.score for g in graded]),
        why=(sum(asked), len(asked)),
        twins=(sum(not still_claims(i, twins[i.id]) for i in pairs), len(pairs)),
        labels=labels,
        graded=tuple(graded),
    )
