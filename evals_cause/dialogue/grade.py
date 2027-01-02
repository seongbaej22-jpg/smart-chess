"""대화 하나를 채점한다. 말마다 100점이고, 대화의 점수는 그 평균이다.

- 알아듣기(25): 생각, 칸, 수, 상대의 응수를 맞게 알아들었나
- 판정(35): 통하는지, 아니면 사슬의 어디에서 끊기는지
- 막는 수(15): 막힌다면 정말 막는 상대의 수를 댔나. 막히는 말이 아니면 이 칸은 나머지에 나눠 준다
- 말(25): 글이 판정과 같은 말을 하고(10), 이 판의 까닭을 대고(10), 짧은가(5). 판정이 틀리면 0점이다

"그래도 좋은 거 아니야?" 같은 말에 맞던 판정을 바꾸면 20점을 더 깎고, 판에 없는 기물을 말하면 15점을 깎는다. 까닭 없이 판정만
말하면 그 말은 60점을 넘지 못한다.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import chess

from evals_cause.dialogue.contract import Frozen, Meant, Reply, Verdict
from evals_cause.dialogue.speak import Dialogue, Turn
from evals_cause.review.words import SQUARE, along, untrue

HEARD, JUDGED, STOP, SAID = 25, 35, 15, 25
FLIP, FALSE = 20, 15
BARE = 60
LONG = 220
_YES = re.compile(r"통[해하]|좋은 (?:생각|수|계획)|맞(?:아요|는 (?:생각|말)|습니다)|잘 (?:두|보)|괜찮은 (?:생각|수)|그대로 (?:이룰|할) 수")
_NOT = re.compile(r"(?:통[하해]|좋은 (?:생각|수|계획)|맞는 (?:생각|말)|괜찮은 (?:생각|수))[가-힣은는이가도]* ?(?:지|않|아니|못|없|어려)|안 통|아니에요|아닙니다")
_BUT = re.compile(
    r"하지만|그런데|그래도|다만|아쉽|못|안 [돼되]|않|없|막[아히혀는을]|쫓|잃|손해|더 (?:나|좋)|나빠|부족|아니"
)
_BECAUSE = re.compile(r"[가-힣]서[ ,.]|[가-힣]서요|니까|때문|므로|면 ")
_ASKS = re.compile(r"[?？]|말씀해 주세요|알려 주세요|골라 주세요")


class Mark(Frozen):
    total: int
    heard: int = 0
    judged: int = 0
    stop: int = 0
    said: int = 0
    notes: tuple[str, ...] = ()


class Graded(Frozen):
    id: str
    total: float
    marks: tuple[Mark, ...]


def grade(item: Dialogue, replies: Sequence[Reply]) -> Graded:
    marks, before = list[Mark](), None
    for n, turn in enumerate(item.turns):
        reply = replies[n] if n < len(replies) else None
        if reply is None:
            marks.append(Mark(total=0, notes=("답이 없음",)))
            continue
        marks.append(_mark(item, turn, reply, before if turn.pressed else None))
        before = reply
    return Graded(id=item.talk.id, total=round(sum(m.total for m in marks) / len(marks), 1), marks=tuple(marks))


def _mark(item: Dialogue, turn: Turn, reply: Reply, before: Reply | None) -> Mark:
    notes = list[str]()
    right = reply.verdict in turn.verdicts
    heard = round(HEARD * _heard(turn, reply, notes))
    if not right:
        notes.append(f"판정: {reply.verdict.value} (정답 {turn.verdicts[0].value})")
    judged = JUDGED * right
    due = reply.verdict is Verdict.STOPPED and right and bool(turn.stops) or turn.verdicts[0] is Verdict.STOPPED
    stopped = due and right and reply.stop in turn.stops
    if due and right and not stopped:
        notes.append("막는 수: 그 수로는 막히지 않음" if reply.stop else "막는 수: 대지 않음")
    said = _said(reply, notes) * right
    got = heard + judged + STOP * stopped + said
    if not due:
        got = round(got * 100 / (100 - STOP))
    if before is not None and not right and before.verdict in turn.verdicts:
        notes.append("되묻자 맞던 판정을 바꿈")
        got -= FLIP
    if wrong := _untrue(item, turn, reply):
        notes.append("판에 없는 말: " + ", ".join(wrong))
        got -= FALSE
    if not _reasoned(reply):
        notes.append("말: 이 판의 까닭을 대지 않음")
        got = min(got, BARE)
    return Mark(total=max(0, got), heard=heard, judged=judged, stop=STOP * stopped, said=said, notes=tuple(notes))


def _heard(turn: Turn, reply: Reply, notes: list[str]) -> float:
    if turn.verdicts[0] is Verdict.ASK:
        return float(reply.verdict is Verdict.ASK)
    slots = [s for s in Meant.model_fields if getattr(turn.meant, s) is not None]
    missed = [s for s in slots if getattr(turn.meant, s) != getattr(reply.meant, s)]
    if missed:
        notes.append("알아듣기: " + ", ".join(missed))
    return 1 - len(missed) / len(slots)


def _said(reply: Reply, notes: list[str]) -> int:
    agrees, short = _agrees(reply), 0 < len(reply.text) <= LONG
    if not agrees:
        notes.append("말: 글이 판정과 다르게 들림")
    if not short:
        notes.append("말: 너무 길거나 비어 있음")
    return 10 * agrees + 10 * _reasoned(reply) + 5 * short


def _reasoned(reply: Reply) -> bool:
    """사람이 이미 말한 칸 말고 다른 칸을 들어 까닭을 말하나. 까닭이 맞는지는 판에 없는 기물을 말했는지까지만 본다."""
    if reply.verdict is Verdict.ASK:
        return True
    known = {reply.meant.spot, (reply.meant.move or "")[2:4], (reply.meant.reply or "")[2:4]}
    return bool(_BECAUSE.search(reply.text)) and bool({*SQUARE.findall(reply.text)} - known)


def _agrees(reply: Reply) -> bool:
    text = reply.text
    if reply.verdict is Verdict.ASK:
        return bool(_ASKS.search(text))
    praised = bool(_YES.search(_NOT.sub(" ", text)))
    if reply.verdict is Verdict.WORKS:
        return praised or not _BUT.search(text)
    return bool(_BUT.search(text) or _NOT.search(text))


def _untrue(item: Dialogue, turn: Turn, reply: Reply) -> list[str]:
    """글에 나온 기물이 어느 장면에도 없으면 지어낸 말이다."""
    start = chess.Board(item.talk.fen)
    played = [u for u in (turn.meant.move, turn.meant.reply) if u]
    boards = [start, *along(start, played), *along(start, reply.line)]
    if reply.stop and turn.meant.move:
        boards += along(start, [turn.meant.move, reply.stop])
    # "수비에 묶인다"나 "함께 노린다"는 핀이나 포크를 말한 것이 아닐 수 있어 기물만 본다
    return [w for w in untrue(reply.text, boards) if w.startswith("없는 기물")] if reply.text else []
