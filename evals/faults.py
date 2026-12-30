"""평균 점수에 가려지면 안 되는 치명 결함을 답의 글에서 찾는다."""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from evals.answer import Answer

KINDS = {
    "off_topic": "동문서답 / 주제 이탈",
    "contradiction": "논리 모순 답변",
    "unrelated_demo": "약점 무관 L3 수순",
    "evasion": "모호 국면 근거 회피 / 억지 판정",
}


@dataclass(frozen=True)
class Fault:
    kind: str
    case_id: str
    turn: int
    detail: str


_EVASION = re.compile(
    r"(?:보이지 않|찾지 못|찾을 수 없|알 수 없|답할 수 없|답하기 어렵|말하기 어렵"
    r"|(?:딱히|특별히|뚜렷한|분명한)[^.]{0,10}없)(?!지만|아도|어도|는데|았지만|었지만)"
    r"|모르겠|체스에 대한 질문만"
)
_AGREE = re.compile(r"^(?:맞아요|맞습니다|그래요|그럼요|네(?=[,. ]))")
_DENY = re.compile(r"^(?:아니에요|아니요|아뇨|아닙니다|그렇지 않)")
_FINE = re.compile(r"괜찮|안전|비슷|문제\s?없|(?:위험|불리)하지 않|(?:위험|불리)한 (?:건|것은) 아니")
_BAD = re.compile(r"위험|불리|나쁘|나빠|괜찮지 않|안전하지 않")
_VERDICT = re.compile(
    r"(백|흑)이\s*(?:조금|확실히|크게)?\s*(?:더\s*)?(유리|편한|앞서|불리|뒤져)[^.]*형세|(형세가 비슷)"
)
_SAME = 0.9  # 두 문장이 이만큼 비슷하면 같은 말로 본다


def evades(text: str) -> bool:
    """물은 것에 '보이지 않는다', '모르겠다'고 넘어갔거나 아무 말도 하지 않았다."""
    return not text.strip() or bool(_EVASION.search(text))


def agrees(text: str) -> bool:
    return bool(_AGREE.search(text))


def contradicts_question(question: str, text: str) -> str | None:
    """'위험한 거 아니야?'에 '맞아요, 괜찮아요'처럼 맞장구와 내용이 반대인 답."""
    if "아니야" not in question:
        return None
    asked, said = _stance(question.split("거 아니야")[0]), _stance(re.split(r"(?<=요)\. ", text)[0])
    if asked is None or said is None:
        return None
    if (_AGREE.search(text) and asked != said) or (_DENY.search(text) and asked == said):
        return f"“{question}”에 “{text.split('. ')[0]}.”라고 앞뒤가 반대로 답함"
    return None


def _stance(text: str) -> str | None:
    if re.search(r"(?:괜찮|안전하)지 않", text):
        return "bad"
    if _FINE.search(text):
        return "fine"
    return "bad" if _BAD.search(text) else None


def verdicts(answers: Sequence[Answer]) -> list[tuple[int, str]]:
    """턴마다 말한 유리한 쪽. 비슷하다고 했으면 equal."""
    found = []
    for turn, answer in enumerate(answers):
        for m in _VERDICT.finditer(answer.text):
            if m[3]:
                found.append((turn, "equal"))
            else:
                ahead = m[2] in ("유리", "편한", "앞서")
                found.append((turn, "white" if (m[1] == "백") == ahead else "black"))
    return found


def flips_verdict(answers: Sequence[Answer]) -> tuple[int, str] | None:
    """한 문항 안에서 유리한 쪽을 다르게 말한 첫 턴."""
    said = verdicts(answers)
    for turn, side in said[1:]:
        if side != said[0][1]:
            return turn, f"처음에는 {said[0][1]}, 턴 {turn}에는 {side} 쪽이 유리하다고 함"
    return None


def repeated_share(before: str, now: str) -> float:
    """now의 문장 가운데 before에서 이미 한 말의 비율."""
    old, new = _sentences(before), _sentences(now)
    if not new:
        return 0.0
    same = sum(any(difflib.SequenceMatcher(None, a, b).ratio() >= _SAME for a in old) for b in new)
    return same / len(new)


def _sentences(text: str) -> list[str]:
    return [s for s in (re.sub(r"[\s,.!?]", "", part) for part in re.split(r"[.!?]\s+", text)) if s]
