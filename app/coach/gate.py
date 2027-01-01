"""질문을 1층과 2층으로 나눈다.

기준은 하나다: 답을 미리 준비해 둘 수 있는가. 명령, 수 하나의 까닭, "이렇게 두면?", 형세, 낱말 뜻은 1층이 바로 답한다.
내 생각을 말했거나, 견주거나, 일반론을 묻거나, 앞의 답이 모자랐다는 말은 2층으로 보낸다. 규칙이 뜻을 확신하지 못한
질문도 짐작해서 엉뚱하게 답하지 않고 2층으로 보낸다.
"""

from __future__ import annotations

import re

from app.coach import utterance as speech
from app.coach.questions import is_bare
from app.coach.schemas import CoachTool, RouterDecision, RouterInput, SessionMode

# 말의 내용과 상관없이 판이 하는 일
_COMMANDS = (CoachTool.ROLLBACK, CoachTool.COMMIT_MOVE, CoachTool.BARE_MOVE, CoachTool.CONTINUE_LINE)
# 규칙이 확신하지 못해도 말이 짧으면 믿을 만한 판정
_SIMPLE = (CoachTool.EXPLAIN_MISTAKE, CoachTool.EXPLAIN_POSITION, CoachTool.WHAT_IF_MOVE)
_SHORT = 14
_LONG = 45

_TAILORED = re.compile(
    r"쉽게|쉬운\s?말|초보|입문|중급|고급|수준|레이팅|비유|예를\s?들|예시|한마디로|요약|정리해|짧게\s?말"
)
_GENERAL = re.compile(
    r"보통|일반적|항상|언제나|대체로|원칙|이론|오프닝|엔드게임|미들게임|연습|공부|훈련|외우|외워|습관|실전|"
    r"비슷한\s?(?:상황|국면|판|실수|경우)|이런\s?(?:상황|국면|판|실수|경우|식|때)|언제\s|"
    r"(?:어떻게|뭘)\s?(?:하면|해야)\s?.*(?:늘|안\s?놓|알아|찾|보여|피하)|(?:알아|찾아)\s?(?:채|낼|내|볼)"
)
_COMPARES = re.compile(r"보다|둘\s?중|아니면|차이|비교|마찬가지|똑같|같은\s?거\s?아|(?:거나|든)\s.*(?:거나|든)")
_MY_MIND = re.compile(r"려고\s?(?:했|한|둔|그|하)|줄\s?알|생각(?:했|에|으로|인데|이었)|싶었|노렸|(?:걱정|무서)")
_BELIEVED = re.compile(r"줄\s?(?:은\s?)?알았|내\s?생각")  # '나는'이 없어도 내 생각이다
_UNMET = re.compile(r"(?:그게|그\s?말이|그\s?뜻이)\s?아니|내\s?말은|이해가?\s?(?:안|잘)|무슨\s?말|모르겠|납득")
_LEADS_ON = re.compile(r"(?:거든|데|같아|싶어|해\s?줘|봐\s?줘|알려\s?줘)(?:요)?\s*[.!~…]*$")


def wants_conversation(request: RouterInput, rule: RouterDecision, certain: bool) -> str | None:
    """준비한 답이 있더라도 2층으로 보낼 까닭. 없으면 None."""
    text = request.utterance_text.strip()
    if not _open(request):
        return None
    if is_bare(text):
        return "2층의 답에 되물음" if request.last_tool is CoachTool.ASK_TUTOR else None
    asks = _asks(text)
    mine = speech.mentions_me(text) and _MY_MIND.search(text)
    if asks and (mine or _BELIEVED.search(text)):
        return "자기 생각을 말함"  # '안전한 줄 알았는데'의 '알았'은 되돌리라는 말이 아니다
    if (certain and rule.tool in _COMMANDS) or not asks:
        return None
    if _UNMET.search(text):
        return "앞의 답으로는 모자람"
    if _TAILORED.search(text):
        return "맞춘 설명을 바람"
    if _GENERAL.search(text):
        return "이 판 밖의 일반론"
    if _COMPARES.search(text) and rule.tool is not CoachTool.EXPLAIN_MOVE:
        return "견주는 질문"
    return "여러 가지를 함께 물음" if len(text) > _LONG else None


def is_unsure(request: RouterInput, rule: RouterDecision, certain: bool) -> bool:
    """준비한 답을 찾지 못했고 규칙도 뜻을 확신하지 못해, 2층에 물어야 하는가."""
    text = request.utterance_text.strip()
    if certain or is_bare(text) or not _open(request) or not _asks(text):
        return False
    return rule.tool not in _SIMPLE or len(text) > _SHORT


def _open(request: RouterInput) -> bool:
    """대국 중에는 2층을 닫아 둔다. 훈수가 되고, 혼잣말까지 밖으로 나가기 때문이다."""
    return request.tutor and request.mode is SessionMode.REVIEW


def _asks(text: str) -> bool:
    return speech.is_question(text) or _LEADS_ON.search(text) is not None
