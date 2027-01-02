"""발화를 코치 도구로 보내는 라우터.

1. 규칙 필터: 대국 중 체스와 무관한 혼잣말은 LLM 없이 바로 버린다.
2. 규칙 판정: 좌표, 제어어, 손 이동에 연결되는 지시어처럼 확실한 말은 여기서 끝낸다.
3. LLM 판정: 남은 자유 발화만 도구를 고르게 한다. LLM은 수(uci)를 정하지 못하고,
   수는 항상 발화 속 좌표나 손 이동에서 가져온다.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from app.coach import utterance as speech
from app.analyzer.evidence import ConceptId
from app.coach.concept_cards import CARDS, find_concept
from app.coach.gate import is_unsure, wants_conversation
from app.coach.llm_client import (
    FallbackRuleCoach,
    LlmClient,
    LlmError,
    bind_hand,
)
from app.coach.questions import asks_about_shown_move, read_question
from app.coach.review import read_review
from app.coach.schemas import (
    CoachTool,
    DecisionSource,
    Layer,
    RollbackScope,
    RouterDecision,
    RouterInput,
    SessionMode,
)
from app.core.schemas import Schema

logger = logging.getLogger(__name__)

# 'a3 대신 나이트 c3 두면 어때?'에서 묻는 수는 뒤의 것이다
_INSTEAD = re.compile(r"^.*대신(?:에)?\s+(?=.*[A-Ha-h][1-8])")

_MOVE_TOOLS = (CoachTool.WHAT_IF_MOVE, CoachTool.COMMIT_MOVE, CoachTool.BARE_MOVE)

# LLM에게는 레이어를 번호 대신 이름으로 묻는다. 작은 모델은 이름일 때 덜 헷갈린다.
_LAYERS = {
    "MEASURE": Layer.MEASURE,
    "VALUE": Layer.VALUE,
    "CONSEQUENCE": Layer.CONSEQUENCE,
}

_SYSTEM_PROMPT = """\
당신은 체스 복기판의 의도 분류기입니다. 사용자의 한국어 발화에 맞는 도구 하나를 고릅니다.
수를 계산하거나 추천하지 말고, 아래 도구 이름만 고르세요.

- IGNORE: 코치에게 한 말이 아닌 혼잣말
- COMMIT_MOVE: 말한 수를 지금 두겠다는 확정
- BARE_MOVE: 좌표만 말함
- EXPLAIN_POSITION: 지금 누가 유리한지, 형세 전체에 대한 질문
- EXPLAIN_MISTAKE: 방금 둔 수가 왜 나쁜지 질문
- EXPLAIN_MOVE: 방금 보여 준 수가 왜 좋은지, 다른 수보다 나은 점이 무엇인지, 꼭 그 수여야 하는지 질문
- WHAT_IF_MOVE: 어떤 수를 두면 어떻게 되는지 가정하는 질문
- SUGGEST_BEST: 좋은 수나 힌트 요청
- CONTINUE_LINE: 보여 주던 수순의 다음을 요청
- MEASURE: 어떤 특징이 왜 그렇다고 하는지, 용어의 뜻이 무엇인지 질문
- VALUE: 그 특징이 왜 좋거나 나쁜지, 괜찮지 않은지 질문
- CONSEQUENCE: 그대로 두면 어떻게 되는지, 상대가 무엇을 노리는지 질문
- ROLLBACK: 이해했다는 말, 또는 원래 국면으로 되돌리라는 요청
- OUT_OF_SCOPE: 체스와 무관한 질문

topic은 MEASURE, VALUE, CONSEQUENCE일 때 발화가 말하는 개념입니다. 없으면 null로 두세요.
__TOPICS__

출력 형식: {"tool": "도구 이름", "topic": null}""".replace(
    "__TOPICS__",
    ", ".join(f"{concept}={card.name_ko}" for concept, card in CARDS.items()),
)


class LlmRoute(Schema):
    tool: Literal[
        "IGNORE",
        "COMMIT_MOVE",
        "BARE_MOVE",
        "EXPLAIN_POSITION",
        "EXPLAIN_MISTAKE",
        "EXPLAIN_MOVE",
        "WHAT_IF_MOVE",
        "SUGGEST_BEST",
        "CONTINUE_LINE",
        "MEASURE",
        "VALUE",
        "CONSEQUENCE",
        "ROLLBACK",
        "OUT_OF_SCOPE",
    ]
    topic: ConceptId | None = None


def filter_self_talk(request: RouterInput) -> RouterDecision | None:
    """1차 규칙 필터. 버릴 말이면 IGNORE, 더 봐야 하면 None."""
    text = request.utterance_text.strip()
    if not text:
        reason = "빈 발화"
    elif (
        request.mode is SessionMode.PLAY
        and not speech.is_chess_related(text)
        and read_question(request) is None
        and not asks_about_shown_move(request)
    ):
        reason = "좌표, 기물, 제어어가 없는 혼잣말"
    else:
        return None
    return RouterDecision(
        tool=CoachTool.IGNORE, source=DecisionSource.FILTER, reason=reason
    )


class Router:
    def __init__(
        self, llm: LlmClient | None = None, rules: FallbackRuleCoach | None = None
    ) -> None:
        self._llm = llm
        self._rules = rules if rules is not None else FallbackRuleCoach()

    async def route(self, request: RouterInput) -> RouterDecision:
        if ignored := filter_self_talk(request):
            return ignored
        if instead := _INSTEAD.match(request.utterance_text):
            asked_move = request.utterance_text[instead.end() :]
            request = request.model_copy(update={"utterance_text": asked_move})
        verdict = self._rules.route(request)
        rule, certain = verdict.decision, verdict.certain
        # '초보자한테 말하듯 상대 의도를 알려 줘'처럼, 준비한 글이 있어도 그대로 답할 수 없는 말이 먼저다
        if why := wants_conversation(request, rule, certain):
            return _to_tutor(why)
        if asked := _reviews(request, rule):
            return asked
        if is_unsure(request, rule, certain):
            return _to_tutor("규칙이 뜻을 확신하지 못함")
        if verdict.certain or self._llm is None or not self._llm.enabled:
            return verdict.decision
        try:
            answer = await self._llm.complete_json(_prompt(request), LlmRoute, max_tokens=48)
        except LlmError as exc:
            logger.info("LLM 라우팅 실패, 규칙 판정을 사용합니다: %s", exc)
            return verdict.decision
        return _merge(request, answer, verdict.decision)


def _to_tutor(why: str) -> RouterDecision:
    return RouterDecision(tool=CoachTool.ASK_TUTOR, source=DecisionSource.RULE, reason=why)


def _reviews(request: RouterInput, rule: RouterDecision) -> RouterDecision | None:
    """미리 준비한 복기로 답할 말. 대국 중에는 복기를 시작하자는 말만 받는다."""
    if request.review is None:
        return None
    if request.mode is SessionMode.PLAY and rule.target_mode is not SessionMode.REVIEW:
        return None
    asked = read_review(request.utterance_text, request.review)
    if asked is None:
        return None
    return RouterDecision(
        tool=CoachTool.REVIEW,
        review=asked,
        source=DecisionSource.RULE,
        reason="미리 준비한 복기",
    )


def _prompt(request: RouterInput) -> list[dict[str, str]]:
    hand = request.recent_hand_move
    context = [
        f"모드: {'대국 중' if request.mode is SessionMode.PLAY else '복기 중'}",
        f"방금 손으로 옮긴 수: {hand.uci if hand is not None else '없음'}",
        f"방금 한 설명: {_topic(request)}",
        f"발화: {request.utterance_text}",
    ]
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(context)},
    ]


def _topic(request: RouterInput) -> str:
    if request.context_concept is not None:
        return CARDS[request.context_concept].name_ko
    if request.context_layer is not None:
        return "형세"
    return "수 시연" if request.last_tool is not None else "없음"


def _merge(request: RouterInput, answer: LlmRoute, rule: RouterDecision) -> RouterDecision:
    """LLM이 고른 도구에 규칙으로 찾은 수나 개념을 붙인다."""
    if answer.tool in _LAYERS:
        return _layered(request, _LAYERS[answer.tool], answer.topic, rule)
    tool = CoachTool(answer.tool)
    if tool is rule.tool:
        return rule.model_copy(update={"source": DecisionSource.LLM})
    if tool in _MOVE_TOOLS:
        # 좌표를 말했다면 규칙이 이미 확실하게 판정했다. 여기서 쓸 수 있는 수는 손 이동뿐이다.
        if tool is CoachTool.WHAT_IF_MOVE and request.recent_hand_move is not None:
            return bind_hand(request, "LLM 판정과 최근 손 이동", DecisionSource.LLM)
        return rule
    return RouterDecision(
        tool=tool,
        layer=Layer.DIAGNOSIS if tool is CoachTool.EXPLAIN_POSITION else None,
        rollback_scope=RollbackScope.ANCHOR if tool is CoachTool.ROLLBACK else None,
        source=DecisionSource.LLM,
        reason="LLM 판정",
    )


def _layered(
    request: RouterInput, layer: Layer, topic: ConceptId | None, rule: RouterDecision
) -> RouterDecision:
    """개념은 발화에 있는 말, 직전 설명, LLM의 답 순서로 믿는다."""
    named = find_concept(request.utterance_text)
    concept = rule.concept_id or (named[0] if named else None) or request.context_concept or topic
    if concept is None and request.context_layer is None and layer is not Layer.CONSEQUENCE:
        # 무엇을 묻는지 정해지지 않았다. 형세부터 말하면 다음 질문이 이어진다.
        layer = Layer.DIAGNOSIS
    tool = CoachTool.EXPLAIN_POSITION if layer is Layer.DIAGNOSIS else CoachTool.EXPLAIN_LAYER
    return RouterDecision(
        tool=tool,
        layer=layer,
        concept_id=concept,
        file=rule.file,
        source=DecisionSource.LLM,
        reason="LLM 판정",
    )
