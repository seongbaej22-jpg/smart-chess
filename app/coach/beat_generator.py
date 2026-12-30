"""팩트와 질문을 BeatRunner가 실행할 CoachScript로 바꾼다.

역할을 이렇게 나눈다.
- 규칙 코치: Beat의 개수, 기물 이동, LED, 초안 문장. 엔진 수순에서 그대로 나온다.
- LLM: 초안 문장을 질문에 맞게 다듬는다. 이동과 LED는 바꿀 수 없다.
- 검사기: LLM 문장이 팩트를 벗어나면 한 번 다시 쓰게 하고, 그래도 틀리면 초안을 쓴다.

형세 설명(레이어 0~3)은 그 레이어의 카드 필드와 수치만 LLM에 보여 준다. 초안에 없는 칸, 기물,
숫자, 주장이 들어간 문장은 그 Beat만 초안으로 되돌린다.
"""

from __future__ import annotations

import json
import logging
import re

import chess
from pydantic import Field

from app.coach.concept_cards import CARDS
from app.coach.grounding import FactScope, unfaithful
from app.coach.korean import KIND_KO, SIDE_KO
from app.coach.layers import CLOSING_LINE
from app.coach.llm_client import FallbackRuleCoach, LlmClient, LlmError, as_json
from app.coach.moves import MoveView, view_move
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    CoachScript,
    CoachTool,
    Layer,
    LayeredHighlight,
    ScriptSource,
)
from app.core.schemas import (
    AnalysisFactBundle,
    Beat,
    IllegalMoveFact,
    MoveAction,
    Schema,
)

logger = logging.getLogger(__name__)

# 정해진 문장이면 충분하고 바로 답해야 하는 도구. LLM을 부르지 않는다.
_FIXED_TOOLS = (CoachTool.COMMIT_MOVE, CoachTool.BARE_MOVE, CoachTool.OUT_OF_SCOPE)
_LAYER_TOOLS = (CoachTool.EXPLAIN_POSITION, CoachTool.EXPLAIN_LAYER)
_LAYER_NAMES = {
    Layer.DIAGNOSIS: "진단(누가 얼마나 유리한지)",
    Layer.MEASURE: "측정(판에서 센 수치)",
    Layer.VALUE: "가치(왜 중요한지, 비유와 원리)",
    Layer.CONSEQUENCE: "결과(그대로 두면 벌어지는 일)",
}
_SUBJECT = re.compile(r"(백|흑)(?:이|은)\s")

SYSTEM_PROMPT = f"""\
당신은 실물 체스판에서 말로 설명하는 한국어 체스 코치입니다.
입력으로 검증된 팩트 JSON과 Beat별 초안 문장을 받습니다. 각 초안을 사용자의 질문에 맞게 다듬으세요.

반드시 지킬 원칙:
1. 팩트 JSON에 없는 기물, 칸, 전술, 수를 절대 지어내지 마세요. 모르면 초안을 그대로 쓰세요.
2. 문장 하나는 Beat 하나입니다. 반드시 한 문장, {MIN_SPEAK_CHARS}~{MAX_SPEAK_CHARS}자로 짧게 끊으세요.
   기물이 움직이는 동안 읽히므로 그 Beat의 이동과 맞는 내용만 말하세요.
3. Beat의 개수와 순서를 바꾸지 마세요. 한국어 존댓말(~해요)만 쓰세요.

출력 형식: {{"speaks": ["첫 Beat 문장", "둘째 Beat 문장"]}}"""


LAYER_PROMPT = f"""\
당신은 초보자에게 실물 체스판으로 설명하는 한국어 체스 코치입니다.
레이어 자료와 Beat별 초안 문장을 받습니다. 초안을 더 쉽고 자연스러운 말로 다듬으세요.

반드시 지킬 원칙:
1. 자료와 초안에 없는 칸, 기물, 숫자, 전술을 절대 넣지 마세요. 초안의 뜻을 바꾸지 마세요.
2. 문장 하나는 Beat 하나입니다. 반드시 한 문장, {MIN_SPEAK_CHARS}~{MAX_SPEAK_CHARS}자로 쓰세요.
3. Beat의 개수와 순서를 바꾸지 마세요. 한국어 존댓말(~해요)만 쓰세요. 고칠 것이 없으면 그대로 쓰세요.

출력 형식: {{"speaks": ["첫 Beat 문장", "둘째 Beat 문장"]}}"""


class LlmNarration(Schema):
    speaks: tuple[str, ...] = Field(min_length=1, max_length=12)


class BeatGenerator:
    def __init__(
        self, llm: LlmClient | None = None, rules: FallbackRuleCoach | None = None
    ) -> None:
        self._llm = llm
        self._rules = rules if rules is not None else FallbackRuleCoach()

    async def generate(self, request: BeatRequest) -> CoachScript:
        draft = self._rules.script(request)
        if self._llm is None or not self._llm.enabled or request.tool in _FIXED_TOOLS:
            return draft
        if request.tool in _LAYER_TOOLS and (request.diagnosis or request.concept):
            return await self._polish_layer(self._llm, request, draft)
        if request.facts is None:
            return draft
        scope = FactScope.of(request)
        movers = _movers(request, draft)

        def problems_of(index: int, text: str) -> list[str]:
            return [*scope.problems(text), *_wrong_mover(text, movers[index])]

        def check(answer: LlmNarration) -> str | None:
            if len(answer.speaks) != len(draft.beats):
                return f"문장이 {len(draft.beats)}개여야 하는데 {len(answer.speaks)}개입니다"
            problems = [
                f"{index + 1}번 문장: {', '.join(found)}"
                for index, text in enumerate(answer.speaks)
                if (found := problems_of(index, text))
            ]
            return "; ".join(problems[:4]) or None

        try:
            answer = await self._llm.complete_json(
                _prompt(request, request.facts, draft, movers), LlmNarration, check=check
            )
        except LlmError as exc:
            logger.info("LLM 해설을 쓰지 않습니다: %s", exc)
            return draft
        beats = tuple(
            beat.model_copy(update={"speak": text})
            for beat, text in zip(draft.beats, answer.speaks, strict=True)
        )
        return draft.model_copy(update={"beats": beats, "source": ScriptSource.LLM})


    async def _polish_layer(
        self, llm: LlmClient, request: BeatRequest, draft: CoachScript
    ) -> CoachScript:
        """레이어 설명을 다듬는다. 뜻이 달라진 문장은 그 Beat만 초안을 쓴다."""
        targets = [index for index, beat in enumerate(draft.beats) if _rewordable(beat)]

        def check(answer: LlmNarration) -> str | None:
            if len(answer.speaks) == len(targets):
                return None
            return f"문장이 {len(targets)}개여야 하는데 {len(answer.speaks)}개입니다"

        prompt = _layer_prompt(request, [draft.beats[index].speak for index in targets])
        try:
            answer = await llm.complete_json(prompt, LlmNarration, check=check)
        except LlmError as exc:
            logger.info("LLM 해설을 쓰지 않습니다: %s", exc)
            return draft
        beats = list(draft.beats)
        for index, text in zip(targets, answer.speaks, strict=True):
            if problems := unfaithful(text, beats[index].speak):
                logger.info("초안을 씁니다: %s (%s)", text, ", ".join(problems))
            else:
                beats[index] = beats[index].model_copy(update={"speak": text})
        source = ScriptSource.RULE if tuple(beats) == draft.beats else ScriptSource.LLM
        return draft.model_copy(update={"beats": tuple(beats), "source": source})


def _rewordable(beat: Beat) -> bool:
    """수를 읽는 문장과 되돌리는 법은 정해진 말 그대로가 정확하고, 답도 빨라진다."""
    names_move = beat.highlight is not None and not isinstance(beat.highlight, LayeredHighlight)
    return beat.board_action is None and not names_move and beat.speak != CLOSING_LINE


def _layer_prompt(request: BeatRequest, speaks: list[str]) -> list[dict[str, str]]:
    """지금 레이어의 자료만 넣는다. 다른 레이어의 내용이 섞이면 답이 길어지고 뜻이 흐려진다."""
    lines = [
        f"질문: {request.question or '(없음)'}",
        f"레이어: {_LAYER_NAMES[request.layer]}",
    ]
    if request.concept is not None:
        card = CARDS[request.concept]
        lines.append(f"개념: {card.name_ko}")
        match request.layer:
            case Layer.MEASURE:
                lines.append(f"측정 기준: {card.layer1_measure.criterion}")
            case Layer.VALUE:
                value = card.layer2_value
                lines.append(f"비유: {value.analogy} 원리: {value.principle}")
                lines.append(f"오해 풀이: {value.misconception}")
            case Layer.CONSEQUENCE:
                lines.append(f"결과: {card.layer3_consequence.template}")
    if request.layer is Layer.MEASURE and request.evidence is not None:
        metrics = json.dumps(request.evidence.layer1_evidence.metrics)
        lines.append(f"수치: {metrics}")
    lines.append("Beat 초안:")
    lines += [f"{index}. {speak}" for index, speak in enumerate(speaks, start=1)]
    lines.append(f"문장을 정확히 {len(speaks)}개 출력하세요.")
    return [
        {"role": "system", "content": LAYER_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _movers(request: BeatRequest, draft: CoachScript) -> list[MoveView | None]:
    """Beat마다 움직이는 기물. 이동이 없으면 None."""
    facts = request.facts
    if not isinstance(facts, AnalysisFactBundle):
        return [None] * len(draft.beats)
    board = chess.Board(facts.fen_before)
    if not _moves_first(draft, facts.move):
        board.push(chess.Move.from_uci(facts.move))  # 분석한 수가 이미 판에 놓여 있다
    views: list[MoveView | None] = []
    for beat in draft.beats:
        view = None
        if isinstance(beat.board_action, MoveAction):
            view = view_move(board, beat.board_action.uci)
            board = view.after
        views.append(view)
    return views


def _moves_first(draft: CoachScript, uci: str) -> bool:
    first = next((b.board_action for b in draft.beats if b.board_action is not None), None)
    return isinstance(first, MoveAction) and first.uci == uci


def _wrong_mover(text: str, view: MoveView | None) -> list[str]:
    """기물이 움직이는 Beat에서 다른 진영이 둔다고 말하는지 본다."""
    if view is None:
        return []
    side = SIDE_KO[view.side]
    subjects = _SUBJECT.findall(text)
    return [f"이 Beat에서 두는 쪽은 {side}"] if subjects and side not in subjects else []


def _prompt(
    request: BeatRequest,
    facts: AnalysisFactBundle | IllegalMoveFact,
    draft: CoachScript,
    movers: list[MoveView | None],
) -> list[dict[str, str]]:
    # FEN은 작은 모델이 잘못 읽어 환각의 원인이 되므로 넣지 않는다.
    hidden = {"fen", "fen_before", "fen_after", "classic_eval_breakdown"}
    lines = [
        f"질문: {request.question or '(없음)'}",
        f"팩트 JSON: {as_json(_trim(facts), hidden)}",
        "Beat 초안:",
    ]
    for index, (beat, view) in enumerate(zip(draft.beats, movers, strict=True), start=1):
        lines.append(f"{index}. [{_action(beat, view)}] {beat.speak}")
    lines.append(f"문장을 정확히 {len(draft.beats)}개 출력하세요.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _trim(facts: AnalysisFactBundle | IllegalMoveFact) -> AnalysisFactBundle | IllegalMoveFact:
    """단정하면 안 되는 전술과 위협은 LLM에 보여 주지 않는다."""
    if isinstance(facts, IllegalMoveFact):
        return facts
    threat = facts.null_move_threat
    return facts.model_copy(
        update={
            "tactics": tuple(t for t in facts.tactics if t.realized),
            "null_move_threat": threat if threat and threat.is_serious else None,
            "best_moves": facts.best_moves[:1],
        }
    )


def _action(beat: Beat, view: MoveView | None) -> str:
    if view is not None:
        text = f"{SIDE_KO[view.side]} {KIND_KO[view.kind]} {view.src}→{view.dst}"
        return f"{text}, {KIND_KO[view.captured]} 잡음" if view.captured else text
    return "기물을 원위치로 되돌림" if beat.board_action is not None else "이동 없음"
