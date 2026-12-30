"""팩트와 질문을 BeatRunner가 실행할 CoachScript로 바꾼다.

역할을 이렇게 나눈다.
- 규칙 코치: Beat의 개수, 기물 이동, LED, 초안 문장. 엔진 수순에서 그대로 나온다.
- LLM: 초안 문장을 질문에 맞게 다듬는다. 이동과 LED는 바꿀 수 없다.
- 검사기: LLM 문장이 팩트를 벗어나면 한 번 다시 쓰게 하고, 그래도 틀리면 초안을 쓴다.
"""

from __future__ import annotations

import logging
import re

import chess
from pydantic import Field

from app.coach.grounding import FactScope
from app.coach.korean import KIND_KO, SIDE_KO
from app.coach.llm_client import FallbackRuleCoach, LlmClient, LlmError, as_json
from app.coach.narration import MoveView, view_move
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    CoachScript,
    CoachTool,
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
        if (
            self._llm is None
            or not self._llm.enabled
            or request.facts is None
            or request.tool in _FIXED_TOOLS
        ):
            return draft
        scope = FactScope.of(request)
        movers = _movers(request, draft)

        def check(answer: LlmNarration) -> str | None:
            if len(answer.speaks) != len(draft.beats):
                return f"문장이 {len(draft.beats)}개여야 하는데 {len(answer.speaks)}개입니다"
            problems = [
                f"{index + 1}번 문장: {', '.join(found)}"
                for index, text in enumerate(answer.speaks)
                if (found := [*scope.problems(text), *_wrong_mover(text, movers[index])])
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
