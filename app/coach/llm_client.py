"""로컬 LLM(OpenAI 호환 API) 클라이언트와, LLM 없이 동작하는 규칙 코치.

Ollama와 llama.cpp 서버는 모두 /v1/chat/completions에서 response_format의 JSON 스키마를
받는다. 그래도 작은 모델은 형식을 어길 수 있어 결과를 항상 다시 검증한다.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Literal, Self, TypeVar

import chess
import httpx
from pydantic import BaseModel, ValidationError

from app.coach import utterance as speech
from app.coach.narration import narrate
from app.coach.questions import (
    LayerQuestion,
    asks_about_shown_move,
    asks_about_told_move,
    read_question,
)
from app.coach.schemas import (
    Actor,
    BeatRequest,
    CoachScript,
    CoachTool,
    DecisionSource,
    Layer,
    RollbackScope,
    RouterDecision,
    RouterInput,
    ScriptSource,
    SessionMode,
)
from app.core.schemas import Side, UciMove

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:3b"
MAX_ATTEMPTS = 2  # 첫 시도 + 자동 재시도 1회

ChatMessage = Mapping[str, str]


class LlmError(RuntimeError):
    pass


class LlmUnavailableError(LlmError):
    """서버에 연결할 수 없거나 모델이 응답하지 못한다."""


class LlmOutputError(LlmError):
    """재시도까지 했지만 쓸 수 있는 JSON을 받지 못했다."""


@dataclass(frozen=True)
class LlmConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    mode: Literal["auto", "mock"] = "auto"
    connect_timeout_s: float = 1.5
    response_timeout_s: float = 30.0
    # 서버가 없을 때 질문마다 연결을 기다리지 않도록 이 시간 동안은 바로 포기한다
    retry_after_s: float = 30.0
    # 해설 문장은 규칙 코치가 바로 만들고, LLM은 알아듣기 어려운 말을 읽는 데만 쓴다(사용자 결정).
    # True면 LLM이 문장도 다듬는다. 3B 모델로는 답마다 4~7초가 더 걸리고 문장은 나아지지 않았다.
    rewrite: bool = False

    @classmethod
    def from_env(cls) -> LlmConfig:
        mode = os.environ.get("LLM_MODE", "auto").strip().lower()
        return cls(
            base_url=os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL,
            model=os.environ.get("LLM_MODEL") or DEFAULT_MODEL,
            mode="mock" if mode == "mock" else "auto",
            rewrite=os.environ.get("LLM_REWRITE", "off").strip().lower() in ("on", "1", "true"),
        )


class LlmClient:
    def __init__(
        self,
        config: LlmConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config if config is not None else LlmConfig.from_env()
        self._clock = clock
        self._down_until = 0.0
        self.online = False  # 마지막 통신이 성공했으면 True. 화면 표시에 쓴다
        self._http = httpx.AsyncClient(
            base_url=self.config.base_url.rstrip("/") + "/",
            timeout=httpx.Timeout(
                self.config.response_timeout_s, connect=self.config.connect_timeout_s
            ),
            transport=transport,
            trust_env=False,  # 로컬 서버이므로 시스템 프록시를 거치지 않는다
        )

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    @property
    def enabled(self) -> bool:
        """지금 LLM을 불러 볼 만하면 True. mock이거나 방금 연결에 실패했으면 False."""
        return self.config.mode != "mock" and self._clock() >= self._down_until

    async def probe(self) -> bool:
        """서버가 떠 있고 모델이 설치돼 있는지 확인한다."""
        if self.config.mode == "mock":
            return False
        try:
            response = await self._http.get("models")
            response.raise_for_status()
            models = [entry["id"] for entry in response.json()["data"]]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            self._mark_down(f"연결 실패: {exc}")
            return False
        if self.config.model not in models:
            self._mark_down(f"모델이 없습니다: {self.config.model}")
            return False
        self._down_until = 0.0
        self.online = True
        return True

    async def complete_json(
        self,
        messages: Sequence[ChatMessage],
        output: type[T],
        *,
        check: Callable[[T], str | None] | None = None,
        max_tokens: int = 512,
    ) -> T:
        """output 스키마에 맞는 JSON을 받는다. 어긋나면 이유를 알려 주고 한 번 더 요청한다.

        check는 스키마로 표현할 수 없는 조건을 검사해 문제를 문장으로 돌려준다.
        """
        if not self.enabled:
            raise LlmUnavailableError("LLM을 쓰지 않거나 연결할 수 없습니다")
        history = list(messages)
        problem = ""
        for _ in range(MAX_ATTEMPTS):
            text = await self._chat(history, output, max_tokens)
            try:
                value = output.model_validate_json(_strip_fence(text))
            except ValidationError as exc:
                problem = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'JSON'}: {e['msg']}"
                    for e in exc.errors()[:3]
                )
            else:
                found = check(value) if check is not None else None
                if found is None:
                    return value
                problem = found
            logger.info("LLM 출력 거부: %s", problem)
            history += [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": f"방금 출력은 사용할 수 없습니다. 문제: {problem}\n고쳐서 JSON만 다시 출력하세요.",
                },
            ]
        raise LlmOutputError(problem)

    async def _chat(
        self, messages: Sequence[ChatMessage], output: type[BaseModel], max_tokens: int
    ) -> str:
        body = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": output.__name__,
                    "strict": True,
                    "schema": output.model_json_schema(),
                },
            },
        }
        try:
            response = await self._http.post("chat/completions", json=body)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            self._mark_down(str(exc) or type(exc).__name__)
            raise LlmUnavailableError(f"LLM 호출 실패: {exc}") from exc
        self.online = True
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LlmOutputError("OpenAI 호환 응답이 아닙니다") from exc
        return content if isinstance(content, str) else ""

    def _mark_down(self, reason: str) -> None:
        logger.warning("LLM을 쓸 수 없어 규칙 코치로 대신합니다: %s", reason)
        self._down_until = self._clock() + self.config.retry_after_s
        self.online = False


def _strip_fence(text: str) -> str:
    """스키마를 무시하고 ```json 블록으로 감싼 출력도 받아 준다."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").removeprefix("json").strip()
    return stripped


def as_json(model: BaseModel, exclude: set[str] | None = None) -> str:
    """프롬프트에 넣을 짧은 JSON. 작은 모델의 문맥을 아끼려고 빈 값은 뺀다."""
    data = model.model_dump(mode="json", exclude=exclude, exclude_none=True)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# --- 규칙 코치 ------------------------------------------------------------------

_BACK_TO_START = re.compile(r"리셋|초기화|처음부터(?!.*보여)|처음으로")
_STEP_BACK = re.compile(r"취소|무르|물러(?!서|나|날)|한\s?수\s?뒤로|한\s?단계|이전으로")
_BACK_TO_ANCHOR = re.compile(
    r"알겠|알았|이해했|이해됐|원래대로|원위치|원래\s?국면|돌아가|되돌|그만|됐어"
)
_TO_REVIEW = re.compile(r"복기")
_TO_PLAY = re.compile(r"대국|(?:다시|계속|이어서|마저)\s?두")
_SUGGEST = re.compile(
    r"힌트|추천|최선|최고의\s?수|좋은\s?수|정답|어떻게\s?(?:두|둬|막|지키|지켜|버티|버텨|해야)|"
    r"(?:뭐|뭘|무엇을|어디|어디에|어디다)\s?(?:두|둬|둘)|(?:뭐|뭘)가?\s?(?:제일|가장)?\s?좋"
)
_CONTINUE = re.compile(
    r"그\s?다음|다음\s?수|다음은|다음엔|이어서|계속|더\s?보여|그\s?뒤|그러고\s?나|그래서\s?어떻"
)
_MISTAKE = re.compile(
    r"실수|블런더|잘못|뭐가\s?문제|무슨\s?문제|왜\s.*(?:나빠|나쁜|안\s?좋|졌|별로)|왜\s?졌"
)
_POSITION = re.compile(
    r"설명|분석|형세|유리|불리|누가\s?이기|상황|평가|국면|포지션|(?:지금|여기|판)\s.*어때"
)
_EXPLICIT_COMMIT = re.compile(r"확정|결정|착수")
_ABOUT_MOVE = re.compile(r"(?:할|둘|갈|잡을)\s?수|안\s?돼|안\s?되|되나|가능|괜찮|두면|하면")


@dataclass(frozen=True)
class RuleVerdict:
    decision: RouterDecision
    # 규칙만으로 확실한 판정이면 True. False면 LLM이 있을 때 다시 물어본다.
    certain: bool


class FallbackRuleCoach:
    """LLM을 대신하는 결정론적 코치.

    같은 입력에는 항상 같은 판정과 같은 해설을 낸다. LLM이 있을 때도 기물 이동과 LED,
    그리고 LLM 문장이 거부됐을 때의 해설은 여기서 나온다.
    """

    def route(self, request: RouterInput) -> RuleVerdict:
        text = request.utterance_text.strip()
        board = chess.Board(request.current_board_fen)
        question = speech.is_question(text)
        hand = request.recent_hand_move
        reviewing = request.mode is SessionMode.REVIEW
        squares = speech.squares_in(text)
        if reviewing and hand is not None and question and squares:
            # 방금 옮긴 칸을 좌표로도 말한 질문. 그 수는 이미 판에 놓여 있다.
            if squares <= {hand.uci[:2], hand.uci[2:4]} and hand.uci[2:4] in squares:
                return RuleVerdict(bind_hand(request, "손 이동과 같은 좌표"), certain=True)
        if asks_about_told_move(text) and (told := self._told_move(text, request)):
            return told
        mention, actor = self._find_move(text, board, request)
        named = mention is not None

        if reviewing and not named and not question and _TO_PLAY.search(text):
            return _sure(
                CoachTool.ROLLBACK,
                "대국으로 돌아가기",
                rollback_scope=RollbackScope.ANCHOR,
                target_mode=SessionMode.PLAY,
            )
        if not named and (scope := _rollback_scope(text)):
            return _sure(CoachTool.ROLLBACK, "되돌리기 표현", rollback_scope=scope)
        if not named and asks_about_shown_move(request):
            return _sure(CoachTool.EXPLAIN_MOVE, "방금 말한 수의 까닭을 물음")
        asked = read_question(request)
        if asked is not None and (not named or asked.overrides_move):
            return _from_question(asked)
        if _TO_REVIEW.search(text):
            return _sure(
                CoachTool.EXPLAIN_POSITION,
                "복기 요청",
                target_mode=None if reviewing else SessionMode.REVIEW,
            )
        if _SUGGEST.search(text):
            return _sure(CoachTool.SUGGEST_BEST, "추천 요청")
        if not named and _CONTINUE.search(text):
            return _sure(CoachTool.CONTINUE_LINE, "다음 수순 요청")

        if mention is not None:
            return self._route_move(request, mention, actor, question)
        if squares and (speech.is_commit(text) or (question and _ABOUT_MOVE.search(text))):
            # 좌표를 말했지만 그 수를 찾지 못했다. 다른 수로 짐작하면 안 된다.
            return _sure(CoachTool.BARE_MOVE, "말한 수를 둘 수 있는 기물이 없음")
        if speech.is_commit(text) and not question:
            return RuleVerdict(
                _decide(
                    CoachTool.COMMIT_MOVE,
                    "확정 표현",
                    actor=Actor.ME,
                    uci=hand.uci if hand is not None and hand.legal else None,
                    from_hand=hand is not None and hand.legal,
                ),
                certain=_EXPLICIT_COMMIT.search(text) is not None,
            )
        if reviewing and hand is not None and not squares and question and speech.is_deictic(text):
            return RuleVerdict(bind_hand(request, "지시어를 최근 손 이동에 연결"), certain=True)
        if _MISTAKE.search(text):
            return RuleVerdict(_decide(CoachTool.EXPLAIN_MISTAKE, "실수 질문"), certain=False)
        if _POSITION.search(text):
            return RuleVerdict(_decide(CoachTool.EXPLAIN_POSITION, "국면 질문"), certain=False)
        if reviewing and hand is not None and not squares and _ABOUT_MOVE.search(text):
            return RuleVerdict(bind_hand(request, "손 이동 직후의 질문"), certain=False)
        if reviewing and question and speech.is_deictic(text):
            # 가리키는 수를 알 수 없다. 짐작하지 않고 다시 물어보게 한다.
            return RuleVerdict(
                _decide(CoachTool.WHAT_IF_MOVE, "지시어가 가리키는 손 이동이 없음"), certain=False
            )
        if reviewing and question and speech.is_chess_related(text):
            return RuleVerdict(_decide(CoachTool.EXPLAIN_POSITION, "체스 질문"), certain=False)
        if reviewing and question:
            return RuleVerdict(_decide(CoachTool.OUT_OF_SCOPE, "체스와 무관한 질문"), certain=False)
        return RuleVerdict(_decide(CoachTool.IGNORE, "코치에게 한 말이 아님"), certain=False)

    def script(self, request: BeatRequest) -> CoachScript:
        """팩트만으로 만든 해설. 불법 수면 반박 수순 없이 이유와 원위치 복귀만 담는다."""
        return CoachScript(
            tool=request.tool, source=ScriptSource.RULE, beats=narrate(request)
        )

    # --- 내부 ---

    def _told_move(self, text: str, request: RouterInput) -> RuleVerdict | None:
        """수를 보여 준 뒤 좌표로 물은 까닭. 판이 나아갔어도 그 수를 두기 전 국면에서 읽는다."""
        if request.shown_move is None or request.recent_hand_move is not None:
            return None
        fen = request.shown_fen or request.current_board_fen
        board = chess.Board(fen)
        found = speech.find_move(text, board)
        if found is None or found.uci is None:
            return None
        actor = _actor(Side.WHITE if board.turn else Side.BLACK, request.user_side)
        if found.uci == request.shown_move:
            return _sure(CoachTool.EXPLAIN_MOVE, "방금 보여 준 수의 까닭을 물음", actor=actor)
        if request.shown_fen is None or request.shown_fen == request.current_board_fen:
            return None
        if chess.Move.from_uci(found.uci) not in board.legal_moves:
            return None
        verdict = _sure(
            CoachTool.WHAT_IF_MOVE, "보여 준 수 대신 둘 수를 물음", actor=actor, uci=found.uci
        )
        return RuleVerdict(verdict.decision.model_copy(update={"from_shown": True}), certain=True)

    def _find_move(
        self, text: str, board: chess.Board, request: RouterInput
    ) -> tuple[speech.MoveMention | None, Actor]:
        """둘 차례인 쪽의 수로 먼저 읽고, 안 되면 반대쪽이 두는 것으로 읽는다."""
        turn_actor = _actor(request.turn, request.user_side)
        other_actor = Actor.OPPONENT if turn_actor is Actor.ME else Actor.ME
        wanted = turn_actor
        if speech.mentions_opponent(text):
            wanted = Actor.OPPONENT
        elif speech.mentions_me(text):
            wanted = Actor.ME
        views = {turn_actor: board}
        if not board.is_check():
            passed = board.copy(stack=False)
            passed.push(chess.Move.null())
            views[other_actor] = passed
        for actor in dict.fromkeys((wanted, turn_actor, other_actor)):
            if actor in views and (found := speech.find_move(text, views[actor])):
                return found, actor
        return None, wanted

    def _route_move(
        self,
        request: RouterInput,
        mention: speech.MoveMention,
        actor: Actor,
        question: bool,
    ) -> RuleVerdict:
        text = request.utterance_text
        if mention.uci is None:
            return _sure(
                CoachTool.BARE_MOVE,
                "갈 수 있는 기물이 여럿",
                actor=actor,
                candidates=mention.candidates,
            )

        def sure(tool: CoachTool, reason: str) -> RuleVerdict:
            return _sure(tool, reason, actor=actor, uci=mention.uci)

        if speech.is_commit(text) and not question:
            return sure(CoachTool.COMMIT_MOVE, "좌표와 확정 표현")
        if mention.bare:
            return sure(CoachTool.BARE_MOVE, "좌표만 말함")
        if request.mode is SessionMode.PLAY and speech.is_musing(text):
            return _sure(CoachTool.IGNORE, "망설이는 혼잣말")
        if request.mode is SessionMode.REVIEW or speech.is_direct_question(text):
            return sure(CoachTool.WHAT_IF_MOVE, "좌표로 가정한 질문")
        return RuleVerdict(_decide(CoachTool.IGNORE, "수를 언급한 혼잣말"), certain=False)


def bind_hand(
    request: RouterInput, reason: str, source: DecisionSource = DecisionSource.RULE
) -> RouterDecision:
    """최근 손 이동을 '가정한 수'로 묶는다. 합법인지는 팩트 추출기가 판정한다."""
    hand = request.recent_hand_move
    if hand is None:
        raise ValueError("최근 손 이동이 없습니다")
    if speech.mentions_opponent(request.utterance_text):
        actor = Actor.OPPONENT
    elif speech.mentions_me(request.utterance_text):
        actor = Actor.ME
    else:
        side = Side.WHITE if hand.piece.isupper() else Side.BLACK
        actor = _actor(side, request.user_side)
    return RouterDecision(
        tool=CoachTool.WHAT_IF_MOVE,
        actor=actor,
        uci=hand.uci,
        from_hand=True,
        source=source,
        reason=reason,
    )


def _from_question(asked: LayerQuestion) -> RuleVerdict:
    diagnosis = asked.layer is Layer.DIAGNOSIS
    decision = RouterDecision(
        tool=CoachTool.EXPLAIN_POSITION if diagnosis else CoachTool.EXPLAIN_LAYER,
        actor=asked.actor,
        layer=asked.layer,
        concept_id=asked.concept,
        piece=asked.piece,
        square=asked.square,
        file=asked.file,
        challenge=asked.challenge,
        more=asked.more,
        source=DecisionSource.RULE,
        reason=asked.reason,
    )
    return RuleVerdict(decision, certain=asked.certain)


def _rollback_scope(text: str) -> RollbackScope | None:
    # '알겠는데 왜 안 돼?'나 '무를까'는 되돌리라는 말이 아니다.
    if "?" in text or re.search(r"왜|어떻|뭐", text) or speech.is_musing(text):
        return None
    if _BACK_TO_START.search(text):
        return RollbackScope.START
    if _STEP_BACK.search(text):
        return RollbackScope.STEP
    if _BACK_TO_ANCHOR.search(text):
        return RollbackScope.ANCHOR
    return None


def _actor(side: Side, user_side: Side) -> Actor:
    return Actor.ME if side is user_side else Actor.OPPONENT


def _decide(
    tool: CoachTool,
    reason: str,
    *,
    actor: Actor | None = None,
    uci: UciMove | None = None,
    candidates: tuple[UciMove, ...] = (),
    from_hand: bool = False,
    rollback_scope: RollbackScope | None = None,
    target_mode: SessionMode | None = None,
) -> RouterDecision:
    return RouterDecision(
        tool=tool,
        actor=actor,
        uci=uci,
        candidates=candidates,
        from_hand=from_hand,
        rollback_scope=rollback_scope,
        target_mode=target_mode,
        layer=Layer.DIAGNOSIS if tool is CoachTool.EXPLAIN_POSITION else None,
        source=DecisionSource.RULE,
        reason=reason,
    )


def _sure(
    tool: CoachTool,
    reason: str,
    *,
    actor: Actor | None = None,
    uci: UciMove | None = None,
    candidates: tuple[UciMove, ...] = (),
    rollback_scope: RollbackScope | None = None,
    target_mode: SessionMode | None = None,
) -> RuleVerdict:
    decision = _decide(
        tool,
        reason,
        actor=actor,
        uci=uci,
        candidates=candidates,
        rollback_scope=rollback_scope,
        target_mode=target_mode,
    )
    return RuleVerdict(decision, certain=True)
