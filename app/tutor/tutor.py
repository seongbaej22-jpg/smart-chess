"""2층의 대화: 질문 하나를 모델에게 주고, 판에서 보여 줄 수 있는 답이 나올 때까지 도구를 이어 준다."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import chess

from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.korean import KIND_KO, kind_of
from app.core.schemas import Event, Side, Square
from app.tutor.desk import SHOW, TOOLS, Desk, KnownLine, Rejected, ShownStep
from app.tutor.models import (
    ModelTurn,
    ToolCall,
    ToolResult,
    ToolSpec,
    TutorError,
    TutorModel,
    TutorTalk,
    Usage,
)

SYSTEM = """\
너는 실물 체스판으로 가르치는 한국어 체스 선생님이다. 사용자는 중급 이상이고, 자기 대국의 실수를 너와 복기하고 있다.
네 말은 소리로 나가고, 네가 고른 수순은 판의 기물이 직접 움직여 보여 준다.

답하는 법
- 반드시 show_on_board를 불러 답을 끝낸다. 보통 1~4단계, 단계마다 한두 문장이면 된다.
- 첫 문장에서 질문에 바로 답한다. 결론만 말하지 말고 그것이 왜 가치가 있는지, 어떤 조건이라서 그런지까지 말한다.
- 상대의 수를 말할 때는 잘잘못이 아니라 무엇을 얻으려는 수인지 말한다.
- 사용자가 자기 생각을 말했으면 그 생각에서 맞는 점과 놓친 점을 짚는다.
- 일반적인 개념을 물으면 먼저 짧게 답하고, 지금 판에서 그 예를 보여 줄 수 있으면 보여 준다.
- 말로만 들으면 어려운 것은 수순으로 보여 준다. 보여 줄 것이 없으면 moves를 비운다.
- 체스와 상관없는 말에는 체스 이야기로 돌아가자고 한 문장으로 답한다.

체스 사실
- 수가 좋은지 나쁜지, 무엇을 잃고 얻는지는 짐작하지 않는다. 아래 상황에 적힌 엔진의 수순이나 도구의 결과만 근거로 쓴다.
- 상황에 적힌 것으로 충분하면 도구를 부르지 않고 바로 답한다. 사용자가 기다리고 있다.
- 사용자가 말한 수가 상황에 없으면 try_line으로 확인한 뒤 답한다.

말투
- 짧은 존댓말(~해요). 칸은 "f3", 기물은 "나이트"라고 쓴다. Nf3 같은 기보, 점수 숫자, 기호는 쓰지 않는다.
- "엔진에 따르면" 같은 말은 하지 않는다."""


@dataclass(frozen=True)
class TutorConfig:
    max_rounds: int = 6  # 질문 하나에 모델을 부르는 횟수의 한도
    timeout_s: float = 60.0
    keep_questions: int = 12  # 이만큼 묻고 나면 새 대화로 시작해 사용료가 계속 늘지 않게 한다
    depth: int | None = None


@dataclass(frozen=True)
class Guide:
    """모델에게 맡기는 일과, 그 일을 할 창구. 바꿔 끼우면 같은 대화를 다른 도구와 검사로 잇는다."""

    system: str = SYSTEM
    tools: tuple[ToolSpec, ...] = TOOLS
    desk: Callable[..., Desk] = Desk
    brief: Callable[[str, str], str] | None = None  # 끝난 질문의 기록을 줄이는 법. 없으면 그대로 둔다


@dataclass(frozen=True)
class TutorScene:
    """질문할 때의 판과, 1층이 이미 아는 것."""

    now: str
    user: Side
    scene: str | None = None  # 복기하는 장면. 지금 판과 같아도 적는다
    notes: tuple[str, ...] = ()
    known: tuple[KnownLine, ...] = ()
    looking_at: tuple[Square, ...] = ()  # 기다리는 동안 판에서 짚어 줄 칸


@dataclass(frozen=True)
class TutorAnswer:
    steps: tuple[ShownStep, ...]
    rounds: int
    sent_back: int  # 검사에 걸려 다시 쓰게 한 횟수
    usage: Usage
    elapsed_ms: float


class TutorAsked(Event):
    type: Literal["tutor_asked"] = "tutor_asked"
    question: str
    model: str
    looking_at: tuple[Square, ...] = ()


class TutorChecked(Event):
    """모델이 엔진에 물었거나, 답이 검사에 걸렸다."""

    type: Literal["tutor_checked"] = "tutor_checked"
    tool: str
    moves: tuple[str, ...]
    ok: bool
    detail: str
    elapsed_ms: float


class TutorAnswered(Event):
    type: Literal["tutor_answered"] = "tutor_answered"
    model: str
    rounds: int
    sent_back: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    elapsed_ms: float


class TutorFailed(Event):
    type: Literal["tutor_failed"] = "tutor_failed"
    model: str
    reason: str
    elapsed_ms: float


class Tutor:
    def __init__(
        self,
        model: TutorModel,
        engine: StockfishEngine,
        config: TutorConfig | None = None,
        guide: Guide | None = None,
    ) -> None:
        self._model = model
        self._engine = engine
        self._config = config if config is not None else TutorConfig()
        self._guide = guide if guide is not None else Guide()
        self._talk: TutorTalk | None = None
        self._asked = 0
        # 답을 끝낸 도구 호출에도 결과를 돌려줘야 한다. 다음 질문과 함께 보낸다
        self._owed: tuple[ToolResult, ...] = ()

    @property
    def name(self) -> str:
        return self._model.name

    def forget(self) -> None:
        """다른 대국이나 국면으로 넘어갔다."""
        self._talk, self._asked, self._owed = None, 0, ()

    async def close(self) -> None:
        await self._model.close()

    async def answer(
        self, question: str, scene: TutorScene, tell: Callable[[Event], None] = lambda event: None
    ) -> TutorAnswer:
        """답하지 못하면 TutorError. 그때와 취소됐을 때는 이 질문을 하지 않은 것으로 친다."""
        started = time.perf_counter()
        if self._asked >= self._config.keep_questions:
            self.forget()
        if self._talk is None:
            self._talk = self._model.open(self._guide.system, self._guide.tools)
        talk, mark = self._talk, self._talk.mark()
        desk = self._guide.desk(
            self._engine, scene.now, scene.scene, scene.user,
            known=scene.known, depth=self._config.depth,
        )  # fmt: skip
        tell(TutorAsked(question=question, model=self.name, looking_at=scene.looking_at))
        done = False
        try:
            async with asyncio.timeout(self._config.timeout_s):
                text = describe(question, scene, await _look(desk, scene))
                steps, rounds, sent_back, usage = await self._converse(talk, desk, text, tell)
            done = True
        except TimeoutError as exc:
            raise TutorError("모델의 답이 너무 오래 걸려 기다리지 않았습니다.") from exc
        finally:
            if not done:
                talk.rewind(mark)
        if self._guide.brief is not None:
            talk.condense(mark, self._guide.brief)
        self._asked += 1
        answer = TutorAnswer(
            steps, rounds, sent_back, usage, round((time.perf_counter() - started) * 1000, 1)
        )
        tell(
            TutorAnswered(
                model=self.name,
                rounds=rounds,
                sent_back=sent_back,
                input_tokens=usage.input_tokens,
                cached_tokens=usage.cached_tokens,
                output_tokens=usage.output_tokens,
                elapsed_ms=answer.elapsed_ms,
            )
        )
        return answer

    async def _converse(
        self, talk: TutorTalk, desk: Desk, text: str, tell: Callable[[Event], None]
    ) -> tuple[tuple[ShownStep, ...], int, int, Usage]:
        usage, sent_back = Usage(), 0
        results: Sequence[ToolResult] = self._owed
        for number in range(1, self._config.max_rounds + 1):
            turn = await talk.send(text, results)
            usage += turn.usage
            text, results = "", []
            if not turn.calls:
                # 도구를 잊고 말로만 답했다. 사실이 맞으면 수순 없이 그대로 말한다
                steps, problem = await _spoken(desk, turn)
                if steps is not None:
                    self._owed = ()
                    return steps, number, sent_back, usage
                sent_back += 1
                text = f"{problem}\n고쳐서 {SHOW}로 다시 답하세요."
                continue
            shown: tuple[ShownStep, ...] | None = None
            looks = any(call.name != SHOW for call in turn.calls)
            for call in turn.calls:
                if looks and call.name == SHOW:  # 함께 부른 도구의 결과를 보지 않고 쓴 답이다
                    results.append(ToolResult(call, _TOO_SOON, failed=True))
                    continue
                result, steps = await self._run(desk, call, tell)
                results.append(result)
                shown = shown or steps
                sent_back += call.name == SHOW and result.failed
            if shown is not None:
                self._owed = tuple(results)
                return shown, number, sent_back, usage
        raise TutorError("모델이 확인된 답을 만들지 못했습니다.")

    async def _run(
        self, desk: Desk, call: ToolCall, tell: Callable[[Event], None]
    ) -> tuple[ToolResult, tuple[ShownStep, ...] | None]:
        started = time.perf_counter()
        steps, ok = None, True
        try:
            if call.name == SHOW:
                steps = await desk.admit(call.arguments)
                content = "판에서 보여 주었습니다."
            else:
                content = await desk.call(call.name, call.arguments)
        except Rejected as exc:
            content, ok = str(exc), False
        moves = call.arguments.get("moves")
        tell(
            TutorChecked(
                tool=call.name,
                moves=tuple(map(str, moves)) if isinstance(moves, list) else (),
                ok=ok,
                detail="" if ok else content[:300],
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            )
        )
        return ToolResult(call, content, failed=not ok), steps


_TOO_SOON = f"{SHOW}는 다른 도구와 함께 부를 수 없습니다. 함께 부른 도구의 결과를 보고, 그에 맞게 답을 써서 다시 부르세요."


async def _look(desk: Desk, scene: TutorScene) -> list[str]:
    """거의 모든 질문에 필요한 것을 먼저 알아 둔다. 모델을 한 번 덜 부르는 만큼 답이 빨라진다."""
    found = []
    for start, board in (("now", scene.now), ("scene", scene.scene)):
        if board is not None and (start == "now" or board != scene.now):
            try:
                found.append(f"엔진이 본 {start}: {await desk.glance(start)}")
            except Rejected:
                continue
    return found


async def _spoken(desk: Desk, turn: ModelTurn) -> tuple[tuple[ShownStep, ...] | None, str]:
    text = " ".join(turn.text.split())
    if not text:
        return None, "답이 비어 있습니다."
    try:
        return await desk.admit({"steps": [{"say": text}]}), ""
    except Rejected as exc:
        return None, str(exc)


def describe(question: str, scene: TutorScene, seen: Sequence[str] = ()) -> str:
    """모델이 도구를 부르지 않고도 답할 수 있게, 1층이 아는 것을 모두 적는다."""
    user = "백" if scene.user is Side.WHITE else "흑"
    lines = ["<상황>", f"사용자는 {user}이다.", f"지금 판(now): {picture(scene.now)}"]
    if scene.scene == scene.now:
        lines.append("복기하는 장면(scene)은 지금 판과 같다.")
    elif scene.scene is not None:
        lines.append(f"복기하는 장면(scene): {picture(scene.scene)}")
    lines += [*seen, *scene.notes, "</상황>", "", f"사용자의 말: {question}"]
    return "\n".join(lines)


def picture(fen: str) -> str:
    board = chess.Board(fen)
    sides = []
    for color, name in ((chess.WHITE, "백"), (chess.BLACK, "흑")):
        pieces = sorted(
            (p for p in board.piece_map().items() if p[1].color == color),
            key=lambda p: (-p[1].piece_type, p[0]),
        )
        listed = ", ".join(f"{chess.square_name(s)} {KIND_KO[kind_of(p.piece_type)]}" for s, p in pieces)
        sides.append(f"{name}: {listed}")
    turn = "백" if board.turn else "흑"
    return f"{turn}이 둘 차례. {' / '.join(sides)}. FEN {fen}"
