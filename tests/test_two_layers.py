"""두 레이어 대화: 1층은 미리 준비한 복기, 2층은 프론티어 모델."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import chess
import httpx
import pytest
from fastapi.testclient import TestClient

from app.analyzer.move_advice import AdviceConfig, MoveAdvisor
from app.analyzer.move_reasons import ContrastConfig, MoveReasoner
from app.analyzer.remembered_engine import EngineMemory, RememberedEngine
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.llm_client import LlmClient
from app.coach.prepare import PrepareConfig, Preparer
from app.coach.review import LoopWriter, ReviewCell, WrittenReview, load_writer, read_review
from app.coach.review_cue import PARTS, ReviewCue, ReviewPart, ReviewStep
from app.coach.review_scenes import CLOSING
from app.coach.router import Router
from app.coach.schemas import CoachTool, ScriptPrepared, SessionMode
from app.core.schemas import BeatStarted, MoveAction, MoveGrade, SessionState, Side, UciMove, UndoAction
from app.hardware.hand_board import HandBoard, LineAction
from app.hardware.motion_planner import MotionPlanningError
from app.hardware.virtual_board import VirtualBoard
from app.main import GAMES, Settings, create_app
from app.orchestrator.session_manager import SessionConfig, SessionManager
from app.plugins.voice_tts import MockSpeech
from app.tutor.connect import TutorSettings, connect
from app.tutor.desk import SHOW, TOOLS, Desk, KnownLine, Rejected
from app.tutor.fake import INTRO, FakeModel
from app.tutor.models import (
    History,
    ModelTurn,
    ToolCall,
    ToolResult,
    ToolSpec,
    TutorError,
    TutorModel,
)
from app.tutor.openai_model import OpenAiModel
from app.tutor.tutor import Tutor, TutorAnswered, TutorConfig, TutorFailed, TutorScene
from coach_table import DEPTH, MOCK_LLM, Clock, Table, ask

START = chess.STARTING_FEN
# 백이 두 번 크게 실수한다: 3수째 나이트를 그냥 내주고, 6수째 퀸을 그냥 내준다
GAME: tuple[UciMove, ...] = (
    "e2e4", "e7e5", "g1f3", "b8c6", "f3e5", "c6e5", "d2d4", "e5c6", "b1c3", "g8f6", "d1h5", "f6h5",
)  # fmt: skip
KNIGHT_PLY, QUEEN_PLY = 4, 10
BLUNDERS = (MoveGrade.BLUNDER,)  # 엔진 버전에 따라 오가는 작은 실수는 빼고 본다


class StubWriter:
    """복기 글 대신 네 칸을 정해진 말로 채운다. 다른 생성기로 바꿔 끼울 수 있다는 확인이기도 하다."""

    name = "stub"

    def __init__(self, *, without: Sequence[ReviewPart] = (), best: UciMove | None = None) -> None:
        self._without, self._best = without, best
        self.written: list[UciMove] = []

    async def write(
        self, engine: StockfishEngine, before: str, theirs: UciMove, mine: UciMove
    ) -> WrittenReview:
        self.written.append(mine)
        board = chess.Board(before)
        board.push_uci(theirs)
        best = self._best or (await engine.analyze_position(board.fen(), 1, depth=DEPTH)).lines[0].move
        lines = {ReviewPart.ANSWER: (best,), ReviewPart.GAIN: (best,)}
        cells = {
            part: ReviewCell(text=f"{part.value} 이야기예요.", line=lines.get(part, ()))
            for part in PARTS
            if part not in self._without
        }
        return WrittenReview(cells=cells, best=best)


class ScriptedModel:
    """차례로 정해 둔 답을 내놓는 모델. 받은 말과 도구 결과를 남긴다."""

    name = "scripted"

    def __init__(self, *turns: ModelTurn | Exception) -> None:
        self.turns = list(turns)
        self.heard: list[tuple[str, tuple[ToolResult, ...]]] = []
        self.talks: list[History] = []

    def open(self, system: str, tools: Sequence[ToolSpec]) -> ScriptedTalk:
        talk = ScriptedTalk(self)
        self.talks.append(talk)
        return talk

    async def close(self) -> None:
        return None


class ScriptedTalk(History):
    def __init__(self, model: ScriptedModel) -> None:
        super().__init__()
        self._model = model

    async def send(self, text: str = "", results: Sequence[ToolResult] = ()) -> ModelTurn:
        self._model.heard.append((text, tuple(results)))
        turn = self._model.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        self.messages.append(turn)
        return turn


def call(name: str, **arguments: Any) -> ModelTurn:
    return ModelTurn(calls=(ToolCall("id", name, arguments),))


def show(*steps: Mapping[str, Any]) -> ModelTurn:
    return call(SHOW, steps=list(steps))


@asynccontextmanager
async def review_table(
    *,
    model: TutorModel | None = None,
    writer: StubWriter | None = None,
    moves: Sequence[UciMove] = GAME,
    prepared: bool = True,
) -> AsyncIterator[Table]:
    """대국을 마친 판에서 복기 모드로 시작한다."""
    board, memory, clock = VirtualBoard(HandBoard().placement(), time_scale=0), EngineMemory(), Clock()
    async with RememberedEngine(memory) as engine:
        preparer = Preparer(
            RememberedEngine(memory),
            writer or StubWriter(),
            depth=DEPTH,
            config=PrepareConfig(scan_depth=DEPTH, grades=BLUNDERS, what_ifs=False),
        )
        session = SessionManager(
            board,
            MockSpeech(time_scale=0),
            engine,
            llm=LlmClient(MOCK_LLM),
            config=SessionConfig(analysis_depth=DEPTH, eval_depth=4),
            clock=clock,
            preparer=preparer,
            tutor=Tutor(model, engine, TutorConfig(depth=DEPTH)) if model is not None else None,
        )
        await session.start()

        async def arrange(placement: Mapping[str, str]) -> None:
            board.set_up(placement)

        await session.load_position(START, arrange, moves)
        if prepared:
            for mistake in await preparer.search():
                await preparer.review(mistake)
        await session.set_mode(SessionMode.REVIEW)
        try:
            yield Table(session, board, clock)
        finally:
            await session.close()


def fen_at(ply: int, moves: Sequence[UciMove] = GAME) -> str:
    board = chess.Board()
    for uci in moves[:ply]:
        board.push_uci(uci)
    return board.fen()


def spoken(table: Table, since: int = 0) -> list[str]:
    return [e.beat.speak for e in table.seen(BeatStarted)[since:] if e.beat.speak]


# --- 질문 나누기 ------------------------------------------------------------------

AT_MISTAKE = ReviewCue(
    total=2, active=True, theirs="b8c6", mine="f3e5", last=ReviewPart.GAIN
)


async def decide(text: str, cue: ReviewCue | None = AT_MISTAKE, **changes: Any) -> Any:
    request = ask(text, changes.pop("mode", SessionMode.REVIEW), fen=fen_at(KNIGHT_PLY))
    return await Router().route(
        request.model_copy(update={"review": cue, "tutor": True, **changes})
    )


@pytest.mark.parametrize(
    "text",
    [
        "보통 이런 상황에서는 뭘 조심해야 해?",
        "더 쉽게 설명해 줘",
        "나는 폰을 지키려고 한 건데",
        "내 생각에는 퀸이 안전할 것 같은데",
        "퀸이 안전한 줄 알았는데",
        "이 수랑 나이트 f3이랑 무슨 차이야?",
        "그게 아니라 왜 나쁜지를 모르겠어",
        "이런 실수를 안 하려면 어떻게 연습해야 해?",
    ],
)
async def test_open_questions_go_to_the_second_layer(text: str) -> None:
    assert (await decide(text)).tool is CoachTool.ASK_TUTOR
    # 2층이 없으면 예전처럼 1층이 답하고, 대국 중에는 밖으로 나가지 않는다
    assert (await decide(text, tutor=False)).tool is not CoachTool.ASK_TUTOR
    assert (await decide(text, mode=SessionMode.PLAY)).tool is not CoachTool.ASK_TUTOR


@pytest.mark.parametrize(
    ("text", "tool"),
    [
        ("알겠어", CoachTool.ROLLBACK),
        ("나이트 c3 두면 어때?", CoachTool.WHAT_IF_MOVE),
        ("나이트 e5 대신 나이트 c3 두면 어때?", CoachTool.WHAT_IF_MOVE),
        ("지금 형세 어때?", CoachTool.EXPLAIN_POSITION),
        ("열린 파일이 뭐야?", CoachTool.EXPLAIN_LAYER),
        ("그다음은?", CoachTool.CONTINUE_LINE),
        ("배고프다", CoachTool.IGNORE),
    ],
)
async def test_prepared_questions_stay_on_the_board(text: str, tool: CoachTool) -> None:
    assert (await decide(text)).tool is tool


@pytest.mark.parametrize(
    ("text", "last", "expected"),
    [
        ("왜?", ReviewPart.IDEA, ReviewPart.MISTAKE),
        ("왜?", ReviewPart.ANSWER, ReviewPart.GAIN),
        ("왜?", ReviewPart.GAIN, None),
        ("상대는 왜 뒀어?", ReviewPart.GAIN, ReviewPart.IDEA),
        ("상대가 뭘 노린 거야?", None, ReviewPart.IDEA),
        ("왜 실수야?", ReviewPart.GAIN, ReviewPart.MISTAKE),
        ("뭘 뒀어야 해?", ReviewPart.MISTAKE, ReviewPart.ANSWER),
        ("그러면 뭐가 좋아?", ReviewPart.ANSWER, ReviewPart.GAIN),
        ("추천 수를 두면 뭐가 좋아?", ReviewPart.IDEA, ReviewPart.GAIN),
        ("a4는 왜 안 돼?", ReviewPart.GAIN, None),
        ("다음 실수", ReviewPart.GAIN, ReviewStep.NEXT),
        ("이전 실수 보여 줘", ReviewPart.GAIN, ReviewStep.PREVIOUS),
        ("다시 설명해 줘", ReviewPart.GAIN, ReviewStep.AGAIN),
    ],
)
def test_review_questions_are_read_from_the_scene(
    text: str, last: ReviewPart | None, expected: ReviewPart | ReviewStep | None
) -> None:
    assert read_review(text, AT_MISTAKE.model_copy(update={"last": last})) == expected


def test_review_starts_only_when_there_is_something_to_review() -> None:
    assert read_review("내 실수 복기해 줘", ReviewCue(total=2)) is ReviewStep.START
    assert read_review("왜?", ReviewCue(total=2)) is None
    assert read_review("내 실수 복기해 줘", ReviewCue(total=0)) is None


# --- 1층: 기억하는 엔진과 미리 준비하기 ---------------------------------------------------


async def test_engines_share_what_they_calculated() -> None:
    memory = EngineMemory()
    async with RememberedEngine(memory) as first, RememberedEngine(memory) as second:
        found = await first.analyze_position(START, 1, depth=DEPTH)
        assert await second.analyze_position(START, 1, depth=DEPTH) == found
        assert (memory.hits, memory.misses, second.running) == (1, 1, False)
        # 동시에 같은 것을 물으면 한 번만 계산하고, 깊이가 다르면 다시 계산한다
        fen = fen_at(1)
        both = await asyncio.gather(*(e.analyze_position(fen, 1, depth=DEPTH) for e in (first, second)))
        assert both[0] == both[1] and memory.misses == 2
        await first.analyze_position(START, 1, depth=DEPTH - 1)
        assert memory.misses == 3


async def test_preparer_follows_the_game() -> None:
    writer = StubWriter()
    config = PrepareConfig(scan_depth=DEPTH, grades=BLUNDERS, what_ifs=False)
    preparer = Preparer(RememberedEngine(EngineMemory()), writer, depth=DEPTH, config=config)
    try:
        preparer.watch(START, GAME[:6], Side.WHITE)
        assert preparer.searching
        (knight,) = await preparer.search()
        assert (knight.ply, knight.theirs, knight.mine) == (KNIGHT_PLY, "b8c6", "f3e5")
        await preparer.review(knight)

        preparer.watch(START, GAME, Side.WHITE)
        found = await preparer.search()
        assert [m.mine for m in found] == ["f3e5", "d1h5"]
        for mistake in found:
            await preparer.review(mistake)
        assert writer.written == ["f3e5", "d1h5"]  # 앞에서 쓴 글은 다시 쓰지 않는다

        preparer.watch(START, GAME[:KNIGHT_PLY], Side.WHITE)  # 무르면 그 실수도 없던 일이다
        assert await preparer.search() == ()
    finally:
        await preparer.close()


async def test_changing_the_game_midway_does_not_jam_the_engine() -> None:
    config = PrepareConfig(scan_depth=DEPTH, grades=BLUNDERS)
    preparer = Preparer(RememberedEngine(EngineMemory()), StubWriter(), depth=DEPTH, config=config)
    try:
        for _ in range(4):
            preparer.watch(START, GAME, Side.WHITE)
            await asyncio.sleep(0.03)
            preparer.watch(fen_at(2), GAME[2:], Side.WHITE)
            await asyncio.sleep(0.05)
        async with asyncio.timeout(20):
            assert [m.mine for m in await preparer.search()] == ["f3e5", "d1h5"]
            assert (await preparer.review(preparer.mistakes[0])).mine.move == "f3e5"
    finally:
        await preparer.close()


async def test_prepared_scene_answers_without_the_engine() -> None:
    memory = EngineMemory()
    ahead = RememberedEngine(memory)
    preparer = Preparer(
        ahead, StubWriter(), depth=DEPTH, config=PrepareConfig(scan_depth=DEPTH, grades=BLUNDERS),
        reasoner=MoveReasoner(ahead, ContrastConfig()),
        advisor=MoveAdvisor(ahead, AdviceConfig(depth=DEPTH)),
    )  # fmt: skip
    try:
        preparer.watch(START, GAME[:6], Side.WHITE)
        assert preparer._worker is not None
        await preparer._worker
        (mistake,) = preparer.mistakes
        best = preparer.peek(mistake).best
        assert preparer.advice(mistake.fen, best.move) is not None
        misses = memory.misses
        for move in chess.Board(mistake.fen).legal_moves:  # '이렇게 두면?'으로 물을 수 있는 모든 수
            await preparer._extractor.extract(mistake.fen, move.uci(), depth=DEPTH)
        assert memory.misses == misses
    finally:
        await preparer.close()


async def test_loop_writer_fills_the_cells() -> None:
    async with StockfishEngine() as engine:
        written = await LoopWriter().write(engine, fen_at(3), "b8c6", "f3e5")
    assert written.best is not None and written.best != "f3e5"
    assert "e5" in written.cells[ReviewPart.MISTAKE].text


def test_writer_can_be_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REVIEW_WRITER", "test_two_layers:StubWriter")
    writer = load_writer()
    assert writer is not None and writer.name == "stub"
    monkeypatch.setenv("REVIEW_WRITER", "no.such:thing")
    assert load_writer() is None


# --- 1층: 판에서 복기하기 -------------------------------------------------------------


async def test_review_walks_through_the_mistakes_and_returns_to_the_game() -> None:
    async with review_table() as table:
        session = table.session
        await table.say("내 실수 복기해 줘")
        assert session.fen == fen_at(KNIGHT_PLY)
        said = spoken(table)
        assert [s for s in said if s.endswith("이야기예요.")] == [f"{p.value} 이야기예요." for p in PARTS]
        assert "실수 2개 중 1번째" in " ".join(said)
        view = session.review
        assert view is not None and (view.total, view.index, view.part) == (2, 0, ReviewPart.GAIN)
        table.assert_in_sync()

        before = len(table.seen(BeatStarted))
        assert (await table.say("상대는 왜 뒀어?")).review is ReviewPart.IDEA
        assert spoken(table, before) == ["idea 이야기예요."]
        assert (await table.say("왜?")).review is ReviewPart.MISTAKE
        assert session.fen == fen_at(KNIGHT_PLY)

        await table.say("다음 실수")
        assert session.fen == fen_at(QUEEN_PLY)
        await table.say("다음 실수")
        assert session.fen == fen_at(QUEEN_PLY) and "마지막" in spoken(table)[-1]
        await table.say("이전 실수")
        assert session.fen == fen_at(KNIGHT_PLY)
        table.assert_in_sync()

        await session.set_mode(SessionMode.PLAY)  # 대국을 멈춘 곳으로 돌아간다
        assert session.fen == fen_at(len(GAME)) and session.exploring_depth == 0
        view = session.review
        assert view is not None and (view.total, view.index) == (2, None)
        table.assert_in_sync()


async def test_what_if_from_a_scene_comes_back_to_the_scene() -> None:
    async with review_table() as table:
        await table.say("내 실수 복기해 줘")
        assert (await table.say("나이트 e5 대신 나이트 c3 두면 어때?")).uci == "b1c3"
        assert table.session.exploring_depth == 1
        view = table.session.review
        assert view is not None and view.index == 0  # 탐색 중에도 그 실수를 보는 중이다
        await table.say("알겠어")
        assert table.session.fen == fen_at(KNIGHT_PLY)
        table.assert_in_sync()


async def test_missing_cells_are_told_from_facts() -> None:
    writer = StubWriter(without=(ReviewPart.IDEA, ReviewPart.MISTAKE, ReviewPart.GAIN))
    async with review_table(writer=writer) as table:
        await table.say("내 실수 복기해 줘")
        said = " ".join(spoken(table))
        assert "이야기예요" in said and "나이트" in said  # 추천은 준비한 말로, 내 수는 팩트로
        assert table.session.fen == fen_at(KNIGHT_PLY)
        await table.say("상대는 왜 뒀어?")
        assert "찾지 못했어요" in spoken(table)[-1]
        table.assert_in_sync()


async def test_game_without_mistakes_is_explained_as_a_position() -> None:
    async with review_table(moves=("e2e4", "e7e5", "g1f3", "b8c6")) as table:
        await table.say("복기하자")
        tools = [e.script.tool for e in table.seen(ScriptPrepared)]
        assert tools == [CoachTool.EXPLAIN_POSITION]


async def test_new_question_interrupts_the_review() -> None:
    async with review_table() as table:
        talking = asyncio.create_task(table.say("내 실수 복기해 줘"))
        async with asyncio.timeout(10):
            while len(table.seen(BeatStarted)) < 3:
                await asyncio.sleep(0)
        await table.say("다음 실수")
        await talking
        assert table.session.fen == fen_at(QUEEN_PLY)
        assert table.session.state is SessionState.READY
        table.assert_in_sync()


async def test_review_asked_before_it_is_ready_waits_for_the_first_mistake() -> None:
    async with review_table(prepared=False) as table:
        await table.say("내 실수 복기해 줘")
        assert table.session.fen == fen_at(KNIGHT_PLY)
        table.assert_in_sync()


# --- 기물을 덜 옮기는 길 -------------------------------------------------------------


def test_shortcut_reaches_the_same_board_with_fewer_moves() -> None:
    rng, short, full = random.Random(3), 0, 0
    for _ in range(60):
        board, moves = HandBoard(), []
        for _ in range(rng.randint(2, 90)):
            legal = [m.uci() for m in board.board().legal_moves]
            if not legal:
                break
            try:
                board.adopt(uci := rng.choice(legal))
            except MotionPlanningError:
                break  # 여분 기물이 없는 승격
            moves.append(uci)
        count = rng.randint(1, len(moves))
        end = board.copy()
        full += sum(len(ts) for ts in board._history[-count:])
        for action in (UndoAction(count=count), LineAction(uci=moves[-count], then=tuple(moves[len(moves) - count + 1 :]))):  # fmt: skip
            plan, robot = board.plan(action), board.placement()
            for step in plan.command.transfers:
                assert robot[step.src] == step.piece and step.dst not in robot
                robot[step.dst] = robot.pop(step.src)
            assert robot == plan.result.placement()
            short += len(plan.command.transfers)
            board.commit(plan)
        assert (board.fen, board.placement()) == (end.fen, end.placement())
    assert short < 2 * full * 0.6  # 되돌렸다가 다시 둔 것이라 한 수씩 옮기면 2 * full번이다


# --- 2층: 문지기 ------------------------------------------------------------------


@pytest.fixture
async def engine() -> AsyncIterator[StockfishEngine]:
    async with RememberedEngine(EngineMemory()) as found:
        yield found


async def test_desk_answers_from_the_engine(engine: StockfishEngine) -> None:
    desk = Desk(engine, fen_at(KNIGHT_PLY), None, Side.WHITE, depth=DEPTH)
    tried = json.loads(await desk.call("try_line", {"moves": ["f3e5"]}))
    assert tried["moves"][0]["verdict"] == "큰 실수" and tried["moves"][0]["better"]
    assert tried["after"].startswith("사용자 쪽에서 -")
    best = json.loads(await desk.call("best_moves", {"start": "now"}))
    assert len(best["best_lines"]) == 3
    with pytest.raises(Rejected, match="둘 수 없습니다"):
        await desk.call("try_line", {"moves": ["f3f8"]})
    for name, arguments in (("no_such", {}), ("try_line", {"moves": ["나이트"]}), ("try_line", {})):
        with pytest.raises(Rejected):
            await desk.call(name, arguments)


async def test_desk_only_shows_lines_the_engine_has_seen(engine: StockfishEngine) -> None:
    fen = fen_at(KNIGHT_PLY)
    desk = Desk(engine, fen, None, Side.WHITE, depth=DEPTH)
    line = {"steps": [{"say": "나이트를 잃어요.", "moves": ["f3e5", "c6e5"]}]}
    with pytest.raises(Rejected, match="아직 보지 않았습니다"):
        await desk.admit(line)
    assert (await desk.admit(line))[0].moves == ("f3e5", "c6e5")  # 평가를 읽고 다시 보내면 통과
    with pytest.raises(Rejected, match="둘 수 없습니다"):
        await desk.admit({"steps": [{"say": "이렇게 둬요.", "moves": ["f3f8"]}]})
    knows = Desk(
        engine, fen, None, Side.WHITE, known=[KnownLine(fen, ("f3e5", "c6e5"))], depth=DEPTH
    )
    assert await knows.admit(line)


@pytest.mark.parametrize(
    ("say", "problem"),
    [
        ("f3 나이트가 e5 폰을 겨눠요.", None),
        ("백의 a1 나이트가 좋아요.", "a1에"),
        ("e5 백 폰이 막아요.", "e5에"),
        ("Nf3이 좋아요.", "기보"),
        (" ", "say"),
        ("아" * 300, None),
        ("아" * 301, "say"),
    ],
)
async def test_desk_sends_back_false_words(
    engine: StockfishEngine, say: str, problem: str | None
) -> None:
    desk = Desk(engine, fen_at(KNIGHT_PLY), None, Side.WHITE)
    if problem is None:
        assert await desk.admit({"steps": [{"say": say}]})
        return
    with pytest.raises(Rejected, match=problem):
        await desk.admit({"steps": [{"say": say}]})


# --- 2층: 대화 --------------------------------------------------------------------


def tutor_scene() -> TutorScene:
    return TutorScene(now=fen_at(KNIGHT_PLY), user=Side.WHITE)


async def test_tutor_returns_rejections_until_the_answer_is_sound(engine: StockfishEngine) -> None:
    good = {"say": "나이트를 잃어요.", "start": "now", "moves": ["f3e5", "c6e5"]}
    model = ScriptedModel(show({"say": "a1 나이트가 좋아요."}), show(good), show(good), ModelTurn("좋은 질문이에요."))
    tutor = Tutor(model, engine, TutorConfig(depth=DEPTH))
    answer = await tutor.answer("왜 안 돼?", tutor_scene())
    assert (answer.rounds, answer.sent_back) == (3, 2)
    assert "왜 안 돼?" in model.heard[0][0] and "엔진이 본 now" in model.heard[0][0]
    assert all(results[0].failed for _, results in model.heard[1:3])

    # 답을 끝낸 도구의 결과는 다음 질문과 함께 가고, 도구 없이 말로만 답해도 받아 준다
    answer = await tutor.answer("그렇구나", tutor_scene())
    assert answer.steps[0].say == "좋은 질문이에요." and answer.steps[0].moves == ()
    text, results = model.heard[3]
    assert "그렇구나" in text and [r.failed for r in results] == [False]
    assert len(model.talks) == 1


async def test_failed_question_is_forgotten(engine: StockfishEngine) -> None:
    done = show({"say": "네."})
    model = ScriptedModel(done, call("best_moves"), TutorError("끊김"), done)
    tutor = Tutor(model, engine, TutorConfig(depth=DEPTH))
    await tutor.answer("하나", tutor_scene())
    with pytest.raises(TutorError, match="끊김"):
        await tutor.answer("둘", tutor_scene())
    assert model.talks[0].messages == [done]
    await tutor.answer("셋", tutor_scene())
    assert [r.call.name for r in model.heard[-1][1]] == [SHOW]  # 첫 답의 결과를 그대로 다시 보낸다


async def test_tutor_gives_up_in_time(engine: StockfishEngine) -> None:
    slow = Tutor(FakeModel(delay_s=5), engine, TutorConfig(timeout_s=0.3, depth=DEPTH))
    with pytest.raises(TutorError, match="오래 걸려"):
        await slow.answer("왜?", tutor_scene())
    stuck = Tutor(ScriptedModel(*[call("best_moves")] * 3), engine, TutorConfig(max_rounds=3, depth=DEPTH))
    with pytest.raises(TutorError, match="확인된 답"):
        await stuck.answer("왜?", tutor_scene())


async def test_second_layer_answers_on_the_board() -> None:
    async with review_table(model=FakeModel()) as table:
        await table.say("내 실수 복기해 줘")
        decision = await table.say("보통 이런 상황에서는 뭘 조심해야 해?")
        assert decision.tool is CoachTool.ASK_TUTOR
        assert INTRO in spoken(table)
        moved = [b.board_action for b in table.last_script().beats if b.board_action]
        assert moved and all(isinstance(action, MoveAction) for action in moved)
        assert table.session.exploring_depth == 1 and table.seen(TutorAnswered)
        table.assert_in_sync()
        await table.say("알겠어")
        assert table.session.fen == fen_at(KNIGHT_PLY)


async def test_tutor_scenes_start_where_they_say() -> None:
    steps = (
        {"say": "나이트를 잃어요.", "start": "scene", "moves": ["f3e5", "c6e5"]},
        {"say": "상대는 여기를 봐요.", "start": "scene", "pass_first": True, "moves": ["g7g6"]},
    )
    # 첫 답은 엔진이 안 본 수순이라 한 번 돌아온다
    async with review_table(model=ScriptedModel(show(*steps), show(*steps))) as table:
        await table.say("내 실수 복기해 줘")
        await table.say("더 쉽게 설명해 줘")
        assert spoken(table)[-2:] == ["나이트를 잃어요.", "상대는 여기를 봐요."]
        board = chess.Board(fen_at(KNIGHT_PLY))
        board.push(chess.Move.null())
        board.push_uci("g7g6")
        assert table.session.fen == board.fen()
        table.assert_in_sync()
        await table.say("알겠어")
        assert table.session.fen == fen_at(KNIGHT_PLY)
        table.assert_in_sync()


@pytest.mark.parametrize("problem", [TutorError("연결하지 못했습니다."), RuntimeError("버그")])
async def test_first_layer_answers_when_the_second_fails(problem: Exception) -> None:
    async with review_table(model=ScriptedModel(problem)) as table:
        await table.say("내 실수 복기해 줘")
        before = len(table.seen(BeatStarted))
        await table.say("왜 실수인지 더 쉽게 설명해 줘")
        assert table.seen(TutorFailed) and spoken(table, before)
        assert table.session.state is SessionState.READY
        table.assert_in_sync()


async def test_new_question_drops_a_slow_answer() -> None:
    async with review_table(model=FakeModel(delay_s=30)) as table:
        await table.say("내 실수 복기해 줘")
        waiting = asyncio.create_task(table.say("더 쉽게 설명해 줘"))
        async with asyncio.timeout(10):
            while table.session.state is not SessionState.THINKING:
                await asyncio.sleep(0.001)
            await table.say("다음 실수")
            await waiting
        assert table.session.fen == fen_at(QUEEN_PLY)
        assert not table.seen(TutorAnswered) and not table.seen(TutorFailed)
        table.assert_in_sync()


# --- 2층: 회사마다 다른 모델 -----------------------------------------------------------


async def test_openai_compatible_model_keeps_the_whole_talk() -> None:
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        assert request.headers["authorization"] == "Bearer k"
        message: dict[str, Any] = {"role": "assistant", "content": "네"}
        if len(sent) == 1:
            function = {"name": "best_moves", "arguments": '{"start": "now"}'}
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": function}]}  # fmt: skip
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})

    model = OpenAiModel("m", "http://x/v1", "k", transport=httpx.MockTransport(answer))
    talk = model.open("규칙", TOOLS)
    turn = await talk.send("왜?")
    assert turn.calls == (ToolCall("a", "best_moves", {"start": "now"}),)
    assert (turn.usage.input_tokens, turn.usage.cached_tokens) == (10, 4)
    turn = await talk.send(results=[ToolResult(turn.calls[0], "{}")])
    assert (turn.text, turn.calls) == ("네", ())
    assert [m["role"] for m in sent[1]["messages"]] == ["system", "user", "assistant", "tool"]
    await model.close()


@pytest.mark.parametrize(("status", "words"), [(401, "키"), (404, "이름이나 주소"), (429, "한도"), (500, "500")])
async def test_openai_problems_are_told_in_words(status: int, words: str) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(status))
    talk = OpenAiModel("m", "http://x/v1", transport=transport).open("", TOOLS)
    with pytest.raises(TutorError, match=words):
        await talk.send("왜?")
    assert talk.mark() == 0


async def test_claude_request_and_replay() -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")  # anthropic 패키지가 쓰는 httpx
    from app.tutor.claude_model import ClaudeModel

    sent: list[dict[str, Any]] = []
    thought = {"type": "thinking", "thinking": "", "signature": "s"}
    used = {"input_tokens": 3, "output_tokens": 5, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 1}

    def answer(request: Any) -> Any:
        sent.append(json.loads(request.content))
        tool = {"type": "tool_use", "id": "t", "name": "best_moves", "input": {"start": "now"}}
        reply = {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "stop_sequence": None, "usage": used}  # fmt: skip
        if len(sent) == 1:
            return httpx2.Response(200, json={**reply, "stop_reason": "tool_use", "content": [thought, tool]})
        return httpx2.Response(200, json={**reply, "stop_reason": "refusal", "content": []})

    http = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    client = anthropic.AsyncAnthropic(api_key="k", http_client=http, max_retries=0)
    talk = ClaudeModel(client=client).open("규칙", TOOLS)
    turn = await talk.send("왜?")
    assert turn.calls[0].name == "best_moves"
    assert (turn.usage.input_tokens, turn.usage.cached_tokens) == (11, 7)
    with pytest.raises(TutorError, match="답하지 않았습니다"):
        await talk.send(results=[ToolResult(turn.calls[0], "{}")])
    first, second = sent
    assert first["model"] == "claude-opus-5-6" and first["fallbacks"] == "default"
    assert not {"temperature", "tool_choice", "thinking"} & set(first)
    assert second["messages"][0] == first["messages"][0]
    assert second["messages"][1]["content"][0]["signature"] == "s"  # 생각 블록을 고치지 않고 돌려준다
    assert second["messages"][2]["content"][0]["type"] == "tool_result"
    assert talk.mark() == 2  # 거절당한 말은 기억하지 않는다


@pytest.mark.parametrize(
    ("settings", "problem"),
    [
        (TutorSettings(), None),
        (TutorSettings(kind="openai"), "TUTOR_MODEL"),
        (TutorSettings(kind="openai", model="m"), "OPENAI_API_KEY"),
        (TutorSettings(kind="gemini", model="m"), "GEMINI_API_KEY"),
        (TutorSettings(kind="compatible", model="m"), "TUTOR_BASE_URL"),
        (TutorSettings(kind="nobody"), "nobody"),
    ],
)
def test_missing_settings_leave_only_the_first_layer(
    settings: TutorSettings, problem: str | None
) -> None:
    tutor, why = connect(settings, StockfishEngine())
    assert tutor is None
    assert why is None if problem is None else why is not None and problem in why


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {"TUTOR": "Gemini", "TUTOR_MODEL": "g", "GEMINI_API_KEY": "secret"}.items():
        monkeypatch.setenv(name, value)
    settings = TutorSettings.from_env()
    assert (settings.kind, settings.model, settings.api_key) == ("gemini", "g", "secret")
    assert "secret" not in repr(settings)  # 로그에 키가 남지 않게 한다


# --- 시뮬레이터 -------------------------------------------------------------------


@pytest.fixture
def web() -> Iterator[TestClient]:
    settings = Settings(
        llm=MOCK_LLM, hardware_time_scale=0, analysis_depth=DEPTH,
        prepare=PrepareConfig(what_ifs=False), tutor=TutorSettings(kind="fake"),
    )  # fmt: skip
    with TestClient(create_app(settings)) as client:
        yield client


def test_simulator_reviews_a_real_game_with_both_layers(web: TestClient) -> None:
    (game,) = GAMES
    with web.websocket_connect("/ws") as socket:
        log: list[dict[str, Any]] = []

        def wait(**expected: Any) -> dict[str, Any]:
            for _ in range(5000):
                message: dict[str, Any] = socket.receive_json()
                log.append(message)
                if message["type"] == "tts_speak":
                    socket.send_json({"type": "TTS_DONE", "id": message["id"]})
                if message["type"] == "state" and all(message[k] == v for k, v in expected.items()):
                    return message
            raise AssertionError(f"오지 않은 상태: {expected}")

        hello = socket.receive_json()
        assert hello["state"]["tutor"] == "가짜 모델" and hello["state"]["tutor_problem"] is None
        assert [g["id"] for g in hello["games"]] == [game.id]
        socket.send_json({"type": "load_sample", "sample_id": game.id})
        wait(fen=hello["games"][0]["shown_fen"], sample_id=game.id)
        socket.send_json({"type": "set_mode", "mode": "REVIEW"})
        wait(mode="REVIEW")
        socket.send_json({"type": "utterance", "text": game.question})
        while not any(m["type"] == "tts_speak" and m["text"] == CLOSING for m in log):
            wait()
        state = wait(session="ready")
        assert state["review"]["index"] == 0 and state["review"]["total"] >= 3
        socket.send_json({"type": "utterance", "text": "더 쉽게 설명해 줘"})
        wait(session="thinking")
        wait(session="ready", exploring_depth=1)
        kinds = [m["event"]["type"] for m in log if m["type"] == "event"]
        assert {"tutor_asked", "tutor_checked", "tutor_answered"} <= set(kinds)
