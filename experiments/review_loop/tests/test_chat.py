"""모델을 얹은 문답: 모델이 채운 칸을 엔진이 재고, 잰 것과 다른 답은 화면에 나가지 않는다."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any

import chess
import httpx
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from app.core.schemas import Side
from app.tutor.connect import TutorSettings
from app.tutor.desk import SHOW, Rejected
from app.tutor.models import (
    History,
    ModelTurn,
    ToolCall,
    ToolResult,
    ToolSpec,
    TutorError,
)
from app.tutor.openai_model import OpenAiModel
from app.tutor.tutor import Tutor, TutorConfig, TutorScene
from experiments.review_loop.ask import room as rooms
from experiments.review_loop.ask import server
from experiments.review_loop.ask.desk import (
    CHECK,
    READ,
    TOOLS,
    WEIGH,
    ClaimDesk,
    brief,
    guide,
)
from experiments.review_loop.ask.room import SPOTS, Room, settings
from experiments.review_loop.ask.weigh import Gauge
from experiments.review_loop.engine import RememberingEngine

_QUICK = Gauge(depth=14, wide=12)
_C6 = SPOTS["c6"].fen
_TAKE: dict[str, Any] = {
    "start": "now", "pass_first": False, "moves": ["a6a5", "d1c2", "e8g8"], "move": "c2c6", "reply": "", "foil": "",
    "relation": "takes", "never": False, "square": "c6", "piece": "", "idea": "none", "file": "",
}  # fmt: skip


class Scripted(History):
    """정해 둔 차례로 답하는 모델. 받은 도구 결과를 남긴다."""

    name = "scripted"

    def __init__(self, *turns: tuple[str, dict[str, Any]]) -> None:
        super().__init__()
        self.turns, self.results = list(turns), list[ToolResult]()

    def open(self, system: str, tools: Sequence[ToolSpec]) -> Scripted:
        return self

    async def close(self) -> None:
        return None

    async def send(self, text: str = "", results: Sequence[ToolResult] = ()) -> ModelTurn:
        self.results += results
        name, arguments = self.turns.pop(0)
        self.messages.append(name)
        return ModelTurn(calls=(ToolCall("id", name, arguments),))


def _show(say: str, moves: Sequence[str] = (), *claims: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    step = {"say": say, "start": "now", "pass_first": False, "moves": list(moves), "squares": []}
    return SHOW, {"about": "board", "claims": [{"id": i, "verdict": v} for i, v in claims], "steps": [step]}


@pytest_asyncio.fixture
async def engine(tmp_path: Path) -> AsyncIterator[RememberingEngine]:
    async with RememberingEngine(tmp_path / "chat.sqlite") as found:
        yield found


@pytest.fixture
def desk(engine: RememberingEngine) -> ClaimDesk:
    return ClaimDesk(engine, _C6, _C6, Side.WHITE, depth=14, gauge=_QUICK)


async def test_filled_slots_come_back_as_a_measured_verdict(desk: ClaimDesk) -> None:
    found = json.loads(await desk.call(WEIGH, _TAKE))
    assert found["id"] == "1" and found["verdict"] == "costly"
    assert "c6 폰을 잡으려는" in found["claim"] and found["lines"]["mine"]["moves"][0] == "c2c6"
    # 재면서 본 수순은 판에서 바로 보여 줄 수 있다
    moves = [*_TAKE["moves"], *found["lines"]["mine"]["moves"][:3]]
    assert await desk.admit(_show("비숍이 나와서 룩을 쫓아요.", moves, ("1", "costly"))[1])


async def test_named_ideas_are_checked_against_the_board(desk: ClaimDesk) -> None:
    told = {**_TAKE, "relation": "stands", "idea": "hole", "square": "e5", "piece": "knight", "move": "f3e5"}
    wrong = json.loads(await desk.call(WEIGH, told))
    assert wrong["verdict"] == "not_so" and "f6" in wrong["facts"]
    right = json.loads(await desk.call(WEIGH, {**_TAKE, "relation": "hits", "idea": "backward", "move": "f1c1"}))
    assert right["verdict"] == "works" and "뒤처진 c6 폰" in right["claim"]
    assert any("c6" in plan["text"] for plan in json.loads(await desk.call(READ, {k: _TAKE[k] for k in ("start", "pass_first", "moves")}))["plans"])


async def test_chess_terms_are_checked_on_the_board(desk: ClaimDesk) -> None:
    here = {k: _TAKE[k] for k in ("start", "pass_first", "moves")}
    weak = json.loads(await desk.call(CHECK, {**here, "term": "isolated", "term_name": "", "facts": [], "square": "c6"}))
    assert weak["term"] == "고립된 폰" and not weak["holds"]
    # 목록에 없는 말은 모델이 작은 사실로 풀고, 엔진이 그 사실을 확인한다
    made = json.loads(await desk.call(CHECK, {**here, "term": "other", "term_name": "손댈 수 없는 폰", "facts": ["pawn_backed"], "square": "c6"}))
    assert made["term"] == "손댈 수 없는 폰" and "적어 준 사실로만" in made["facts"]
    with pytest.raises(Rejected, match="has_initiative"):
        await desk.call(CHECK, {**here, "term": "other", "term_name": "주도권", "facts": ["has_initiative"], "square": "c6"})


async def test_answers_against_the_measure_are_sent_back(desk: ClaimDesk) -> None:
    await desk.call(WEIGH, _TAKE)
    for told, why in (
        (_show("잡으면 그냥 좋아요.", (), ("1", "works")), "costly"),
        (_show("잡으면 그냥 좋아요."), "근거"),
        (_show("잡으면 좋아요.", (), ("7", "works")), "잰 적이 없습니다"),
        (_show("백이 0.8만큼 좋아요.", (), ("1", "costly")), "0.8"),
        (_show("h5 나이트가 강해요.", (), ("1", "costly")), "h5"),
    ):
        with pytest.raises(Rejected, match=why):
            await desk.admit(told[1])


async def test_unusable_slots_are_explained_to_the_model(desk: ClaimDesk) -> None:
    for wrong, why in (
        ({"move": "a1b3"}, "둘 수 없습니다"), ({"move": "Qxc6"}, "출발 칸"), ({"move": ""}, "비어"), ({"square": ""}, "square"),
        ({"relation": "likes"}, "주장"), ({"moves": "a6a5"}, "목록"), ({"start": "later"}, "start"), ({"reply": "e2e4"}, "reply"),
    ):  # fmt: skip
        with pytest.raises(Rejected, match=why):
            await desk.call(WEIGH, {**_TAKE, **wrong})
    assert not desk.weighed


async def test_denied_event_belongs_to_the_opponent(desk: ClaimDesk) -> None:
    await desk.call(WEIGH, {**_TAKE, "move": "b2b4", "relation": "stands", "square": "a4", "never": True})
    effect = desk.weighed[0].claim.effect
    assert effect is not None and effect.never and effect.who is False


async def test_position_reading_names_the_weak_pawn(desk: ClaimDesk) -> None:
    found = json.loads(await desk.call(READ, {"start": "now", "pass_first": False, "moves": []}))
    assert any("c6" in part["text"] for part in found["reading"])


async def test_room_keeps_claims_between_questions(engine: RememberingEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    line = [*_TAKE["moves"], "c2c6"]  # 상대의 응수는 깊이에 따라 달라서 넣지 않는다
    model = Scripted((WEIGH, _TAKE), _show("좋아요.", (), ("1", "works")), _show("비숍이 나와요.", line, ("1", "costly")), _show("아까 본 대로예요.", (), ("1", "costly")))
    monkeypatch.setattr("app.tutor.connect._model", lambda settings: model)
    room, notes = Room(engine, TutorSettings(kind="fake"), _QUICK), list[str]()
    first = await room.ask("그냥 퀸으로 먹으면 안 돼?", notes.append)
    assert [c["code"] for c in first["claims"]] == ["costly"] and len(first["sent_back"]) == 1
    assert [f["move"] for f in first["steps"][0]["frames"]] == [None, *line]
    assert "c6 폰" in notes[0]
    again = await room.ask("정말?")
    assert again["claims"][0]["used"]
    room.open(SPOTS["late"].fen, "white")
    assert not room._past


def test_tool_schemas_require_every_field() -> None:
    for tool in TOOLS:
        assert set(tool.schema["required"]) == set(tool.schema["properties"])


def test_gemini_is_the_default_and_the_key_stays_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("TUTOR", "TUTOR_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TUTOR", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    chosen = settings()
    assert (chosen.kind, chosen.model, chosen.api_key) == ("gemini", rooms.DEFAULT_MODEL, "secret-key")
    assert "secret-key" not in repr(chosen)


async def test_gemini_signatures_return_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    """도구를 부른 답에 붙은 서명을 그대로 돌려주지 않으면 Gemini가 다음 요청을 거절한다. 붐빌 때는 한 번 더 묻는다."""
    monkeypatch.setattr("app.tutor.openai_model.RETRY_S", 0)
    sent: list[dict[str, Any]] = []
    called = {"id": "a", "type": "function", "function": {"name": READ, "arguments": "{}"}, "extra_content": {"google": {"thought_signature": "s1"}}}

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            return httpx.Response(503)
        message = {"role": "assistant", "tool_calls": [called]} if len(sent) == 2 else {"role": "assistant", "content": "네"}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    talk = OpenAiModel("m", "http://x/v1", "k", effort="low", transport=httpx.MockTransport(answer)).open("", TOOLS)
    turn = await talk.send("왜?")
    await talk.send(results=[ToolResult(turn.calls[0], "{}")])
    assert sent[2]["messages"][2]["tool_calls"] == [called] and sent[0]["reasoning_effort"] == "low"


@pytest.fixture
def web(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(server.create(TutorSettings(kind="fake"), tmp_path / "web.sqlite", _QUICK), base_url="http://127.0.0.1") as client:
        yield client


def test_page_plays_moves_and_answers(web: TestClient) -> None:
    assert 'symbol id="K"' in web.get("/").text and "뒤처진 c6 폰" in web.get("/").text
    assert web.post("/move", json={"uci": "a6a5"}).json()["moves"] == ["a6a5"]
    assert web.post("/move", json={"uci": "a6a5"}).status_code == 422
    told = [json.loads(line) for line in web.post("/ask", json={"text": "왜?"}).text.splitlines()]
    assert len(told[-1]["answer"]["steps"][1]["frames"]) == 3
    assert web.post("/move", json={"ply": 0}).json()["moves"] == []
    assert web.post("/open", json={"fen": "엉뚱한 글"}).status_code == 422
    assert web.post("/open", json={"spot": "king"}).json()["side"] == "black"


def test_page_is_closed_to_other_sites(web: TestClient) -> None:
    assert web.post("/ask", json={"text": "왜?"}, headers={"origin": "http://evil.example"}).status_code == 403
    assert web.get("/state", headers={"host": "evil.example"}).status_code == 403


@pytest.mark.parametrize(
    ("body", "asked"),
    [('{"details":[{"retryDelay": "0s"}]}', 2), ('{"quotaId":"PerDayPerProject","retryDelay": "0s"}', 1), ('{"retryDelay": "3600s"}', 1), ("", 2), ('{"code": "insufficient_quota"}', 1)],
)
async def test_minute_limits_are_waited_out_but_daily_ones_are_told(body: str, asked: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.tutor.openai_model.RETRY_S", 0)
    sent: list[int] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(1)
        return httpx.Response(429, text=body) if len(sent) == 1 else httpx.Response(200, json={"choices": [{"message": {"content": "네"}}]})

    talk = OpenAiModel("m", "http://x/v1", transport=httpx.MockTransport(answer)).open("", TOOLS)
    if asked == 2:
        assert (await talk.send("왜?")).text == "네"
    else:
        with pytest.raises(TutorError, match="1시간 0분" if "3600" in body else "한도"):
            await talk.send("왜?")
    assert len(sent) == asked


def _say(about: str, say: str, moves: Sequence[str] = ()) -> dict[str, Any]:
    return {**_show(say, moves)[1], "about": about}


async def test_guesses_are_sent_back(engine: RememberingEngine) -> None:
    def fresh(asked: str) -> ClaimDesk:
        return ClaimDesk(engine, _C6, _C6, Side.WHITE, depth=12, gauge=_QUICK, asked=asked)

    guess = _say("board", "그건 안 돼요. 비숍이 나와서 룩이 잡혀요.")
    desk = fresh("퀸으로 먹으면 안 돼?")
    await desk.glance("now")  # 미리 알려 준 수순은 사용자의 생각을 확인한 것이 아니다
    for told in (guess, {k: v for k, v in guess.items() if k != "about"}, _say("general", "c6 폰은 약해요."), _say("ask_back", "좋은 수예요.")):
        with pytest.raises(Rejected, match="확인한 것이 없습니다"):
            await desk.admit(told)
    assert await desk.admit(_say("ask_back", "b4로 미는 수를 말하는 건가요?"))
    assert await desk.admit(_say("general", "핀은 뒤의 기물 때문에 못 움직이는 모양이에요."))
    with pytest.raises(Rejected, match="확인한 것이 없습니다"):
        await fresh("c6은 왜 약해?").admit(_say("general", "뒤처진 폰이라 그래요."))
    await desk.call("best_moves", {"start": "now", "moves": []})
    assert await desk.admit(guess)


async def test_answer_written_before_seeing_the_result_waits(engine: RememberingEngine) -> None:
    class Hasty(Scripted):
        async def send(self, text: str = "", results: Sequence[ToolResult] = ()) -> ModelTurn:
            turn = await super().send(text, results)
            return ModelTurn(calls=(*turn.calls, ToolCall("w", WEIGH, _TAKE))) if len(self.messages) == 1 else turn

    model = Hasty(_show("먹으면 좋아요."), _show("비숍이 나와서 아쉬워요.", (), ("1", "costly")))
    tutor = Tutor(model, engine, TutorConfig(depth=12), guide(lambda *a, **k: ClaimDesk(*a, **k, gauge=_QUICK)))
    answer = await tutor.answer("퀸으로 먹을까?", TutorScene(now=_C6, user=Side.WHITE, scene=_C6))
    assert answer.steps[0].say.startswith("비숍") and [r.failed for r in model.results] == [True, False]


async def test_finished_questions_keep_only_what_is_talked_about() -> None:
    weighed = json.dumps({"id": "1", "claim": "c", "verdict": "costly", "facts": "룩을 잃어요", "lines": {"mine": ["a1a2"] * 50}}, ensure_ascii=False)
    told = json.loads(brief("tool", weighed))
    assert told["verdict"] == "costly" and told["facts"] and "lines" not in told
    assert brief("user", "<상황>\n엔진이 본 now: {...}\n</상황>\n사용자의 말: 왜?") == "<상황>\n</상황>\n사용자의 말: 왜?"

    called = {"id": "a", "type": "function", "function": {"name": WEIGH, "arguments": "{}"}, "extra_content": {"google": {"thought_signature": "s1"}}}
    message = {"role": "assistant", "content": None, "refusal": None, "reasoning_content": "생각", "tool_calls": [called]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{"message": message}]}))
    talk = OpenAiModel("m", "http://x/v1", transport=transport).open("", TOOLS)
    turn = await talk.send("왜?")
    mark = talk.mark()
    await talk.send(results=[ToolResult(turn.calls[0], weighed)])
    talk.condense(mark, brief)
    kept = {"role": "assistant", "reasoning_content": "생각", "tool_calls": [called]}
    assert talk.messages[1] == talk.messages[3] == kept  # 빈 칸만 빼고, 모델이 되돌려 받아야 하는 것은 남긴다
    assert talk.messages[0]["content"] == "왜?" and "lines" not in talk.messages[2]["content"]


def test_effort_reaches_every_model_when_chosen() -> None:
    from app.tutor.connect import _model

    def chosen(kind: str, effort: str) -> str:
        model = _model(TutorSettings(kind=kind, model="m", base_url="http://x/v1", api_key="k", effort=effort))
        assert isinstance(model, OpenAiModel)
        return model._effort

    assert [chosen("gemini", ""), chosen("openai", ""), chosen("compatible", "high")] == ["low", "", "high"]


_PGN = '[White "a"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *'


def test_a_game_is_loaded_and_walked_through(web: TestClient) -> None:
    told = web.post("/open", json={"pgn": _PGN, "side": "black"}).json()
    assert (told["game"], told["ply"], told["side"]) == (["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"], 0, "black")
    told = web.post("/move", json={"game": 5}).json()
    assert told["last"] == "f1b5" and told["turn"] == "black" and told["moves"] == []
    assert web.post("/move", json={"uci": "g8f6"}).json()["moves"] == ["g8f6"]
    assert web.post("/move", json={"game": 99}).json()["ply"] == 6
    assert web.post("/open", json={"pgn": "엉뚱한 글"}).status_code == 422
    assert web.post("/open", json={"pgn": "1. e4 e5 2. Ke5"}).status_code == 422


def test_each_tab_has_its_own_board(web: TestClient) -> None:
    web.post("/open", json={"spot": "king"}, headers={"x-tab": "a"})
    web.post("/move", json={"uci": "a6a5"}, headers={"x-tab": "b"})
    assert web.get("/state", headers={"x-tab": "a"}).json()["side"] == "black"
    assert web.get("/state", headers={"x-tab": "b"}).json()["moves"] == ["a6a5"]


async def test_aim_arrows_follow_the_measured_claim(engine: RememberingEngine, monkeypatch: pytest.MonkeyPatch) -> None:
    hit = {**_TAKE, "moves": ["a6a5"], "move": "d1c2", "relation": "hits"}
    weighed = await ClaimDesk(engine, _C6, _C6, Side.WHITE, depth=14, gauge=_QUICK).call(WEIGH, hit)
    model = Scripted((WEIGH, hit), _show("퀸이 c6 폰을 겨눠요.", ["a6a5", "d1c2"], ("1", json.loads(weighed)["verdict"])))
    monkeypatch.setattr("app.tutor.connect._model", lambda settings: model)
    told = await Room(engine, TutorSettings(kind="fake"), _QUICK).ask("퀸으로 겨누면?")
    assert [f["aims"] for f in told["steps"][0]["frames"]] == [[], [], ["c2c6"]] and told["checked"]


async def test_skipping_through_a_game_leaves_the_engine_ready(tmp_path: Path) -> None:
    """대국을 빨리 넘기면 미리 보던 분석이 잇달아 취소되고, 기다림 없이 다음 분석이 온다."""
    board, fens = chess.Board(), list[str]()
    for san in "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O".split():
        board.push_san(san)
        fens.append(board.fen())
    async with RememberingEngine(tmp_path / "stop.sqlite") as found:
        for round_ in range(6):
            tasks = list[asyncio.Task[Any]]()
            for n, fen in enumerate(fens[round_ : round_ + 5]):
                if tasks:
                    tasks[-1].cancel()
                tasks.append(asyncio.create_task(found.analyze_position(fen, 3, depth=22)))
                await asyncio.sleep(0.0002 if n else 0.15)  # 첫 분석이 멈추는 사이에 다음 것들이 온다
            tasks[-1].cancel()
            async with asyncio.timeout(10):
                assert (await found.analyze_position(fens[-1 - round_], 1, depth=8)).lines
            assert all(isinstance(x, asyncio.CancelledError) for x in await asyncio.gather(*tasks, return_exceptions=True))
