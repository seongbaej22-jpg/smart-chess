"""모델을 얹은 문답: 모델이 채운 칸을 엔진이 재고, 잰 것과 다른 답은 화면에 나가지 않는다."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from app.core.schemas import Side
from app.tutor.connect import TutorSettings
from app.tutor.desk import SHOW, Rejected
from app.tutor.models import History, ModelTurn, ToolCall, ToolResult, ToolSpec, TutorError
from app.tutor.openai_model import OpenAiModel
from experiments.review_loop.ask import room as rooms
from experiments.review_loop.ask import server
from experiments.review_loop.ask.desk import CHECK, READ, TOOLS, WEIGH, ClaimDesk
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
    return SHOW, {"claims": [{"id": i, "verdict": v} for i, v in claims], "steps": [step]}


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
    [('{"details":[{"retryDelay": "0s"}]}', 2), ('{"quotaId":"PerDayPerProject","retryDelay": "0s"}', 1), ('{"retryDelay": "3600s"}', 1), ("", 1)],
)
async def test_minute_limits_are_waited_out_but_daily_ones_are_told(body: str, asked: int, monkeypatch: pytest.MonkeyPatch) -> None:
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
