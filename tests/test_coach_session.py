"""3단계 통합 테스트: 라우터, Beat 생성, 세션, 고장 복구, 웹 소켓.

LLM 서버 없이 FallbackRuleCoach로 실행한다. 분석은 실제 Stockfish를 쓰므로 정확한 점수
대신 국면의 성격과 판의 상태를 확인한다.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Callable, Iterator
from typing import Any

import chess
import httpx
import pytest
from coach_table import DEPTH, MOCK_LLM, Clock, as_slots, ask, open_table
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from app.analyzer.fact_extractor import FactExtractor
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.beat_generator import BeatGenerator
from app.coach.grounding import FactScope
from app.coach.llm_client import (
    FallbackRuleCoach,
    LlmClient,
    LlmConfig,
    LlmOutputError,
    LlmUnavailableError,
)
from app.coach.router import LlmRoute, Router
from app.coach.schemas import (
    Actor,
    BeatRequest,
    CoachScript,
    CoachTool,
    DecisionSource,
    HandMove,
    HandPlacement,
    RecoveryStatus,
    RollbackScope,
    ScriptSource,
    SessionMode,
)
from app.core.schemas import (
    HardwareAck,
    IllegalMoveFact,
    IllegalReason,
    MotionCommand,
    MoveAction,
    PieceTransfer,
    SessionState,
    UndoAction,
)
from app.hardware.base import HardwareError
from app.hardware.hand_board import HandBoard
from app.hardware.motion_planner import MotionPlanningError
from app.hardware.virtual_board import VirtualBoard
from app.main import SAMPLES, Settings, create_app
from app.plugins.voice_tts import WebSocketTTS

HANGING_QUEEN = "r1bqkbnr/pppp1ppp/2n5/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR w KQkq - 2 3"
PINNED_KNIGHT = "r1bqk2r/ppp2ppp/2n2n2/3pp3/1b1PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 6"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
OPPONENT_QUESTION = "여기서 상대가 이렇게 할 수도 있나?"


def hand_move(uci: str, piece: str) -> HandMove:
    return HandMove(uci=uci, piece=piece, legal=True, at=0)


def moves_of(script: CoachScript) -> list[str]:
    return [b.board_action.uci for b in script.beats if isinstance(b.board_action, MoveAction)]


async def until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0.002)


# --- ① 혼잣말, 확정 착수, 단독 좌표 -------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "아 여기 둘까, 저렇게 하면 안 되는데",
        "음 이거 어떡하지",
        "아 실수했네",
        "핸드폰 어디 뒀지",  # '폰'이 들어 있지만 기물이 아니다
        "킹받네 진짜",
        "결정 못 하겠네",
        OPPONENT_QUESTION,
    ],
)
async def test_self_talk_in_play_is_ignored_without_llm(text: str) -> None:
    def explode(request: httpx.Request) -> httpx.Response:
        raise AssertionError("혼잣말에 LLM을 불렀다")

    async with LlmClient(LlmConfig(), transport=httpx.MockTransport(explode)) as llm:
        decision = await Router(llm).route(ask(text, SessionMode.PLAY, hand_move("e2e4", "P")))
    assert (decision.tool, decision.source) == (CoachTool.IGNORE, DecisionSource.FILTER)


async def test_self_talk_filter_is_fast() -> None:
    router = Router()
    request = ask("아 여기 둘까, 저렇게 하면 안 되는데", SessionMode.PLAY)
    started = time.perf_counter()
    for _ in range(1000):
        await router.route(request)
    assert time.perf_counter() - started < 0.5  # 목표는 한 번에 0.1ms, 느린 CI를 고려한 상한


@pytest.mark.parametrize(
    ("text", "tool", "uci"),
    [
        ("e2e4", CoachTool.BARE_MOVE, "e2e4"),
        ("e4", CoachTool.BARE_MOVE, "e2e4"),
        ("나이트 f3", CoachTool.BARE_MOVE, "g1f3"),
        ("e4 둘게", CoachTool.COMMIT_MOVE, "e2e4"),
        ("e2 폰을 e4로 옮겨줘", CoachTool.COMMIT_MOVE, "e2e4"),
        ("Nf3 확정", CoachTool.COMMIT_MOVE, "g1f3"),
        ("확정", CoachTool.COMMIT_MOVE, None),
        ("e4 둘까", CoachTool.IGNORE, None),
        ("아직 확정하지 마", CoachTool.IGNORE, None),
        ("룩 e4 둘게", CoachTool.BARE_MOVE, None),  # 갈 수 없는 기물을 다른 수로 바꾸지 않는다
        ("힌트 줘", CoachTool.SUGGEST_BEST, None),
        ("Nf3 두면 어때?", CoachTool.WHAT_IF_MOVE, "g1f3"),
    ],
)
async def test_play_mode_tools(text: str, tool: CoachTool, uci: str | None) -> None:
    decision = await Router().route(ask(text, SessionMode.PLAY))
    assert (decision.tool, decision.uci) == (tool, uci)


@pytest.mark.parametrize(
    ("text", "tool"),
    [
        ("왜 실수야?", CoachTool.EXPLAIN_MISTAKE),
        ("지금 누가 유리해?", CoachTool.EXPLAIN_POSITION),
        ("뭐가 제일 좋아?", CoachTool.SUGGEST_BEST),
        ("그 다음은?", CoachTool.CONTINUE_LINE),
        ("알겠어", CoachTool.ROLLBACK),
        ("퀸 e5 두면 어때?", CoachTool.BARE_MOVE),  # 갈 수 있는 기물이 없으면 되묻는다
        ("오늘 날씨 어때?", CoachTool.OUT_OF_SCOPE),
        ("배고프다", CoachTool.IGNORE),
    ],
)
async def test_review_mode_tools(text: str, tool: CoachTool) -> None:
    assert (await Router().route(ask(text))).tool is tool


async def test_ambiguous_piece_is_asked_back_instead_of_guessed() -> None:
    fen = "4k3/8/8/8/8/8/8/R3K2R w - - 0 1"
    decision = await Router().route(ask("룩 d1 둘게", SessionMode.PLAY, fen=fen))
    assert decision.uci == "a1d1"
    fen = "4k3/8/8/8/8/8/4K3/R6R w - - 0 1"
    decision = await Router().route(ask("룩 d1 둘게", SessionMode.PLAY, fen=fen))
    assert (decision.tool, decision.uci) == (CoachTool.BARE_MOVE, None)
    assert decision.candidates == ("a1d1", "h1d1")


async def test_bare_move_waits_for_confirmation() -> None:
    async with open_table() as table:
        await table.say("e2e4")
        assert table.session.pending_move == "e2e4"
        assert table.hardware.commands == []

        await table.say("아 여기 둘까, 저렇게 하면 안 되는데")
        assert table.session.pending_move == "e2e4"

        await table.say("확정")
        assert table.session.fen == AFTER_E4
        assert not table.session.pending_move
        table.assert_in_sync()

        await table.say("취소")  # 대국 중 취소는 마지막 수를 무른다
        assert table.session.fen == chess.STARTING_FEN
        table.assert_in_sync()


async def test_illegal_hand_move_in_play_is_put_back_automatically() -> None:
    async with open_table(PINNED_KNIGHT) as table:
        before = table.hardware.placement
        await table.move("c3", "d5")
        await until(lambda: table.hardware.placement == before)
        await until(lambda: table.session.state is SessionState.READY)
        assert table.session.fen == PINNED_KNIGHT
        table.assert_in_sync()


# --- ② 손 이동 + 지시어 ----------------------------------------------------------


async def test_deictic_question_is_bound_to_recent_hand_move() -> None:
    hand = hand_move("e7e5", "p")
    for text in (OPPONENT_QUESTION, "이거 여기 두면 안 돼?", "이렇게 가면 어때"):
        decision = await Router().route(ask(text, hand=hand, fen=AFTER_E4))
        assert (decision.tool, decision.uci) == (CoachTool.WHAT_IF_MOVE, "e7e5")
        assert (decision.actor, decision.from_hand) == (Actor.OPPONENT, True)
    # 다른 뜻이 분명하면 손 이동에 묶지 않는다.
    assert (await Router().route(ask("여기서 최선은 뭐야?", hand=hand))).tool is CoachTool.SUGGEST_BEST
    # 손 이동이 없으면 짐작하지 않는다.
    assert (await Router().route(ask(OPPONENT_QUESTION))).uci is None


async def test_legal_hand_move_question_is_refuted_on_the_board() -> None:
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW) as table:
        before = table.hardware.placement
        await table.move("h5", "e5")
        table.clock.now += 4.9
        decision = await table.say("이거 여기 두면 안 돼?")
        assert (decision.tool, decision.uci) == (CoachTool.WHAT_IF_MOVE, "h5e5")
        assert decision.actor is Actor.ME

        script = table.last_script()
        assert moves_of(script) == ["c6e5"]  # 이미 손으로 둔 퀸은 다시 옮기지 않고 반박만 둔다
        assert any("나이트가 e5의 퀸을" in beat.speak for beat in script.beats)
        assert table.hardware.placement["e5"] == "n"
        assert table.session.exploring_depth == 1
        table.assert_in_sync()

        await table.say("알겠어")
        assert table.session.fen == HANGING_QUEEN
        assert table.hardware.placement == before


async def test_opponent_move_out_of_turn_is_explored_as_a_pass() -> None:
    """내 차례에 상대 기물을 옮기며 묻는 말. 한 수 쉰 것으로 가정하고 되돌릴 때 함께 지운다."""
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW) as table:
        await table.move("g8", "f6")
        decision = await table.say(OPPONENT_QUESTION)
        assert (decision.uci, decision.actor) == ("g8f6", Actor.OPPONENT)
        assert "백 차례지만" in table.last_script().beats[0].speak
        table.assert_in_sync()
        await table.say("알겠어")
        assert table.session.fen == HANGING_QUEEN
        table.assert_in_sync()

        # 손을 대지 않고 말로만 물어도 같다.
        await table.say("상대가 나이트 f6 두면 어떻게 돼?")
        assert moves_of(table.last_script())[0] == "g8f6"
        await table.say("알겠어")
        assert table.session.fen == HANGING_QUEEN
        table.assert_in_sync()


async def test_pinned_hand_move_is_refused_and_put_back() -> None:
    async with open_table(PINNED_KNIGHT, SessionMode.REVIEW) as table:
        before = table.hardware.placement
        await table.move("c3", "d5")  # 잡힌 폰도 대피소로 치워진 상태
        assert table.hardware.placement["d5"] == "N"
        table.assert_in_sync()
        decision = await table.say(OPPONENT_QUESTION)
        assert (decision.tool, decision.uci) == (CoachTool.WHAT_IF_MOVE, "c3d5")

        script = table.last_script()
        assert moves_of(script) == []  # 반박 수순을 보여 주지 않는다
        assert script.beats[-1].board_action == UndoAction(count=1)
        assert any("핀" in beat.speak and "b4 비숍" in beat.speak for beat in script.beats)
        assert table.session.fen == PINNED_KNIGHT
        assert table.hardware.placement == before
        assert (table.session.exploring_depth, table.session.state) == (0, SessionState.READY)


async def test_hand_move_expires_after_five_seconds() -> None:
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW) as table:
        await table.move("h5", "e5")
        assert table.session.recent_hand_move is not None
        table.clock.now += 5.1
        assert table.session.recent_hand_move is None
        assert (await table.say("이거 여기 두면 안 돼?")).uci is None


async def test_human_can_put_the_illegal_move_back_by_hand() -> None:
    async with open_table(PINNED_KNIGHT, SessionMode.REVIEW) as table:
        before = table.hardware.placement
        await table.move("c3", "d5")
        await table.move("d5", "c3")
        assert table.hardware.commands == []
        assert table.hardware.placement == before
        assert table.session.exploring_depth == 0
        table.assert_in_sync()


@pytest.mark.parametrize(
    ("fen", "src", "dst", "after"),
    [
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5", "d6", "4k3/8/3P4/8/8/8/8/4K3 b - - 0 1"),
        ("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1", "g1", "4k3/8/8/8/8/8/8/5RK1 b - - 1 1"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7", "a8", "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1"),
        ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4", "d5", "4k3/8/8/3P4/8/8/8/4K3 b - - 0 1"),
    ],
)
async def test_special_moves_are_recognised_from_hall_sensors(
    fen: str, src: str, dst: str, after: str
) -> None:
    async with open_table(fen) as table:
        await table.move(src, dst)
        assert table.session.fen == after
        table.assert_in_sync()


# --- ③ 배리어 → 중첩 질문 → 롤백 ---------------------------------------------------


class FakeBrowser:
    """tts_speak을 받아 두고, 테스트가 정한 때에 TTS_DONE을 보낸다."""

    def __init__(self, tts: WebSocketTTS, *, auto: bool = False) -> None:
        self.tts = tts
        self.auto = auto
        self.speaking: list[str] = []
        self.cancelled: list[str] = []
        tts.attach(self.receive)

    def receive(self, message: dict[str, str]) -> None:
        if message["type"] == "tts_cancel":
            self.cancelled.append(message["id"])
            return
        self.speaking.append(message["id"])
        if self.auto:
            asyncio.get_running_loop().call_soon(self.tts.finish, message["id"])

    def done(self) -> None:
        assert self.tts.finish(self.speaking[-1])


async def test_beat_waits_for_tts_done_from_the_browser() -> None:
    tts = WebSocketTTS()
    browser = FakeBrowser(tts)
    async with open_table(speech=tts) as table:
        task = asyncio.create_task(table.say("e4 둘게"))
        await until(lambda: len(browser.speaking) == 1 and table.hardware.placement.get("e4") == "P")
        await asyncio.sleep(0.02)
        assert not task.done(), "HW_ACK만 왔는데 Beat가 끝났다"
        assert not tts.finish("다른-문장")
        browser.done()
        await asyncio.wait_for(task, 5)
        assert table.session.state is SessionState.READY


async def test_interrupt_cancels_browser_speech_and_disconnect_releases_it() -> None:
    tts = WebSocketTTS()
    browser = FakeBrowser(tts)
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW, speech=tts) as table:
        task = asyncio.create_task(table.say("Qxe5 두면 어때?"))
        await until(lambda: len(browser.speaking) == 1)
        table.session.interrupt()
        await asyncio.wait_for(task, 5)
        assert browser.cancelled == browser.speaking
        table.assert_in_sync()

        task = asyncio.create_task(table.say("지금 누가 유리해?"))
        await until(lambda: len(browser.speaking) == 2)
        tts.detach(browser.receive)  # 브라우저가 닫혀도 해설이 멈춰 있지 않는다
        await asyncio.wait_for(task, 5)


async def test_nested_questions_then_full_rollback() -> None:
    tts = WebSocketTTS()
    browser = FakeBrowser(tts, auto=True)
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW, speech=tts) as table:
        before = table.hardware.placement
        await table.say("Qxe5 두면 어떻게 돼?")
        first = table.session.board.ply
        assert (table.session.exploring_depth, first) == (1, 2)
        assert table.session.anchor_fen == HANGING_QUEEN

        assert (await table.say("그 다음은?")).tool is CoachTool.CONTINUE_LINE
        assert table.session.exploring_depth == 2
        assert table.session.board.ply == first + 2
        table.assert_in_sync()

        third = sorted(move.uci() for move in table.session.board.board().legal_moves)[0]
        await table.say(f"{third} 두면?")  # 세 번째 겹
        assert table.session.exploring_depth == 3
        await table.say("왜 실수야?")  # 기물을 움직이지 않는 질문은 겹을 늘리지 않는다
        assert table.session.exploring_depth == 3
        table.assert_in_sync()

        await table.say("알겠어")
        assert table.session.fen == HANGING_QUEEN
        assert table.hardware.placement == before
        assert table.session.exploring_depth == 0 and not table.session.anchor_fen
        assert table.session.state is SessionState.READY
        assert len(browser.speaking) > 8


async def test_new_question_interrupts_and_latest_wins() -> None:
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW) as table:
        await asyncio.gather(
            table.say("Qxe5 두면 어때?"), table.say("힌트 줘"), table.say("알겠어")
        )
        assert table.session.fen == HANGING_QUEEN
        assert table.session.exploring_depth == 0
        table.assert_in_sync()


async def test_step_rollback_and_mode_switch_return_to_the_game() -> None:
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW) as table:
        await table.say("Qxe5 두면 어때?")
        once = table.session.fen
        await table.say("그 다음은?")
        await table.say("취소")
        assert (table.session.fen, table.session.exploring_depth) == (once, 1)
        await table.say("대국으로 돌아가자")
        assert table.session.mode is SessionMode.PLAY
        assert table.session.fen == HANGING_QUEEN
        table.assert_in_sync()


async def test_committing_during_exploration_plays_on_the_main_line() -> None:
    async with open_table() as table:
        await table.say("d4 두면 어때?")
        assert table.session.exploring_depth == 1
        await table.say("e4 둘게")
        assert (table.session.fen, table.session.exploring_depth) == (AFTER_E4, 0)
        table.assert_in_sync()


async def test_mistake_question_explains_the_last_game_move() -> None:
    async with open_table(HANGING_QUEEN) as table:
        await table.move("h5", "e5")
        played = table.session.fen
        await table.session.set_mode(SessionMode.REVIEW)
        table.clock.now += 10
        await table.say("왜 실수야?")
        assert table.last_script().tool is CoachTool.EXPLAIN_MISTAKE
        assert moves_of(table.last_script()) == ["c6e5"]
        await table.say("알겠어")
        assert table.session.fen == played
        table.assert_in_sync()


async def test_hint_in_play_does_not_move_pieces() -> None:
    async with open_table() as table:
        await table.say("힌트 줘")
        script = table.last_script()
        assert moves_of(script) == [] and script.beats[0].highlight is not None
        await table.say("그 다음은?")  # 보여 주던 수순이 없으므로 아무것도 하지 않는다
        assert table.hardware.commands == []


async def test_finished_game_is_explained_without_analysis() -> None:
    mated = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    async with open_table(mated, SessionMode.REVIEW) as table:
        for text in ("뭐가 제일 좋아?", "지금 누가 유리해?", "그 다음은?"):
            await table.say(text)
            assert "체크메이트" in table.last_script().beats[0].speak
        assert table.session.state is SessionState.READY


# --- ④ 고장 복구 ----------------------------------------------------------------


async def test_fault_before_motion_recovers_in_sync() -> None:
    async with open_table() as table:
        table.hardware.fail_next_command()
        await table.say("e4 둘게")
        assert (table.session.state, table.session.fault) == (SessionState.FAULT, "주입된 고장")

        await table.say("d4 둘게")  # 고장 중에는 아무것도 움직이지 않는다
        assert len(table.hardware.commands) == 1

        report = await table.session.recover_from_fault()
        assert (report.status, report.fault) == (RecoveryStatus.IN_SYNC, "주입된 고장")
        assert report.scanned_locations == 96
        assert not table.hardware.halted
        await table.say("e4 둘게")
        assert table.session.fen == AFTER_E4
        table.assert_in_sync()


async def test_half_finished_capture_is_repaired_by_rfid_rescan() -> None:
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW) as table:
        before = table.hardware.placement
        table.hardware.fail_next_command(after_transfers=1)
        await table.say("Qxe5 두면 어때?")
        assert table.session.state is SessionState.FAULT
        assert "e5" not in table.hardware.placement  # 폰만 치우고 멈췄다
        assert table.hardware.placement != table.session.board.placement()

        report = await table.session.recover_from_fault()
        assert report.status is RecoveryStatus.REPAIRED
        assert table.hardware.placement == before
        assert table.session.fen == HANGING_QUEEN
        assert (table.session.exploring_depth, table.session.state) == (0, SessionState.READY)
        table.assert_in_sync()


async def test_fault_during_rollback_keeps_the_way_back() -> None:
    async with open_table(HANGING_QUEEN, SessionMode.REVIEW) as table:
        before = table.hardware.placement
        await table.say("Qxe5 두면 어때?")
        table.hardware.fail_next_command(after_transfers=2)
        await table.say("알겠어")
        assert table.session.state is SessionState.FAULT
        assert (await table.session.recover_from_fault()).status is RecoveryStatus.REPAIRED
        assert table.session.exploring_depth == 1
        await table.say("알겠어")
        assert (table.session.fen, table.hardware.placement) == (HANGING_QUEEN, before)


class LostAckBoard(VirtualBoard):
    """기물은 다 옮겼지만 ACK가 사라지는 하드웨어."""

    lose_next_ack = False

    async def execute(self, command: MotionCommand) -> HardwareAck:
        ack = await super().execute(command)
        if self.lose_next_ack:
            self.lose_next_ack = False
            raise HardwareError("USB 분리")
        return ack


async def test_finished_move_with_lost_ack_is_committed() -> None:
    hardware = LostAckBoard(HandBoard().placement(), time_scale=0)
    async with open_table(hardware=hardware) as table:
        hardware.lose_next_ack = True
        await table.say("e4 둘게")
        assert (table.session.state, table.session.fen) == (SessionState.FAULT, chess.STARTING_FEN)
        assert hardware.halted
        report = await table.session.recover_from_fault()
        assert report.status is RecoveryStatus.COMMITTED
        assert table.session.fen == report.fen == AFTER_E4
        assert not hardware.halted
        table.assert_in_sync()


async def test_unexplained_difference_is_reported_until_a_human_fixes_it() -> None:
    async with open_table() as table:
        table.hardware.fail_next_command()
        await table.say("e4 둘게")
        table.hardware.human_move([PieceTransfer(piece="N", src="b1", dst="a3")])

        report = await table.session.recover_from_fault()
        assert (report.status, report.recovered) == (RecoveryStatus.MISMATCH, False)
        assert {(m.location, m.expected, m.actual) for m in report.mismatches} == {
            ("b1", "N", None),
            ("a3", None, "N"),
        }
        assert table.session.fault == "주입된 고장"  # 아직 고장 상태다
        assert len(table.hardware.commands) == 1  # 이유를 모르면 기물을 움직이지 않는다

        table.hardware.human_move([PieceTransfer(piece="N", src="a3", dst="b1")])
        assert (await table.session.recover_from_fault()).status is RecoveryStatus.IN_SYNC
        assert table.session.state is SessionState.READY


async def test_dead_hardware_stays_in_fault() -> None:
    async with open_table() as table:
        table.hardware.fail_next_command()
        await table.say("e4 둘게")
        await table.hardware.close()
        report = await table.session.recover_from_fault()
        assert report.status is RecoveryStatus.HARDWARE_ERROR
        assert table.session.state is SessionState.FAULT
        await table.hardware.connect()
        assert (await table.session.recover_from_fault()).recovered


# --- ⑤ 웹 소켓 -------------------------------------------------------------------


@pytest.fixture
def web() -> Iterator[TestClient]:
    settings = Settings(llm=MOCK_LLM, hardware_time_scale=0, analysis_depth=DEPTH)
    with TestClient(create_app(settings)) as client:
        yield client


class Browser:
    """index.html처럼 동작하는 클라이언트. tts_speak에는 곧바로 TTS_DONE으로 답한다."""

    def __init__(self, socket: WebSocketTestSession) -> None:
        self.socket = socket
        self.log: list[dict[str, Any]] = []
        self.state: dict[str, Any] = {}

    def send(self, **message: Any) -> None:
        self.socket.send_json(message)

    def wait(self, condition: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        for _ in range(2000):
            message: dict[str, Any] = self.socket.receive_json()
            self.log.append(message)
            if message["type"] == "state":
                self.state = message
            elif message["type"] == "tts_speak":
                self.send(type="TTS_DONE", id=message["id"])
            if condition(message):
                return message
        raise AssertionError("기다리던 메시지가 오지 않았다")

    def wait_event(self, kind: str) -> dict[str, Any]:
        message = self.wait(lambda m: m["type"] == "event" and m["event"]["type"] == kind)
        event: dict[str, Any] = message["event"]
        return event

    def wait_state(self, **expected: Any) -> dict[str, Any]:
        return self.wait(
            lambda m: m["type"] == "state" and all(m[k] == v for k, v in expected.items())
        )


def test_page_and_piece_images_are_served(web: TestClient) -> None:
    page = web.get("/")
    assert page.status_code == 200 and "speechSynthesis" in page.text
    assert web.get("/replay").status_code == 200
    assert web.get("/pieces/wN.svg").headers["content-type"] == "image/svg+xml"
    assert web.get("/pieces/xx.svg").status_code == 404


def test_websocket_question_drives_the_whole_pipeline(web: TestClient) -> None:
    with web.websocket_connect("/ws") as socket:
        browser = Browser(socket)
        hello = browser.wait(lambda m: m["type"] == "hello")
        assert [s["id"] for s in hello["samples"]] == ["blunder", "pin", "positional", "space"]
        assert hello["state"]["fen"] == chess.STARTING_FEN

        browser.send(type="load_sample", sample_id="blunder")
        browser.wait_state(fen=HANGING_QUEEN, sample_id="blunder")
        browser.send(type="set_mode", mode="REVIEW")
        browser.wait_state(mode="REVIEW")
        browser.send(type="hand_move", src="h5", dst="e5")
        assert browser.wait_event("hand_move_detected")["move"]["uci"] == "h5e5"
        browser.send(type="utterance", text="이거 여기 두면 안 돼?")

        decision = browser.wait_event("router_decided")["decision"]
        assert (decision["tool"], decision["uci"]) == ("WHAT_IF_MOVE", "h5e5")
        facts = browser.wait_event("facts_extracted")["facts"]
        assert (facts["grade"], facts["refutation_pv"][0]) == ("blunder", "c6e5")
        report = browser.wait_event("script_finished")["report"]
        assert report["outcome"] == "completed"
        kinds = {m["event"]["type"] for m in browser.log if m["type"] == "event"}
        assert {"beat_started", "speech_finished", "motion_finished", "beat_completed"} <= kinds
        assert any(m["type"] == "tts_speak" for m in browser.log)

        browser.send(type="utterance", text="알겠어")
        browser.wait_state(fen=HANGING_QUEEN, exploring_depth=0, session="ready")


def test_websocket_sends_layers_and_colored_leds(web: TestClient) -> None:
    with web.websocket_connect("/ws") as socket:
        browser = Browser(socket)
        assert "blocked_open_file" in browser.wait(lambda m: m["type"] == "hello")["concepts"]
        browser.send(type="load_sample", sample_id="positional")
        browser.wait_state(sample_id="positional")
        browser.send(type="set_mode", mode="REVIEW")
        browser.wait_state(mode="REVIEW")
        browser.send(type="utterance", text="왜 불리해?")
        assert browser.wait_event("layer_explained")["current_layer"] == 0
        browser.wait_event("script_finished")
        browser.send(type="utterance", text="막고 있으니까 괜찮은 거 아니야?")
        explained = browser.wait_event("layer_explained")
        assert (explained["current_layer"], explained["active_concept_id"]) == (
            2,
            "blocked_open_file",
        )
        groups = browser.wait_event("beat_started")["beat"]["highlight"]["groups"]
        assert {g["role"]: g["color"] for g in groups}["blocker"] == "yellow"
        state = browser.wait(lambda m: m["type"] == "state" and m["explanation"] is not None)
        assert state["explanation"]["current_layer"] in (0, 2)


def test_websocket_fault_injection_and_recovery(web: TestClient) -> None:
    with web.websocket_connect("/ws") as socket:
        browser = Browser(socket)
        browser.send(type="load_sample", sample_id="blunder")
        browser.wait_state(sample_id="blunder")
        before = browser.state["placement"]
        browser.send(type="inject_fault")
        broken = browser.wait_state(session="fault")
        assert broken["fault"] == "주입된 고장" and broken["placement"] != before
        browser.send(type="recover")
        assert browser.wait_event("fault_recovery")["report"]["status"] == "repaired"
        assert browser.wait_state(session="ready")["placement"] == before


def test_websocket_reports_bad_input_and_keeps_running(web: TestClient) -> None:
    with web.websocket_connect("/ws") as socket:
        browser = Browser(socket)
        socket.send_text("{깨진 json")
        browser.wait(lambda m: m["type"] == "error")
        browser.send(type="hand_move", src="e4", dst="e5")
        assert "e4" in browser.wait_event("notice")["text"]
        browser.send(type="hand_move", src="e2", dst="e4")
        browser.wait_state(fen=AFTER_E4)


def test_other_websites_cannot_control_the_board(web: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect):
        with web.websocket_connect("/ws", headers={"origin": "https://evil.example"}):
            pass


# --- LLM 연결 -------------------------------------------------------------------


def llm_with(*answers: str) -> tuple[LlmClient, list[dict[str, Any]]]:
    """정해진 답을 차례로 내는 가짜 OpenAI 호환 서버."""
    requests: list[dict[str, Any]] = []
    remaining = list(answers)

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        content = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return LlmClient(LlmConfig(rewrite=True), transport=httpx.MockTransport(respond)), requests


async def test_invalid_json_is_retried_exactly_once() -> None:
    llm, requests = llm_with("도구는 ROLLBACK입니다", '{"tool": "ROLLBACK"}')
    answer = await llm.complete_json([{"role": "user", "content": "?"}], LlmRoute)
    assert (answer.tool, len(requests)) == ("ROLLBACK", 2)
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    assert "WHAT_IF_MOVE" in schema["properties"]["tool"]["enum"]
    assert "사용할 수 없습니다" in requests[1]["messages"][-1]["content"]

    llm, requests = llm_with('{"tool": "HACK_THE_BOARD"}')
    with pytest.raises(LlmOutputError):
        await llm.complete_json([{"role": "user", "content": "?"}], LlmRoute)
    assert len(requests) == 2


async def test_unreachable_server_falls_back_and_is_not_retried_every_time() -> None:
    attempts = 0

    def refuse(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("연결 거부")

    clock = Clock()
    llm = LlmClient(LlmConfig(), transport=httpx.MockTransport(refuse), clock=clock)
    router = Router(llm)
    for _ in range(3):
        decision = await router.route(ask("지금 판 어때?"))
        assert (decision.tool, decision.source) == (CoachTool.EXPLAIN_POSITION, DecisionSource.RULE)
    assert attempts == 1
    with pytest.raises(LlmUnavailableError):
        await llm.complete_json([], LlmRoute)
    clock.now += 60
    await router.route(ask("지금 판 어때?"))
    assert attempts == 2


async def test_llm_can_choose_a_tool_but_never_a_move() -> None:
    llm, _ = llm_with('{"tool": "WHAT_IF_MOVE"}')
    hand = hand_move("e7e5", "p")
    decision = await Router(llm).route(ask("이 상황 좀 설명해 봐", hand=hand, fen=AFTER_E4))
    assert (decision.source, decision.uci) == (DecisionSource.LLM, "e7e5")
    decision = await Router(llm).route(ask("이 상황 좀 설명해 봐"))  # 손 이동이 없으면 규칙 판정
    assert (decision.tool, decision.uci) == (CoachTool.EXPLAIN_POSITION, None)


@pytest.fixture
async def blunder() -> BeatRequest:
    async with StockfishEngine() as engine:
        facts = await FactExtractor(engine).extract(HANGING_QUEEN, "h5e5", depth=DEPTH)
    return BeatRequest(tool=CoachTool.WHAT_IF_MOVE, question="이거 두면 안 돼?", facts=facts)


async def test_grounded_llm_sentences_are_used_but_moves_are_not_changed(
    blunder: BeatRequest,
) -> None:
    draft = FallbackRuleCoach().script(blunder)
    speaks = [beat.speak for beat in draft.beats]
    speaks[1] = "아쉽지만 퀸을 그냥 내주게 되는 수예요."
    llm, requests = llm_with(as_slots(speaks))
    script = await BeatGenerator(llm).generate(blunder)
    assert (script.source, script.beats[1].speak) == (ScriptSource.LLM, speaks[1])
    assert [b.board_action for b in script.beats] == [b.board_action for b in draft.beats]
    prompt = requests[0]["messages"][1]["content"]
    assert "팩트 JSON" in prompt and HANGING_QUEEN not in prompt


@pytest.mark.parametrize(
    "lie",
    [
        "흑 룩이 h8에서 백 킹을 노리고 있어요.",  # 팩트에 없는 칸
        "백 비숍이 e5의 퀸을 지켜 주고 있어요.",  # 확인할 수 없는 수비 관계
        "c6에 있는 흑 비숍이 퀸을 잡게 돼요.",  # 그 칸에 없는 기물
        "이 수는 킹과 룩을 동시에 노리는 포크예요.",  # 일어나지 않는 전술
        "흑이 2수 안에 체크메이트할 수 있어요.",  # 없는 메이트
        "이제 백이 확실히 유리한 형세가 됐어요.",  # 점수와 반대
        "这是一个严重的错误 정말 나쁜 수예요.",  # 다른 언어
        "나빠요.",  # 너무 짧다
        "나이트가 퀸을 잡아요. 그래서 큰 손해예요.",  # 두 문장
    ],
)
async def test_hallucinated_sentences_are_rejected(blunder: BeatRequest, lie: str) -> None:
    draft = FallbackRuleCoach().script(blunder)
    speaks = [lie, *(beat.speak for beat in draft.beats[1:])]
    llm, requests = llm_with(as_slots(speaks))
    script = await BeatGenerator(llm).generate(blunder)
    assert script == draft
    assert len(requests) == 1  # 다시 시키면 그만큼 더 기다려야 하므로 초안으로 돌아간다


async def test_one_bad_sentence_does_not_discard_the_others(blunder: BeatRequest) -> None:
    draft = FallbackRuleCoach().script(blunder)
    speaks = [beat.speak for beat in draft.beats]
    speaks[0] = "흑 룩이 h8에서 백 킹을 노리고 있어요."  # 팩트에 없는 칸
    speaks[1] = "아쉽지만 퀸을 그냥 내주게 되는 수예요."
    script = await BeatGenerator(llm_with(as_slots(speaks))[0]).generate(blunder)
    assert script.source is ScriptSource.LLM
    assert [beat.speak for beat in script.beats] == [draft.beats[0].speak, *speaks[1:]]


async def test_every_sentence_has_its_own_slot(blunder: BeatRequest) -> None:
    """개수가 틀릴 수 없게 칸을 강제하고, 이동 설명을 문장과 같은 줄에 두지 않는다."""
    draft = FallbackRuleCoach().script(blunder)
    llm, requests = llm_with(as_slots([beat.speak for beat in draft.beats]))
    assert await BeatGenerator(llm).generate(blunder) == draft
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    assert schema["required"] == [f"s{number}" for number in range(1, len(draft.beats) + 1)]
    lines = requests[0]["messages"][1]["content"].splitlines()
    for number, beat in enumerate(draft.beats, start=1):
        assert f"s{number}: {beat.speak}" in lines
    assert not any("이동 없음" in line for line in lines)


async def test_by_default_the_llm_only_reads_what_was_said(
    blunder: BeatRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_REWRITE", "on")
    assert LlmConfig.from_env().rewrite
    monkeypatch.delenv("LLM_REWRITE")
    monkeypatch.delenv("LLM_MODE", raising=False)
    config = LlmConfig.from_env()
    assert (config.rewrite, config.mode) == (False, "auto")
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        content = '{"tool": "ROLLBACK"}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    llm = LlmClient(config, transport=httpx.MockTransport(respond))
    assert await BeatGenerator(llm).generate(blunder) == FallbackRuleCoach().script(blunder)
    assert not requests
    answer = await llm.complete_json([{"role": "user", "content": "?"}], LlmRoute)
    assert (answer.tool, len(requests)) == ("ROLLBACK", 1)


async def test_rule_scripts_obey_the_same_checks_as_the_llm() -> None:
    """무작위 국면의 모든 규칙 해설이 팩트 검사와 길이 제한(15~35자)을 지킨다."""
    rng = random.Random(7)
    coach = FallbackRuleCoach()
    checked = illegal = 0
    async with StockfishEngine() as engine:
        extractor = FactExtractor(engine)
        while checked < 40:
            board = chess.Board()
            for _ in range(rng.randrange(4, 80)):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(rng.choice(moves))
            if board.is_game_over():
                continue
            legal = rng.choice(list(board.legal_moves)).uci()
            src, dst = rng.sample([s for s in chess.SQUARES if board.piece_at(s)], 2)
            requests = [
                BeatRequest(tool=CoachTool.COMMIT_MOVE, fen=board.fen(), move=legal),
                BeatRequest(tool=CoachTool.BARE_MOVE, fen=board.fen(), move=legal),
            ]
            for uci in (legal, chess.Move(src, dst).uci()):
                facts = await extractor.extract(board.fen(), uci, depth=4)
                illegal += isinstance(facts, IllegalMoveFact)
                requests += [
                    BeatRequest(tool=tool, facts=facts)
                    for tool in (
                        CoachTool.WHAT_IF_MOVE,
                        CoachTool.EXPLAIN_MISTAKE,
                        CoachTool.EXPLAIN_POSITION,
                        CoachTool.SUGGEST_BEST,
                        CoachTool.CONTINUE_LINE,
                    )
                ]
            for request in requests:
                scope = FactScope.of(request)
                for beat in coach.script(request).beats:
                    assert scope.problems(beat.speak) == [], (beat.speak, board.fen(), request.tool)
            checked += 1
    assert illegal > 10


@pytest.mark.parametrize(
    ("fen", "uci", "reason", "word"),
    [
        (PINNED_KNIGHT, "c3d5", IllegalReason.PINNED_PIECE, "핀"),
        (chess.STARTING_FEN, "f1c4", IllegalReason.PATH_BLOCKED, "길을"),
        (chess.STARTING_FEN, "g1g4", IllegalReason.PIECE_CANNOT_MOVE_THERE, "g4"),
        ("4k3/8/8/8/8/8/3r4/R3K3 w Q - 0 1", "e1c1", IllegalReason.CASTLING_THROUGH_CHECK, "캐슬링"),
        ("3rk3/8/8/8/8/8/8/4K3 w - - 0 1", "e1d1", IllegalReason.KING_INTO_CHECK, "d8 룩"),
    ],
)
async def test_illegal_scripts_explain_the_rule(
    fen: str, uci: str, reason: IllegalReason, word: str
) -> None:
    facts = await FactExtractor(StockfishEngine(path="쓰지-않음")).extract(fen, uci)
    assert isinstance(facts, IllegalMoveFact) and facts.reason is reason
    for placement in (HandPlacement.DISPLACED, HandPlacement.NOT_MOVED):
        script = FallbackRuleCoach().script(
            BeatRequest(tool=CoachTool.WHAT_IF_MOVE, facts=facts, placement=placement)
        )
        assert word in " ".join(beat.speak for beat in script.beats)
        assert moves_of(script) == []
        restored = script.beats[-1].board_action == UndoAction(count=1)
        assert restored is (placement is HandPlacement.DISPLACED)


# --- 보조 모듈 -------------------------------------------------------------------


def test_hand_board_tracks_illegal_moves_and_passes() -> None:
    board = HandBoard(PINNED_KNIGHT)
    start = board.placement()
    board.displace(board.hand_transfers("c3", "d5"))
    assert (board.fen, board.ply, board.displaced) == (PINNED_KNIGHT, 1, True)
    assert board.occupancy() == frozenset(s for s in start if s[0].islower()) - {"c3"}
    with pytest.raises(MotionPlanningError):
        board.plan(MoveAction(uci="a2a3"))
    board.commit(board.plan(UndoAction(count=1)))
    assert (board.placement(), board.displaced) == (start, False)

    board.pass_turn()
    board.adopt("a7a6")
    assert board.ply == 2
    board.commit(board.plan(UndoAction(count=2)))
    assert (board.fen, board.placement()) == (PINNED_KNIGHT, start)
    board.pass_turn()
    board.drop_trailing_passes()
    assert (board.fen, board.ply) == (PINNED_KNIGHT, 0)


def test_samples_match_their_descriptions() -> None:
    for sample in SAMPLES:
        assert HandBoard(sample.fen).fen == sample.fen
        assert isinstance(sample.question, str) and sample.question
    legal = {s.id: s.hand_move and HandBoard(s.fen).legal_uci(*s.hand_move) for s in SAMPLES}
    assert legal == {"blunder": "h5e5", "pin": None, "positional": None, "space": None}


def test_rollback_scopes() -> None:
    coach = FallbackRuleCoach()
    for text, scope in (
        ("알겠어", RollbackScope.ANCHOR),
        ("원래대로 돌려줘", RollbackScope.ANCHOR),
        ("취소", RollbackScope.STEP),
        ("리셋", RollbackScope.START),
    ):
        assert coach.route(ask(text)).decision.rollback_scope is scope
    assert coach.route(ask("알겠는데 왜 안 돼?")).decision.tool is not CoachTool.ROLLBACK


