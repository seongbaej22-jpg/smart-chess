"""'이 수가 왜 좋은가': 두 수의 미래를 견주는 분석기, 그 까닭을 말하는 문장, 대화 흐름."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import chess
import pytest
import pytest_asyncio
from coach_table import ask, open_table

from app.analyzer.fact_extractor import FactExtractor
from app.analyzer.move_reasons import (
    After,
    ContrastConfig,
    Future,
    MoveReason,
    MoveReasoner,
    MoveReasons,
    ReasonForm,
    Trait,
    Verdict,
    contrast,
    track,
    unfold,
)
from app.analyzer.position_factors import FactorKind, position_factors
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.grounding import FactScope
from app.coach.llm_client import FallbackRuleCoach
from app.coach.move_why import (
    CLOSE_LINE,
    ONLY_GOOD_LINE,
    ONLY_LEGAL_LINE,
    UNCLEAR_LINE,
    why_beats,
)
from app.coach.narration import lasting_weakness
from app.coach.router import Router
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    CoachTool,
    Layer,
    MovesCompared,
    RouterInput,
    SessionMode,
)
from app.core.schemas import AnalysisFactBundle, PieceKind, PieceRef, Side
from app.orchestrator.session_manager import SessionConfig

ITALIAN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
# 백 d4 폰이 이미 고립된 국면. 어떤 수를 두어도 그대로다
ISOLANI = "r1bq1rk1/pp2bppp/2n1pn2/8/3P4/2N2N2/PP3PPP/R1BQRBK1 w - - 0 11"
CONFIG = ContrastConfig()


@pytest_asyncio.fixture
async def engine() -> AsyncIterator[StockfishEngine]:
    async with StockfishEngine() as running:
        yield running


# --- 미래 하나 -------------------------------------------------------------------


def test_track_follows_pieces_through_castling_and_captures() -> None:
    fen = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1"
    places = track(fen, ["e5d6", "e8c8", "e1g1"])
    assert places["e5"] == "d6"
    assert "d5" not in places  # 앙파상으로 잡혔다
    assert (places["e8"], places["a8"]) == ("c8", "d8")
    assert (places["e1"], places["h1"]) == ("g1", "f1")


def test_forced_replies_are_not_plans() -> None:
    """되잡는 수와 체크를 막는 수는 누구나 두는 수라 계획으로 치지 않는다."""
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    line = ["d8d5", "b1c3", "d5a5", "g1f3", "g8f6"]
    future = unfold(board, "e4d5", line, ("e4d5",), CONFIG)
    assert future is not None
    plans = {(t.origin, t.name) for t in future.traits if t.form is ReasonForm.PLAN}
    assert ("d8", "d5") not in plans
    assert {("b1", "c3"), ("d8", "a5"), ("g8", "f6")} <= plans


# --- 견주기 -----------------------------------------------------------------------


def futures(count: int, *traits: Trait) -> list[Future]:
    return [Future((), chess.Board(), dict.fromkeys(traits), {}) for _ in range(count)]


def plan(side: Side, origin: str, to: str) -> Trait:
    return Trait(ReasonForm.PLAN, to, side, True, origin)


def test_only_what_separates_the_two_moves_is_a_reason() -> None:
    root = chess.Board()
    both, ours, theirs = plan(Side.WHITE, "g1", "f3"), plan(Side.WHITE, "b1", "c3"), plan(Side.BLACK, "g8", "f6")
    found = contrast(futures(10, both, ours), futures(10, both, theirs), Side.WHITE, root, CONFIG)
    assert {(r.piece.square if r.piece else None, r.to, r.after) for r in found} == {
        ("b1", "c3", After.MOVE),
        ("g8", "f6", After.AGAINST),
    }


def test_a_drawback_of_the_better_move_is_never_its_reason() -> None:
    """좋은 수 뒤에 상대에게 이로운 일이 생기는 것은 그 수가 좋은 까닭이 될 수 없다."""
    drawback = plan(Side.BLACK, "g8", "f6")
    found = contrast(futures(10, drawback), futures(10), Side.WHITE, chess.Board(), CONFIG)
    assert found == []


def test_too_few_futures_means_no_answer() -> None:
    ours = plan(Side.WHITE, "b1", "c3")
    few = CONFIG.min_futures - 1
    assert contrast(futures(few, ours), futures(10), Side.WHITE, chess.Board(), CONFIG) == []


@pytest.mark.parametrize("move", ["f1b5", "h2h4", None])
async def test_explained_moves_keep_their_promises(engine: StockfishEngine, move: str | None) -> None:
    fast = ContrastConfig(root_depth=8, fan_depth=6, fan_nodes=3, max_rivals=1)
    if move is None:
        move = (await engine.analyze_position(ITALIAN, 1, depth=8)).lines[0].move
    why = await MoveReasoner(engine, fast).explain(ITALIAN, move)
    again = await MoveReasoner(engine, fast).explain(ITALIAN, move)
    assert (why.fen, why.move) == (ITALIAN, move)
    assert why.verdict is again.verdict
    assert (why.verdict is Verdict.EXPLAINED) == bool(why.reasons)
    if why.verdict is not Verdict.CLOSE:
        assert why.against not in (None, move)
        assert abs(why.gap_cp) >= fast.min_gap_cp
    board = chess.Board(ITALIAN)
    for reason in why.reasons:
        # 나은 수를 둔 쪽에 이로운 일은 나은 수 뒤에, 해로운 일은 못한 수 뒤에 더 자주 나온다
        helps_mover = (reason.side is Side.WHITE) == reason.good
        better = After.MOVE if why.gap_cp > 0 else After.AGAINST
        assert (reason.after is better) == helps_mover
        assert (reason.rate_move > reason.rate_against) == (reason.after is After.MOVE)
        if reason.piece is not None:
            piece = board.piece_at(chess.parse_square(reason.piece.square))
            assert piece is not None and chess.piece_name(piece.piece_type) == reason.piece.kind


# --- 문장 -------------------------------------------------------------------------


def reason(**changes: Any) -> MoveReason:
    values: dict[str, Any] = {
        "form": ReasonForm.PLAN,
        "side": Side.BLACK,
        "good": True,
        "after": After.AGAINST,
        "rate_move": 0.0,
        "rate_against": 0.9,
        "piece": PieceRef(side=Side.BLACK, kind=PieceKind.KNIGHT, square="g8"),
        "to": "f6",
    }
    return MoveReason(**(values | changes))


def compared(*reasons: MoveReason, gap: int = 80, **changes: Any) -> MoveReasons:
    values: dict[str, Any] = {
        "fen": ITALIAN,
        "move": "f1b5",
        "against": "h2h4",
        "gap_cp": gap,
        "verdict": Verdict.EXPLAINED if reasons else Verdict.UNCLEAR,
        "reasons": reasons,
        "futures": (10, 10),
    }
    return MoveReasons(**(values | changes))


# 엔진 수순에서만 나오는 요소는 미래의 판에서 읽지 않으므로 견주는 까닭이 되지 않는다
_ENGINE_ONLY = {
    FactorKind.CHECKMATE,
    FactorKind.FORK,
    FactorKind.SKEWER,
    FactorKind.DISCOVERED_ATTACK,
    FactorKind.HANGING_PIECE,
    FactorKind.TACTIC,
    FactorKind.STRONG_PIECE,
    FactorKind.WEAK_PIECE,
}


@pytest.mark.parametrize("kind", [k for k in FactorKind if k not in _ENGINE_ONLY])
@pytest.mark.parametrize("after", list(After))
@pytest.mark.parametrize("good", [True, False])
def test_every_factor_has_a_sentence_that_fits_one_beat(
    kind: FactorKind, after: After, good: bool
) -> None:
    pawn = PieceRef(side=Side.BLACK, kind=PieceKind.KNIGHT, square="c6")
    for piece in (None, pawn):
        for gap in (80, -80):
            told = reason(
                form=ReasonForm.FACTOR, kind=kind, good=good, after=after, piece=piece, to=None, gain_cp=300
            )
            for beat in why_beats(compared(told, gap=gap), ("f1b5", "g8f6")):
                assert MIN_SPEAK_CHARS <= len(beat.speak) <= MAX_SPEAK_CHARS, beat.speak


def test_reasons_say_what_the_move_brings_and_what_it_prevents() -> None:
    own = reason(side=Side.WHITE, after=After.MOVE, piece=PieceRef(side=Side.WHITE, kind=PieceKind.KING, square="e1"), to="g1")
    prevented = reason(takes=PieceKind.PAWN, to="e4", piece=PieceRef(side=Side.BLACK, kind=PieceKind.KNIGHT, square="g8"))
    avoided = reason(form=ReasonForm.FACTOR, kind=FactorKind.ISOLATED_PAWN, side=Side.WHITE, good=False, to=None, piece=PieceRef(side=Side.WHITE, kind=PieceKind.PAWN, square="d2"))
    spoken = [beat.speak for beat in why_beats(compared(own, prevented, avoided), ())]
    assert spoken == [
        "백 폰을 h4로 옮기는 수와 견줘 볼게요.",
        "이 수 뒤에는 백이 캐슬링하기 쉬워요.",
        "이 수는 흑 g8 나이트가 e4 폰을 잡는 걸 막아요.",
        "이 수는 백 d2 폰이 고립되는 걸 피해요.",
    ]


def test_pieces_are_named_where_they_stand_now() -> None:
    """수를 시연한 뒤에는 옮겨 간 칸으로 부르고, 그사이 잡힌 기물의 계획은 말하지 않는다."""
    beats = why_beats(compared(reason(to="e4")), ("f1b5", "g8f6"))
    assert "흑 나이트가 e4로" in beats[-1].speak  # 이미 움직인 기물은 LED로 가리킨다
    assert beats[-1].highlight is not None and beats[-1].highlight.squares == ("f6", "e4")
    moved = reason(form=ReasonForm.FACTOR, kind=FactorKind.ISOLATED_PAWN, good=False, after=After.MOVE, to=None, piece=PieceRef(side=Side.BLACK, kind=PieceKind.PAWN, square="d7"))
    beats = why_beats(compared(moved), ("f1b5", "d7d6"))
    assert beats[-1].speak == "이 수 뒤에는 흑 d6 폰이 고립되기 쉬워요."
    taken = reason(piece=PieceRef(side=Side.BLACK, kind=PieceKind.KNIGHT, square="c6"), to="d4")
    spoken = [b.speak for b in why_beats(compared(taken), ("f1b5", "g8f6", "b5c6"))]
    assert spoken == [UNCLEAR_LINE]


def test_the_better_move_is_not_described_with_the_old_square() -> None:
    """'폰이 h4로 가면 백 h2 폰이'처럼 같은 폰을 옛 칸으로 다시 부르지 않는다."""
    pawn = PieceRef(side=Side.WHITE, kind=PieceKind.PAWN, square="h2")
    told = reason(form=ReasonForm.FACTOR, kind=FactorKind.PASSED_PAWN, side=Side.WHITE, to=None, piece=pawn)
    assert why_beats(compared(told, gap=-80), ("f1b5",))[-1].speak == (
        "폰이 h4로 가면 그 폰이 통과 폰이 되기 쉬워요."
    )


def test_captures_are_told_with_pieces_the_player_can_see() -> None:
    queen = PieceRef(side=Side.BLACK, kind=PieceKind.QUEEN, square="d8")
    # 견준 수 h4로 나간 폰이 잡힌다. 지금 판의 h4에는 폰이 없다
    lost = why_beats(compared(reason(piece=queen, to="h4", takes=PieceKind.PAWN)), ())
    assert lost[-1].speak == "폰이 h4로 가면 흑 d8 퀸에게 잡히기 쉬워요."
    later = why_beats(compared(reason(piece=queen, to="g5", takes=PieceKind.BISHOP)), ())
    assert later[-1].speak == "이 수는 흑 d8 퀸이 g5에서 비숍을 잡는 걸 막아요."


def test_no_reason_is_said_plainly() -> None:
    assert [b.speak for b in why_beats(compared(), ())] == [UNCLEAR_LINE]
    close = compared(verdict=Verdict.CLOSE, against=None, gap=0)
    assert [b.speak for b in why_beats(close, ())] == [CLOSE_LINE]
    assert [b.speak for b in why_beats(compared(gap=500), ())] == [ONLY_GOOD_LINE]
    forced = compared(fen="7k/8/8/8/8/8/1r6/K7 w - - 0 1", move="a1b2", verdict=Verdict.CLOSE, against=None, gap=0)
    assert [b.speak for b in why_beats(forced, ())] == [ONLY_LEGAL_LINE]


async def test_one_good_move_is_not_called_one_of_many(engine: StockfishEngine) -> None:
    """퀸을 공짜로 잡는 수는 다른 수보다 훨씬 좋다. '비슷하게 좋은 수가 많다'고 하면 안 된다."""
    fen = "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"
    fast = ContrastConfig(root_depth=8, fan_depth=6, fan_nodes=3, max_rivals=1)
    why = await MoveReasoner(engine, fast).explain(fen, "e4d5")
    assert why.verdict is not Verdict.CLOSE and why.gap_cp > fast.max_gap_cp


# --- 잘못 짚은 까닭 ----------------------------------------------------------------


async def facts_of(engine: StockfishEngine, fen: str, move: str) -> AnalysisFactBundle:
    facts = await FactExtractor(engine).extract(fen, move, depth=6)
    assert isinstance(facts, AnalysisFactBundle)
    return facts


async def test_a_weakness_that_was_already_there_is_not_blamed(engine: StockfishEngine) -> None:
    """d4 폰은 두기 전부터 고립돼 있었다. h4가 나쁜 까닭으로 그 폰을 대면 안 된다."""
    before = {f.kind for f in position_factors(chess.Board(ISOLANI)) if f.side is Side.WHITE}
    assert FactorKind.ISOLATED_PAWN in before
    facts = await facts_of(engine, ISOLANI, "c1d2")
    blamed = lasting_weakness(facts)
    assert blamed is None or blamed[0].kind is not FactorKind.ISOLATED_PAWN


async def test_a_new_weakness_is_blamed_and_named(engine: StockfishEngine) -> None:
    """원래 있던 고립된 폰은 빼고, 이 수로 새로 고립된 폰만 말한다."""
    fen = "4k3/pp3ppp/8/8/2p5/3PP3/P5PP/4K3 w - - 0 1"  # a2는 이미 고립, d3과 e3은 이웃
    facts = await facts_of(engine, fen, "d3c4")
    linked = facts.best_moves[0].model_copy(update={"move": "d3d4"})
    blamed = lasting_weakness(facts.model_copy(update={"best_moves": (linked,)}))
    assert blamed is not None and blamed[0].kind is FactorKind.ISOLATED_PAWN
    assert {pawn.square for pawn in blamed[0].pieces} == {"c4", "e3"}


# --- 라우팅 -----------------------------------------------------------------------


def after_suggestion(text: str, mode: SessionMode = SessionMode.REVIEW, **changes: Any) -> RouterInput:
    """f1b5를 추천하고 a7a6까지 시연한 뒤의 발화."""
    board = chess.Board(ITALIAN)
    board.push_uci("f1b5")
    board.push_uci("a7a6")
    known = {"last_tool": CoachTool.SUGGEST_BEST, "shown_move": "f1b5", "shown_fen": ITALIAN}
    return ask(text, mode, fen=board.fen()).model_copy(update=known | changes)


@pytest.mark.parametrize(
    "text",
    [
        "왜?",
        "이유가 뭐야?",
        "그 수가 왜 좋아?",
        "그게 왜 좋은데?",
        "왜 그 수가 제일 좋아?",
        "왜 그렇게 둬야 해?",
        "다른 수보다 뭐가 나은데?",
        "다른 수는 왜 안 돼?",
        "왜 비숍을 b5로 둬야 해?",
        "그게 왜 최선이야?",
    ],
)
@pytest.mark.parametrize("mode", list(SessionMode))
async def test_asking_why_after_a_suggestion(text: str, mode: SessionMode) -> None:
    changes: dict[str, Any] = {}
    if mode is SessionMode.PLAY:  # 대국 중의 힌트는 기물을 움직이지 않는다
        changes = {"current_board_fen": ITALIAN, "turn": Side.WHITE, "shown_fen": None}
    decision = await Router().route(after_suggestion(text, mode, **changes))
    assert decision.tool is CoachTool.EXPLAIN_MOVE


async def test_another_move_is_read_on_the_board_before_the_demonstration() -> None:
    decision = await Router().route(after_suggestion("왜 d4는 안 돼?"))
    assert (decision.tool, decision.uci, decision.from_shown) == (CoachTool.WHAT_IF_MOVE, "d2d4", True)


@pytest.mark.parametrize(
    ("text", "tool"),
    [
        ("그 수가 왜 나빠?", CoachTool.EXPLAIN_MISTAKE),
        ("왜 실수야?", CoachTool.EXPLAIN_MISTAKE),
        ("백이 왜 유리해?", CoachTool.EXPLAIN_POSITION),
        ("뭐가 제일 좋아?", CoachTool.SUGGEST_BEST),
        ("그다음은?", CoachTool.CONTINUE_LINE),
        ("캐슬링은 왜 해야 해?", CoachTool.EXPLAIN_LAYER),
    ],
)
async def test_other_questions_keep_their_meaning(text: str, tool: CoachTool) -> None:
    assert (await Router().route(after_suggestion(text))).tool is tool


async def test_self_talk_during_a_game_is_still_ignored() -> None:
    for text in ("왜?", "그 수가 왜 좋지", "다른 수가 뭐가 있나"):
        decision = await Router().route(ask(text, SessionMode.PLAY))
        assert decision.tool is not CoachTool.EXPLAIN_MOVE


def test_a_second_why_goes_one_level_deeper() -> None:
    """수의 까닭까지 들은 뒤의 '왜?'는 그 까닭이 왜 중요한지 묻는 말이다."""
    request = after_suggestion(
        "왜?", last_tool=CoachTool.EXPLAIN_MOVE, move_concept="isolated_pawn"
    )
    decision = FallbackRuleCoach().route(request).decision
    assert (decision.tool, decision.layer) == (CoachTool.EXPLAIN_LAYER, Layer.VALUE)
    assert decision.concept_id == "isolated_pawn"


# --- 대화 -------------------------------------------------------------------------

@pytest.fixture
def fixed_reason(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """엔진 판올림에 흔들리지 않도록, 견준 결과를 '흑 나이트의 f6 진출을 막는다'로 고정한다."""
    calls: list[tuple[str, str | None]] = []

    async def explain(self: MoveReasoner, fen: str, move: str, against: str | None = None) -> MoveReasons:
        calls.append((move, against))
        rival = against or next(u.uci() for u in chess.Board(fen).legal_moves if u.uci() != move)
        told = reason(form=ReasonForm.FACTOR, kind=FactorKind.CENTER_SPACE, side=Side.WHITE, after=After.MOVE, piece=None, to=None, rate_move=0.9, rate_against=0.0)
        return compared(told, fen=fen, move=move, against=rival, gap=-80 if against else 80)

    monkeypatch.setattr(MoveReasoner, "explain", explain)
    return calls


async def test_suggestion_gives_its_reason_and_why_goes_on(
    fixed_reason: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    async with open_table(mode=SessionMode.REVIEW) as table:
        # 목적이 뚜렷하면 견주지 않고 목적을 말한다. 여기서는 견준 까닭만 말하는 길을 본다
        monkeypatch.setattr(table.session, "_advisor", None)
        await table.say("뭐가 제일 좋아?")
        spoken = [beat.speak for beat in table.last_script().beats]
        assert "이 수 뒤에는 백이 중앙을 넓게 쓰기 쉬워요." in spoken
        fen = table.session.fen
        decision = await table.say("왜?")
        assert decision.tool is CoachTool.EXPLAIN_MOVE
        script = table.last_script()
        assert "견줘" in script.beats[0].speak
        assert all(beat.board_action is None for beat in script.beats)
        assert table.session.fen == fen  # 이미 둔 수를 되돌리지 않고 답한다
        assert len(fixed_reason) == 1  # 같은 수를 다시 견주지 않는다
        assert len(table.seen(MovesCompared)) == 1
        table.assert_in_sync()


async def test_why_after_a_hint_during_a_game(fixed_reason: list[Any]) -> None:
    async with open_table() as table:
        await table.say("힌트 줘")
        assert (await table.say("왜?")).tool is CoachTool.EXPLAIN_MOVE
        assert table.session.fen == chess.STARTING_FEN
        table.assert_in_sync()


async def test_why_not_another_move_goes_back_first(fixed_reason: list[Any]) -> None:
    async with open_table(mode=SessionMode.REVIEW) as table:
        await table.say("뭐가 제일 좋아?")
        other = "h4" if table.session.board.board().move_stack[0].uci() != "h2h4" else "a4"
        decision = await table.say(f"왜 {other}는 안 돼?")
        assert decision.from_shown
        assert table.session.board.board().move_stack[0].uci() == decision.uci
        assert table.session.exploring_depth == 1  # 앞의 시연은 되돌렸다
        table.assert_in_sync()


async def test_contrast_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """느린 기기에서는 견주기를 끄고도 지금처럼 답할 수 있어야 한다."""
    async with open_table(mode=SessionMode.REVIEW) as table:
        monkeypatch.setattr(table.session, "_reasoner", None)
        await table.say("뭐가 제일 좋아?")
        await table.say("왜?")
        assert table.last_script().tool is CoachTool.EXPLAIN_MOVE
        assert table.seen(MovesCompared) == []
    assert SessionConfig(contrast=None).contrast is None


async def test_an_llm_may_only_reword_reasons_that_were_found(engine: StockfishEngine) -> None:
    facts = await facts_of(engine, ITALIAN, "f1b5")
    why = compared(reason(to="e4"))
    scope = FactScope.of(BeatRequest(tool=CoachTool.EXPLAIN_MOVE, facts=facts, why=why))
    assert scope.problems("이 수는 흑 g8 나이트가 e4로 가는 걸 막아요.") == []
    assert scope.problems("이 수는 흑 g8 나이트가 g3으로 가는 걸 막아요.")
