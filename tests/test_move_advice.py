"""'꼭 이 수여야 하나': 비슷하게 좋은 수, 막는 계획, 다른 수의 손해, 그리고 목적이 뚜렷한 수를 권하기."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import chess
import pytest
import pytest_asyncio
from coach_table import ask, open_table

from app.analyzer.evidence import ConceptId
from app.analyzer.fact_extractor import FactExtractor, win_percent
from app.analyzer.move_advice import (
    MoveAdvice,
    MoveAdvisor,
    MovePurpose,
    PurposeKind,
    Refutation,
    Stopped,
    StoppedPlan,
    move_purposes,
)
from app.analyzer.move_reasons import MoveReasons, Verdict
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.advice_lines import (
    BETTER_LINE,
    MUST_LINE,
    NO_OTHER_LINE,
    NO_REASON_LINE,
    SIMILAR_LINE,
    SLIGHT_LINE,
    concept_of_purpose,
    must_beats,
    purpose_line,
    suggestion_beats,
    why_this_beats,
)
from app.coach.grounding import FactScope
from app.coach.llm_client import FallbackRuleCoach
from app.coach.move_why import ONLY_LEGAL_LINE
from app.coach.narration import narrate
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    CoachTool,
    MoveAdvised,
    MovesCompared,
    SessionMode,
)
from app.core.schemas import AnalysisFactBundle, Beat, PieceKind, PieceRef, Side
from app.orchestrator.session_manager import SessionConfig

ITALIAN = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
# 흑 차례. 가만히 있으면 백 퀸이 f7에서 메이트한다
SCHOLAR = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"


@pytest_asyncio.fixture
async def engine() -> AsyncIterator[StockfishEngine]:
    async with StockfishEngine() as running:
        yield running


async def facts_of(engine: StockfishEngine, fen: str, move: str) -> AnalysisFactBundle:
    facts = await FactExtractor(engine).extract(fen, move)
    assert isinstance(facts, AnalysisFactBundle)
    return facts


def spoken(beats: list[Beat] | tuple[Beat, ...]) -> list[str]:
    return [beat.speak for beat in beats]


# --- 목적 -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fen", "move", "kind"),
    [
        (ITALIAN, "f1b5", PurposeKind.DEVELOP),
        (ITALIAN, "d2d4", PurposeKind.CENTER_PAWN),
        ("r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4", "e1g1", PurposeKind.CASTLE),
        # e5의 나이트가 폰에 노려지고 있다. 옮겨도, 그 폰을 잡아도 구한 것이다
        ("4k3/8/3p4/4N3/8/8/8/4K3 w - - 0 1", "e5f3", PurposeKind.SAVE),
        ("4k3/8/3p4/4N3/8/B7/8/4K3 w - - 0 1", "a3d6", PurposeKind.SAVE),
        ("4k3/pp6/8/8/8/8/PP6/R3K3 w - - 0 1", "a1d1", PurposeKind.OPEN_FILE),
        ("4k3/pp6/8/8/8/8/8/3RK3 w - - 0 1", "d1d7", PurposeKind.SEVENTH),
        ("4k3/8/8/3P4/8/8/8/4K3 w - - 0 1", "d5d6", PurposeKind.PASSED_PAWN),
        ("4k3/p7/8/8/8/8/P7/4K3 w - - 0 1", "e1d2", PurposeKind.KING_ACTIVE),
        ("4k3/p7/1p6/8/P7/8/8/4K3 w - - 0 1", "a4a5", PurposeKind.PAWN_BREAK),
    ],
)
def test_a_purpose_is_what_the_move_does_on_the_board(
    fen: str, move: str, kind: PurposeKind
) -> None:
    board = chess.Board(fen)
    assert kind in {p.kind for p in move_purposes(board, move)}
    # 색을 뒤집어도 같은 목적이다
    flipped = chess.Move.from_uci(move)
    mirrored = chess.Move(
        chess.square_mirror(flipped.from_square), chess.square_mirror(flipped.to_square)
    )
    assert kind in {p.kind for p in move_purposes(board.mirror(), mirrored.uci())}


def test_moves_without_a_purpose_are_not_given_one() -> None:
    board = chess.Board(ITALIAN)
    assert move_purposes(board, "a2a3") == ()
    assert move_purposes(board, "h1g1") == ()
    # 룩이 일곱째 줄로 가도, 칠 폰도 가둘 킹도 없으면 깊숙이 들어간 보람이 없다
    empty = chess.Board("8/8/4k3/8/p7/8/8/3RK3 w - - 0 1")
    assert PurposeKind.SEVENTH not in {p.kind for p in move_purposes(empty, "d1d7")}


@pytest.mark.parametrize("kind", list(PurposeKind))
@pytest.mark.parametrize("piece", [k for k in PieceKind if k is not PieceKind.KING])
def test_every_purpose_fits_one_beat(kind: PurposeKind, piece: PieceKind) -> None:
    ref = PieceRef(side=Side.WHITE, kind=piece, square="d4")
    for move in ("d4e5", "c3e5"):
        line = purpose_line(MovePurpose(kind=kind, piece=ref, to="e5"), move)
        assert MIN_SPEAK_CHARS <= len(line) <= MAX_SPEAK_CHARS, line


# --- 분석 -------------------------------------------------------------------------


@pytest.mark.parametrize("fen", [chess.STARTING_FEN, ITALIAN, SCHOLAR])
async def test_the_advised_move_is_close_to_the_best(engine: StockfishEngine, fen: str) -> None:
    advisor = MoveAdvisor(engine)
    move = await advisor.recommend(fen)
    assert move is not None
    found = await engine.analyze_position(fen, advisor.config.width)
    scores = {line.move: win_percent(line.score_cp) for line in found.lines}
    top = max(scores.values())
    assert top - scores[move] <= advisor.config.similar
    advice = await advisor.examine(await facts_of(engine, fen, move))
    assert move not in advice.similar
    assert all(top - scores[u] <= advisor.config.similar for u in advice.similar)
    assert not (advice.only_good and advice.similar)
    assert await advisor.recommend(fen) == move  # 같은 국면에는 같은 수를 권한다


async def test_openings_have_many_good_moves_and_the_advised_one_has_a_purpose(
    engine: StockfishEngine,
) -> None:
    advisor = MoveAdvisor(engine)
    move = await advisor.recommend(ITALIAN)
    assert move is not None
    assert move_purposes(chess.Board(ITALIAN), move)
    advice = await advisor.examine(await facts_of(engine, ITALIAN, move))
    assert advice.similar
    assert not advice.only_good


async def test_passing_shows_the_mate_that_the_move_stops(engine: StockfishEngine) -> None:
    advice = await MoveAdvisor(engine).examine(await facts_of(engine, SCHOLAR, "g7g6"))
    plan = advice.stops
    assert plan is not None
    assert (plan.move, plan.mate_in, plan.how) == ("h5f7", 1, Stopped.BLOCKED)
    assert plan.takes == PieceRef(side=Side.BLACK, kind=PieceKind.PAWN, square="f7")


async def test_a_move_that_ignores_the_threat_does_not_stop_it(engine: StockfishEngine) -> None:
    advice = await MoveAdvisor(engine).examine(await facts_of(engine, SCHOLAR, "g8f6"))
    assert advice.stops is None
    assert not advice.explains
    assert advice.lead < 0


async def test_only_one_legal_move(engine: StockfishEngine) -> None:
    fen = "7k/8/8/8/8/8/5q2/7K w - - 0 1"
    board = chess.Board(fen)
    board.set_piece_at(chess.G3, chess.Piece.from_symbol("r"))
    board.remove_piece_at(chess.F2)
    board.set_piece_at(chess.A3, chess.Piece.from_symbol("b"))
    assert board.legal_moves.count() == 1
    move = next(iter(board.legal_moves)).uci()
    advice = await MoveAdvisor(engine).examine(await facts_of(engine, board.fen(), move))
    assert advice.similar == () and advice.rivals == 0
    assert spoken(must_beats(advice, None, ())) == [ONLY_LEGAL_LINE]


# --- 문장 -------------------------------------------------------------------------


def advised(**changes: Any) -> MoveAdvice:
    return MoveAdvice(**({"fen": ITALIAN, "move": "f1b5", "lead": 1.0, "rivals": 5} | changes))


def plan(**changes: Any) -> StoppedPlan:
    knight = PieceRef(side=Side.BLACK, kind=PieceKind.KNIGHT, square="c6")
    given = {"move": "c6d4", "piece": knight, "how": Stopped.HARMLESS, "decisive": True}
    return StoppedPlan(**(given | changes))


DEVELOP = move_purposes(chess.Board(ITALIAN), "f1b5")


def test_a_tied_move_is_recommended_without_calling_it_best() -> None:
    advice = advised(similar=("f1c4", "d2d4"), purposes=DEVELOP)
    assert spoken(suggestion_beats(advice, None, ("f1b5",))) == [
        "아직 안 쓴 비숍을 꺼내는 수예요.",
        SIMILAR_LINE,
    ]


async def test_the_opening_line_says_best_only_when_it_is(engine: StockfishEngine) -> None:
    facts = await facts_of(engine, ITALIAN, "f1b5")
    for similar, verb in ((("f1c4",), "권해요."), ((), "가장 좋아요.")):
        request = BeatRequest(
            tool=CoachTool.SUGGEST_BEST, facts=facts, advice=advised(similar=similar)
        )
        assert narrate(request)[0].speak.endswith(verb)


@pytest.mark.parametrize("how", list(Stopped))
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"gain_cp": 300},
        {"mate_in": 2},
        {"move": "c6e5", "takes": PieceRef(side=Side.WHITE, kind=PieceKind.KNIGHT, square="e5")},
        {"move": "e8g8", "piece": PieceRef(side=Side.BLACK, kind=PieceKind.KING, square="e8")},
    ],
)
def test_a_stopped_plan_is_told_before_the_answer(how: Stopped, changes: dict[str, Any]) -> None:
    lines = spoken(suggestion_beats(advised(stops=plan(how=how, **changes)), None, ()))
    assert len(lines) == 2
    assert lines[0].startswith("가만히 있으면 흑")
    assert all(MIN_SPEAK_CHARS <= len(line) <= MAX_SPEAK_CHARS for line in lines), lines


def test_no_other_move_is_claimed_only_when_every_other_move_is_worse() -> None:
    stops = plan()
    assert NO_OTHER_LINE in spoken(why_this_beats(advised(stops=stops, only_good=True), None, ()))
    assert NO_OTHER_LINE not in spoken(why_this_beats(advised(stops=stops), None, ()))


def test_refuted_moves_are_told_with_one_example() -> None:
    lost = tuple(Refutation(move=m, loss_cp=300) for m in ("f3e5", "b1c3", "d2d4"))
    assert spoken(suggestion_beats(advised(refuted=lost, rivals=4), None, ())) == [
        "눈에 띄는 다른 수는 대부분 손해를 봐요.",
        "예를 들어 나이트로 e5에서 잡으면 폰 3개만큼 잃어요.",
    ]
    told = spoken(suggestion_beats(advised(refuted=lost, rivals=3), None, ()))
    assert told[0] == "눈에 띄는 다른 수는 모두 손해를 봐요."
    mated = (Refutation(move="f3e5", loss_cp=0, mated=True),)
    assert "체크메이트" in spoken(suggestion_beats(advised(refuted=mated, rivals=1), None, ()))[1]


def test_is_it_the_only_move() -> None:
    assert spoken(must_beats(advised(similar=("b1c3", "d2d4")), None, ("f1b5",))) == [
        "아니요, 비슷하게 좋은 수가 2개 더 있어요.",
        "예를 들어 백 나이트를 c3으로 옮기는 수도 좋아요.",
        "아직 안 쓴 나이트를 꺼내는 수예요.",
    ]
    assert spoken(must_beats(advised(lead=12.0, only_good=True), None, ())) == [MUST_LINE]
    assert spoken(must_beats(advised(lead=4.0), None, ())) == [SLIGHT_LINE]
    assert spoken(must_beats(advised(lead=-4.0), None, ())) == [BETTER_LINE]


def test_what_is_worse_about_a_tied_move_is_not_its_reason() -> None:
    worse = MoveReasons(
        fen=ITALIAN, move="f1b5", against="d2d4", gap_cp=-60, verdict=Verdict.UNCLEAR
    )
    advice = advised(similar=("d2d4",))
    assert spoken(why_this_beats(advice, worse, ())) == [NO_REASON_LINE, SIMILAR_LINE]


def test_why_adds_what_the_purpose_is_worth() -> None:
    advice = advised(similar=("d2d4",), purposes=DEVELOP)
    told = spoken(suggestion_beats(advice, None, ()))
    more = spoken(why_this_beats(advice, None, ()))
    assert set(more) - set(told)  # 추천할 때 한 말만 되풀이하지 않는다
    assert concept_of_purpose(advice) is ConceptId.DEVELOPMENT
    assert concept_of_purpose(advised(stops=plan(), purposes=DEVELOP)) is None


async def test_an_llm_may_only_reword_the_advice_that_was_found(engine: StockfishEngine) -> None:
    facts = await facts_of(engine, ITALIAN, "f1b5")
    advice = advised(
        stops=plan(),
        purposes=DEVELOP,
        similar=("b1c3",),
        refuted=(Refutation(move="f3e5", loss_cp=300),),
    )
    for question in ("왜?", "꼭 이 수여야 해?"):
        request = BeatRequest(
            tool=CoachTool.EXPLAIN_MOVE, question=question, facts=facts, advice=advice
        )
        scope = FactScope.of(request)
        for beat in narrate(request):
            assert scope.problems(beat.speak) == []
    assert scope.problems("가만히 있으면 흑 나이트가 g3으로 가려고 해요.")


# --- 대화 -------------------------------------------------------------------------


@pytest.mark.parametrize("mode", list(SessionMode))
@pytest.mark.parametrize(
    "text",
    [
        "꼭 이 수여야 해?",
        "꼭 그렇게 둬야 돼?",
        "무조건 이렇게 둬야 하는 거야?",
        "다른 수는 안 돼?",
        "다른 수도 괜찮아?",
        "다른 좋은 수 없어?",
        "이 수밖에 없어?",
    ],
)
def test_asking_whether_another_move_works(text: str, mode: SessionMode) -> None:
    told = {"last_tool": CoachTool.SUGGEST_BEST, "shown_move": "f1b5", "shown_fen": ITALIAN}
    board = chess.Board(ITALIAN)
    if mode is SessionMode.REVIEW:
        board.push_uci("f1b5")
    request = ask(text, mode, fen=board.fen()).model_copy(update=told)
    assert FallbackRuleCoach().route(request).decision.tool is CoachTool.EXPLAIN_MOVE


def test_a_named_alternative_is_read_before_the_demonstration() -> None:
    told = {"last_tool": CoachTool.SUGGEST_BEST, "shown_move": "f1b5", "shown_fen": ITALIAN}
    board = chess.Board(ITALIAN)
    board.push_uci("f1b5")
    for text in ("그럼 d4는 안 돼?", "꼭 d4를 둬야 해?"):
        decision = FallbackRuleCoach().route(ask(text, fen=board.fen()).model_copy(update=told)).decision
        assert (decision.tool, decision.uci) == (CoachTool.WHAT_IF_MOVE, "d2d4")


def test_without_a_told_move_the_question_keeps_its_old_meaning() -> None:
    decision = FallbackRuleCoach().route(ask("다른 좋은 수 없어?", fen=ITALIAN)).decision
    assert decision.tool is CoachTool.SUGGEST_BEST


@pytest.mark.parametrize("mode", list(SessionMode))
async def test_suggest_then_why_then_must(mode: SessionMode) -> None:
    async with open_table(mode=mode) as table:
        await table.say("힌트 줘")
        first = spoken(table.last_script().beats)
        assert first[0].endswith("권해요.")
        assert SIMILAR_LINE in first
        fen = table.session.fen
        assert table.seen(MovesCompared) == []  # 목적을 말했으니 오래 걸리는 견주기는 미룬다
        assert (await table.say("왜?")).tool is CoachTool.EXPLAIN_MOVE
        assert len(table.seen(MovesCompared)) == 1
        assert (await table.say("꼭 이 수여야 해?")).tool is CoachTool.EXPLAIN_MOVE
        assert table.last_script().beats[0].speak.startswith("아니요, 비슷하게 좋은 수가")
        assert all(beat.board_action is None for beat in table.last_script().beats)
        assert table.session.fen == fen
        assert len(table.seen(MoveAdvised)) == 1  # 같은 수를 다시 분석하지 않는다
        table.assert_in_sync()


async def test_advice_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """느린 기기에서는 끄고도 엔진의 최선수를 권할 수 있어야 한다."""
    async with open_table(mode=SessionMode.REVIEW) as table:
        monkeypatch.setattr(table.session, "_advisor", None)
        monkeypatch.setattr(table.session, "_reasoner", None)
        await table.say("뭐가 제일 좋아?")
        assert table.last_script().beats[0].speak.endswith("가장 좋아요.")
        await table.say("꼭 이 수여야 해?")
        assert table.last_script().tool is CoachTool.EXPLAIN_MOVE
        assert table.seen(MoveAdvised) == []
    assert SessionConfig(advice=None).advice is None
