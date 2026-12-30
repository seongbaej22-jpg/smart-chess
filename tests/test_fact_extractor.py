"""팩트 추출기 테스트.

앞부분의 네 국면은 실제 Stockfish를 실행한다. 버전에 따라 점수가 조금씩 달라지므로
정확한 cp 대신 국면의 성격을 확인한다.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import chess
import pytest
import pytest_asyncio
from pydantic import TypeAdapter

from app.analyzer.fact_extractor import (
    FactExtractor,
    best_exchange,
    describe_position,
    explain_illegal_move,
    find_pins,
    fork_targets,
    grade_move,
)
from app.analyzer.stockfish_engine import InvalidPositionError, StockfishEngine
from app.core.schemas import (
    AnalysisFactBundle,
    CastlingStatus,
    EngineLine,
    GameEnd,
    IllegalMoveFact,
    IllegalReason,
    MoveAnalysis,
    MoveGrade,
    PieceKind,
    PieceRef,
    Side,
    TacticalFact,
    TacticalTag,
)

pytestmark = pytest.mark.asyncio(loop_scope="module")

HANGING_QUEEN = "r1bqkbnr/pppp1ppp/2n5/4p2Q/4P3/8/PPPP1PPP/RNB1KBNR w KQkq - 2 3"
KNIGHT_FORK = "r3k2r/pp3ppp/2n1b3/1N6/8/8/PPP2PPP/R3KB1R b KQkq - 0 1"
PINNED_KNIGHT = "4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1"
EXPOSED_KING = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1"
IN_CHECK = "rnbqk1nr/pppp1ppp/8/4p3/1b1PP3/8/PPP2PPP/RNBQKBNR w KQkq - 1 3"


def ref(text: str) -> PieceRef:
    """'white queen e5' 형식을 PieceRef로 바꾼다."""
    side, kind, square = text.split()
    return PieceRef(side=Side(side), kind=PieceKind(kind), square=square)


@pytest_asyncio.fixture(loop_scope="module", scope="module")
async def engine() -> AsyncIterator[StockfishEngine]:
    async with StockfishEngine() as running:
        yield running


async def analyze(engine: StockfishEngine, fen: str, move: str) -> AnalysisFactBundle:
    result = await FactExtractor(engine).extract(fen, move)
    assert isinstance(result, AnalysisFactBundle)
    return result


def find(bundle: AnalysisFactBundle, tag: TacticalTag) -> list[TacticalFact]:
    return [fact for fact in bundle.tactics if fact.tag is tag]


# --- ① 전술 블런더 -------------------------------------------------------------


async def test_hanging_queen_blunder(engine: StockfishEngine) -> None:
    bundle = await analyze(engine, HANGING_QUEEN, "h5e5")
    assert bundle.grade is MoveGrade.BLUNDER
    assert bundle.cp_loss == bundle.eval_before_cp - bundle.eval_after_cp > 500
    assert len(bundle.best_moves) == 3
    assert bundle.refutation_pv[0] == "c6e5"
    assert bundle.refutation_san[0] == "Nxe5"
    assert bundle.material_delta_cp == -800  # 폰을 잡고 퀸을 잃음

    [hanging] = find(bundle, TacticalTag.HANGING_PIECE)
    assert hanging.targets == (ref("white queen e5"),)
    assert hanging.actor == ref("black knight c6")
    assert hanging.realized
    [gain] = find(bundle, TacticalTag.CAPTURE_GAIN)
    assert (gain.side, gain.material_cp) == (Side.BLACK, 800)


async def test_move_that_allows_a_knight_fork(engine: StockfishEngine) -> None:
    bundle = await analyze(engine, KNIGHT_FORK, "h7h6")
    assert bundle.grade is MoveGrade.BLUNDER
    assert bundle.material_delta_cp < 0

    [fork] = find(bundle, TacticalTag.FORK)
    assert (fork.side, fork.ply, fork.realized) == (Side.WHITE, 1, True)
    assert fork.actor == ref("white knight c7")
    assert set(fork.targets) == {ref("black king e8"), ref("black rook a8")}

    threat = bundle.null_move_threat
    assert threat is not None
    assert (threat.move, threat.is_serious) == ("b5c7", True)


# --- ② 핀으로 인한 불법 수 -------------------------------------------------------


async def test_pinned_move_is_explained_without_engine() -> None:
    unused = StockfishEngine(path="엔진을-부르면-실패한다")
    result = await FactExtractor(unused).extract(PINNED_KNIGHT, "e2c3")
    assert isinstance(result, IllegalMoveFact)
    assert result.reason is IllegalReason.PINNED_PIECE
    assert result.piece == ref("white knight e2")
    assert result.king == ref("white king e1")
    assert result.attackers == (ref("black rook e8"),)
    assert not unused.running


# --- ③ 포지션 열세 --------------------------------------------------------------


async def test_positional_disadvantage_without_material_loss(
    engine: StockfishEngine,
) -> None:
    bundle = await analyze(engine, EXPOSED_KING, "a2a3")
    assert bundle.eval_after_cp < -150
    assert bundle.material_delta_cp == 0
    assert not [fact for fact in bundle.tactics if fact.realized]

    white, black = bundle.positional.white, bundle.positional.black
    assert white.king_on_open_file
    assert white.enemy_heavy_pieces_on_those_files == (ref("black rook e8"),)
    assert white.castling is CastlingStatus.LOST
    assert black.castling is CastlingStatus.CASTLED_KINGSIDE
    assert not black.king_on_open_file
    assert bundle.positional.mobility_diff == white.mobility - black.mobility < -5


# --- ④ 체크 상태의 Null-Move -----------------------------------------------------


async def test_null_move_is_skipped_in_check(engine: StockfishEngine) -> None:
    assert chess.Board(IN_CHECK).is_check()
    assert await engine.analyze_null_move(IN_CHECK) is None
    bundle = await analyze(engine, IN_CHECK, "c2c3")
    assert bundle.null_move_threat is None
    assert bundle.best_moves


# --- 엔진을 쓰는 그 밖의 경우 ------------------------------------------------------


async def test_allowing_mate_in_one(engine: StockfishEngine) -> None:
    fen = "rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2"
    bundle = await analyze(engine, fen, "g2g4")
    assert (bundle.grade, bundle.mate_in) == (MoveGrade.BLUNDER, -1)
    assert bundle.refutation_san == ("Qh4#",)
    [mate] = find(bundle, TacticalTag.MATE_THREAT)
    assert (mate.side, mate.mate_in) == (Side.BLACK, 1)
    assert mate.targets == (ref("white king e1"),)


async def test_moves_that_end_the_game(engine: StockfishEngine) -> None:
    fen = "7k/8/6K1/8/8/8/8/5Q2 w - - 0 1"
    mate, stalemate = [await analyze(engine, fen, m) for m in ("f1f8", "f1f7")]
    assert (mate.game_end, mate.grade, mate.mate_in) == (
        GameEnd.CHECKMATE, MoveGrade.BEST, 1,
    )
    assert (stalemate.game_end, stalemate.grade) == (GameEnd.STALEMATE, MoveGrade.BLUNDER)
    assert stalemate.refutation_pv == ()


async def test_missed_win_is_not_reported_as_opponent_threat(
    engine: StockfishEngine,
) -> None:
    fen = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"
    threat = (await analyze(engine, fen, "d8h4")).null_move_threat
    assert threat is not None
    assert threat.swing_cp > 1000
    assert not threat.is_serious


async def test_line_cut_off_in_the_middle_of_a_trade_is_completed(
    engine: StockfishEngine,
) -> None:
    """엔진 수순이 Bxf6에서 끊겨 되잡는 수가 빠지는 국면(깊이 10)."""
    fen = "rn3kn1/pppNp2r/3p4/6Bp/1P1P4/2K5/b1P1PPPP/R4BNR b - - 0 12"
    result = await FactExtractor(engine).extract(fen, "b8d7", depth=10)
    assert isinstance(result, AnalysisFactBundle)
    assert len(result.refutation_pv) == 4
    assert result.material_delta_cp == 0


async def test_output_is_deterministic_and_round_trips(engine: StockfishEngine) -> None:
    first = await analyze(engine, KNIGHT_FORK, "h7h6")
    second = await analyze(engine, KNIGHT_FORK, "h7h6")
    assert first.model_dump_json() == second.model_dump_json()
    adapter: TypeAdapter[MoveAnalysis] = TypeAdapter(MoveAnalysis)
    assert adapter.validate_json(first.model_dump_json()) == first


# --- 규칙 기반 탐지(엔진 불필요) ----------------------------------------------------


@pytest.mark.parametrize("fen", ["엉터리", "8/8/8/8/8/8/8/K7 w - - 0 1"])
async def test_invalid_position_is_rejected(fen: str) -> None:
    with pytest.raises(InvalidPositionError):
        await FactExtractor(StockfishEngine(path="x")).extract(fen, "a1a2")


@pytest.mark.parametrize(
    ("fen", "move", "reason"),
    [
        (chess.STARTING_FEN, "e4e5", IllegalReason.NO_PIECE),
        (chess.STARTING_FEN, "e7e5", IllegalReason.NOT_YOUR_TURN),
        (chess.STARTING_FEN, "d1d2", IllegalReason.OWN_PIECE_ON_TARGET),
        (chess.STARTING_FEN, "a1a5", IllegalReason.PATH_BLOCKED),
        (chess.STARTING_FEN, "b1b3", IllegalReason.PIECE_CANNOT_MOVE_THERE),
        (chess.STARTING_FEN, "e1g1", IllegalReason.CASTLING_BLOCKED),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8", IllegalReason.PROMOTION_REQUIRED),
        (chess.STARTING_FEN, "e2e4q", IllegalReason.PROMOTION_NOT_ALLOWED),
        (IN_CHECK, "a2a3", IllegalReason.CHECK_NOT_RESOLVED),
        ("4k3/8/8/8/8/8/r7/4K3 w - - 0 1", "e1e2", IllegalReason.KING_INTO_CHECK),
        ("8/8/8/K2pP2r/8/8/8/4k3 w - d6 0 1", "e5d6", IllegalReason.EXPOSES_KING),
        ("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "e1g1", IllegalReason.CASTLING_RIGHT_LOST),
        ("4k3/8/8/8/4r3/8/8/4K2R w K - 0 1", "e1g1", IllegalReason.CASTLING_OUT_OF_CHECK),
        ("4k3/8/8/8/5r2/8/8/4K2R w K - 0 1", "e1g1", IllegalReason.CASTLING_THROUGH_CHECK),
    ],
)
async def test_illegal_reasons(fen: str, move: str, reason: IllegalReason) -> None:
    fact = explain_illegal_move(chess.Board(fen), chess.Move.from_uci(move))
    assert fact is not None
    assert fact.reason is reason


@pytest.mark.parametrize(
    ("fen", "square", "gain"),
    [
        ("4k3/8/8/3p4/8/8/8/3RK3 w - - 0 1", "d5", 100),  # 무방비 폰
        ("4k3/8/4p3/3p4/8/8/8/3RK3 w - - 0 1", "d5", 0),  # 지켜진 폰을 룩으로는 못 잡음
        ("3rk3/8/8/3n4/8/8/3R4/3RK3 w - - 0 1", "d5", 300),  # 뒤에 겹친 룩까지 계산
        ("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1", "d5", 300),
        ("4r1k1/8/8/3n4/4P3/8/8/4K3 w - - 0 1", "d5", 0),  # e4 폰은 핀에 걸려 못 잡음
    ],
)
async def test_exchange_calculation(fen: str, square: str, gain: int) -> None:
    assert best_exchange(chess.Board(fen), chess.parse_square(square)) == gain


async def test_fork_needs_a_safe_attacker_and_real_targets() -> None:
    fork = chess.Board("r3k3/2N5/8/8/8/8/8/4K3 b - - 0 1")
    assert fork_targets(fork, chess.C7) == [ref("black rook a8"), ref("black king e8")]
    capturable = chess.Board("r2qk3/2N5/8/8/8/8/8/4K3 b - - 0 1")
    assert fork_targets(capturable, chess.C7) == []


async def test_absolute_and_relative_pins() -> None:
    absolute = find_pins(chess.Board(PINNED_KNIGHT))
    assert [(p.pinned, p.behind, p.absolute) for p in absolute] == [
        (ref("white knight e2"), ref("white king e1"), True)
    ]
    relative = find_pins(
        chess.Board("rnbqkb1r/ppp2ppp/4pn2/3p2B1/3P4/2N5/PPP1PPPP/R2QKBNR b KQkq - 0 4")
    )
    assert [(p.pinner, p.pinned, p.behind, p.absolute) for p in relative] == [
        (
            ref("white bishop g5"),
            ref("black knight f6"),
            ref("black queen d8"),
            False,
        )
    ]


async def test_pawn_structure_and_castling_inference() -> None:
    facts = describe_position(
        chess.Board("2kr3r/p1p2ppp/2p5/8/8/8/PPP2PPP/R4K1R w - - 0 1")
    )
    white, black = facts.white, facts.black
    assert (black.isolated_pawns, black.doubled_pawn_files) == (("c6", "a7", "c7"), ("c",))
    assert (black.isolated_pawn_count, black.doubled_pawn_count) == (3, 1)
    assert (white.isolated_pawn_count, white.doubled_pawn_count) == (0, 0)
    assert black.castling is CastlingStatus.CASTLED_QUEENSIDE
    assert black.castling_inferred
    assert white.castling is CastlingStatus.LOST
    start = describe_position(chess.Board())
    assert start.white.castling is CastlingStatus.AVAILABLE
    assert (start.white.mobility, start.mobility_diff) == (20, 0)


@pytest.mark.parametrize(
    ("best", "played", "grade"),
    [
        ((30, None), (30, None), MoveGrade.BEST),
        ((30, None), (0, None), MoveGrade.GOOD),
        ((30, None), (-50, None), MoveGrade.INACCURACY),
        ((30, None), (-100, None), MoveGrade.MISTAKE),
        ((30, None), (-200, None), MoveGrade.BLUNDER),
        ((1500, None), (1200, None), MoveGrade.GOOD),  # 이미 이긴 국면
        ((9997, 3), (9995, 5), MoveGrade.GOOD),  # 더 느린 메이트
        ((9997, 3), (1200, None), MoveGrade.INACCURACY),
        ((9997, 3), (100, None), MoveGrade.BLUNDER),
        ((0, None), (-9998, -2), MoveGrade.BLUNDER),
        ((-1500, None), (-9998, -2), MoveGrade.INACCURACY),
    ],
)
async def test_grading(
    best: tuple[int, int | None], played: tuple[int, int | None], grade: MoveGrade
) -> None:
    first, second = (
        EngineLine(move=move, san="", score_cp=cp, mate_in=mate, pv=(move,))
        for move, (cp, mate) in (("a2a3", best), ("a2a4", played))
    )
    assert grade_move(first, second) is grade
