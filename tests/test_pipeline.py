"""화력 지도 → 한 수 증원·수비 제거 → 엔진 수순 앵커링, 세 단계의 회귀 테스트.

한 수 위협이 정말 통하는지는 제품의 교환 계산 대신 spoken_truth의 독립 계산으로 다시 확인한다.
"""

from __future__ import annotations

import time
from pathlib import Path

import chess
import pytest
from coach_table import open_table
from spoken_truth import _free as free_pieces
from spoken_truth import _wins as exchange_wins
from spoken_truth import lies
from test_pressure import INVADED, diagnose, factor_of, random_boards

from app.analyzer.activity import escape_squares
from app.analyzer.evidence import (
    ConceptId,
    DemoMode,
    DiagnosisKind,
    EvidenceItem,
    PlanAnchor,
    _item,
    _Plans,
    concept_of,
)
from app.analyzer.fact_extractor import describe_position
from app.analyzer.position_factors import Factor, FactorKind, is_endgame, position_factors
from app.analyzer.pressure import PressureMove, one_ply_moves
from app.analyzer.proof import LedRole, leds, prove
from app.analyzer.severity import Severity
from app.analyzer.tactic_motifs import tactic_factor
from app.coach.concept_cards import CARDS, VARIANTS, card_of
from app.coach.layers import explain_layer
from app.coach.pressure_lines import bound_material, claims, outweighed_material
from app.coach.questions import fears_trouble
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    CoachTool,
    Layer,
    SessionMode,
)
from app.core.schemas import PieceKind, Side

BROKEN_SHIELD = "r2q1rk1/pp3p1p/2p1bp2/3p4/3P4/2P2N2/PP3PPP/R2QR1K1 w - - 0 1"
HALF_OPEN = "r4r1k/ppp2p1p/2np1q2/3p4/3P2R1/2NP2P1/PPP2P1P/R2Q2K1 w - - 0 1"
ROOK_ENDING = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 35"
ITALIAN = "r2q1rk1/ppp2ppp/2np1n2/4p3/2B1P1b1/3P1N2/PPP2PPP/R1BQ1RK1 w - - 0 8"
RIM_KNIGHT = "r1bq1rk1/p1pp1ppp/2n2n2/4p3/N3P3/1P3N2/P1PP1PPP/R1BQ1RK1 w - - 0 8"
PINNED_GUARD = "8/ppp2pkp/5n2/8/4r3/8/PB3PPP/4Q1K1 w - - 0 25"
PINNED_KNIGHT = "r3k2r/pppb1ppp/2p2n2/1B2p3/1b2P3/2N2N2/PPP2PPP/R1BQK2R w KQkq - 0 8"
FRENCH = "r2q1rk1/pp1bbppp/2n1p3/2npP3/5P2/2N1BN2/PPPQB1PP/R4RK1 w - - 0 12"
BLOCKED_FILE = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1"


def kinds(fen: str, side: Side | None = None) -> set[FactorKind]:
    return {f.kind for f in position_factors(chess.Board(fen)) if side in (None, f.side)}


def factors(fen: str, kind: FactorKind) -> list[Factor]:
    return [f for f in position_factors(chess.Board(fen)) if f.kind is kind]


def lamps(board: chess.Board, factor: Factor) -> dict[LedRole, set[str]]:
    return {g.role: set(g.squares) for g in leds(board, factor, prove(board, factor))}


def told(board: chess.Board, factor: Factor) -> str:
    """근거를 말하는 문장. 문장마다 독립 검사기로 참인지 확인하고 돌려준다."""
    spoken = claims(board, factor, prove(board, factor))
    for text in spoken:
        assert not lies(board, text), text
    return " ".join(spoken)


# --- 1단계: 킹 앞 폰 방패 ---------------------------------------------------------


def test_a_missing_shield_pawn_lights_the_king_and_the_gap() -> None:
    board = chess.Board(BROKEN_SHIELD)
    (shield,) = factors(BROKEN_SHIELD, FactorKind.PAWN_SHIELD)
    assert shield.side is Side.BLACK and shield.pieces[0].square == "g8"
    assert lamps(board, shield)[LedRole.TARGET] == {"g7", "g8"}
    assert concept_of(shield) is ConceptId.KING_SAFETY
    assert "g7" in told(board, shield)


@pytest.mark.parametrize(
    ("fen", "why"),
    [
        ("r1bq1rk1/ppppppbp/5np1/8/8/5NP1/PPPPPPBP/RNBQ1RK1 w - - 0 1", "피앙케토"),
        ("r1bq1rk1/ppppppp1/5n1p/8/8/5N1P/PPPPPPP1/RNBQ1RK1 w - - 0 1", "한 칸 나간 h폰"),
        ("5rk1/5p1p/8/8/8/8/5PPP/3N2K1 w - - 0 1", "공격할 기물이 모자람"),
        ("r2qk2r/ppp2p1p/8/8/8/8/PPP2PPP/R2QK2R w KQkq - 0 1", "캐슬링하지 않은 킹"),
    ],
)
def test_a_sound_or_harmless_shield_is_not_a_weakness(fen: str, why: str) -> None:
    assert FactorKind.PAWN_SHIELD not in kinds(fen), why


def test_a_fianchetto_without_its_bishop_is_a_gap() -> None:
    fen = "r1bq1rk1/pppppp1p/5np1/8/8/5N2/PPPPPPPP/RNBQ1RK1 w - - 0 1"
    (shield,) = factors(fen, FactorKind.PAWN_SHIELD)
    assert shield.side is Side.BLACK


# --- 1단계: 킹 옆 반열린 파일 ------------------------------------------------------


def test_a_half_open_file_with_a_rook_on_it_is_a_king_file() -> None:
    board = chess.Board(HALF_OPEN)
    facts = describe_position(board)
    assert "g" in facts.black.open_files_near_king
    assert "g" not in facts.white.open_files_near_king
    line = next(line for line in facts.black.king_file_lines if line.file == "g")
    assert line.half_open
    (king_file,) = factors(HALF_OPEN, FactorKind.KING_FILE)
    assert king_file.side is Side.BLACK and king_file.others[0].square == "g4"
    assert "반열린 g파일" in told(board, king_file)


def test_a_half_open_file_without_a_rook_or_queen_is_not_reported() -> None:
    board = chess.Board(HALF_OPEN)
    board.remove_piece_at(chess.G4)
    assert not describe_position(board).black.open_files_near_king


def test_the_kings_file_and_the_rooks_file_are_different_concepts() -> None:
    (blocked,) = factors(BLOCKED_FILE, FactorKind.KING_FILE)
    (aimed,) = factors(HALF_OPEN, FactorKind.KING_FILE)
    rook = factors(BROKEN_SHIELD, FactorKind.ROOK_FILE)[0]
    ids = [concept_of(blocked), concept_of(aimed), concept_of(rook)]
    assert ids == [ConceptId.BLOCKED_OPEN_FILE, ConceptId.OPEN_FILE, ConceptId.ROOK_OPEN_FILE]


async def test_a_blocked_king_file_survives_the_rook_file_on_the_same_file() -> None:
    found = await diagnose(BLOCKED_FILE, 10)
    items = (*found.evidence, *found.counters, *found.observations)
    assert ConceptId.BLOCKED_OPEN_FILE in {item.concept_id for item in items}


# --- 1단계: 백랭크, 엔드게임, 중앙과 f1의 킹 ------------------------------------------


def test_a_back_rank_threat_is_seen_in_a_rook_ending() -> None:
    board = chess.Board(ROOK_ENDING)
    assert is_endgame(board, chess.WHITE)
    (weak,) = factors(ROOK_ENDING, FactorKind.BACK_RANK)
    assert weak.side is Side.BLACK and weak.others[0].square == "d1"
    board.push_uci("d1d8")
    assert board.is_checkmate()


def test_no_back_rank_threat_without_a_rook_or_queen() -> None:
    assert FactorKind.BACK_RANK not in kinds("6k1/5ppp/8/8/8/8/5PPP/3N2K1 w - - 0 35")


def test_a_rook_that_lets_the_king_out_is_not_a_back_rank_threat() -> None:
    """7번째 줄의 룩이 첫 줄로 들어오면 킹이 7번째 줄로 빠져나간다."""
    assert FactorKind.BACK_RANK not in kinds("6k1/3R4/8/8/8/8/5PPP/6K1 w - - 0 1")


@pytest.mark.parametrize(
    ("white", "ending"), [("RRN", False), ("RR", False), ("RN", True), ("Q", False), ("BN", True)]
)
def test_two_rooks_and_a_knight_still_attack_the_king(white: str, ending: bool) -> None:
    board = chess.Board("6k1/8/8/8/8/8/8/6K1 w - - 0 1")
    for square, symbol in zip((chess.A1, chess.B1, chess.C1), white, strict=False):
        board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    assert is_endgame(board, chess.WHITE) is ending


def test_a_king_stuck_on_f1_counts_as_uncastled() -> None:
    fen = "r1bq1rk1/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQ1K1R w - - 0 1"
    stuck = factors(fen, FactorKind.KING_CENTER)
    assert [f.pieces[0].square for f in stuck] == ["f1"]
    assert "구석의 룩을 가두고" in told(chess.Board(fen), stuck[0])


# --- 1단계: 핀 걸린 가짜 수비수, 갇힌 룩과 퀸 -----------------------------------------


def test_a_pinned_knight_does_not_guard_the_rook() -> None:
    board = chess.Board(PINNED_GUARD)
    assert board.attackers(chess.BLACK, chess.E4) == chess.SquareSet([chess.F6])
    found = tactic_factor(board, ("e1e4", "a7a5"), chess.WHITE, 500)
    assert found is not None and found.kind is FactorKind.HANGING_PIECE
    assert found.pieces[0].square == "e4" and found.others[0].square == "e1"
    assert "묶" in told(board, found)


def test_a_square_guarded_only_by_a_pinned_knight_is_not_an_escape() -> None:
    board = chess.Board(PINNED_KNIGHT)
    assert board.is_pinned(chess.WHITE, chess.C3)
    assert not escape_squares(board, chess.C3)
    # c6 폰이 없으면 d7 비숍이 a4를 겨눈다. 핀 걸린 c3 나이트는 a4를 지키지 못한다.
    board.remove_piece_at(chess.C6)
    assert chess.C3 in board.attackers(chess.WHITE, chess.A4)
    assert chess.A4 not in escape_squares(board, chess.B5)
    board.remove_piece_at(chess.B4)
    assert chess.A4 in escape_squares(board, chess.B5)  # 핀이 풀리면 안전한 칸이 된다


@pytest.mark.parametrize(
    ("fen", "square"),
    [
        ("6k1/8/8/2b5/3p4/2p5/2P3P1/1R4K1 w - - 0 1", None),
        ("6k1/8/8/8/1b6/4p3/2P1P1P1/2BRK3 w - - 0 1", None),
        ("rn2k3/1p1p4/1Bp5/8/8/8/6PP/6K1 w - - 0 1", None),
        ("rnb1k3/ppN1p3/8/8/8/8/6PP/6K1 w - - 0 1", "a8"),
    ],
)
def test_a_trapped_rook_must_really_be_lost(fen: str, square: str | None) -> None:
    trapped = {f.pieces[0].square for f in factors(fen, FactorKind.TRAPPED_PIECE)}
    assert trapped == ({square} if square else set())


# --- 1단계: 나쁜 비숍과 전초기지 오탐 ------------------------------------------------


def test_an_active_italian_bishop_is_not_bad() -> None:
    bad = {f.pieces[0].square for f in factors(ITALIAN, FactorKind.BAD_BISHOP)}
    assert "c4" not in bad


def test_a_bishop_behind_its_own_chain_is_still_bad() -> None:
    assert {f.pieces[0].square for f in factors(FRENCH, FactorKind.BAD_BISHOP)} >= {"d7"}


def test_a_rim_knight_is_not_on_an_outpost() -> None:
    assert "a4" not in {f.pieces[0].square for f in factors(RIM_KNIGHT, FactorKind.OUTPOST)}


def test_outposts_are_inside_the_board_and_safe() -> None:
    for board in random_boards(31, 150):
        for factor in position_factors(board):
            if factor.kind is not FactorKind.OUTPOST:
                continue
            square = chess.parse_square(factor.pieces[0].square)
            assert chess.square_file(square) not in (0, 7)
            view = board.copy(stack=False)
            view.turn, view.ep_square = not board.color_at(square), None
            assert view.is_check() or exchange_wins(view, square) <= 0, board.fen()


# --- 2단계: 한 수 증원과 수비 제거 --------------------------------------------------


def mover(board: chess.Board, by: chess.Color) -> chess.Board:
    view = board.copy(stack=False)
    if view.turn != by:
        view.turn, view.ep_square = by, None
    return view


def scan(fen: str, target: str, by: chess.Color = chess.WHITE) -> tuple[set[str], set[str]]:
    more, fewer = one_ply_moves(chess.Board(fen), chess.parse_square(target), by)
    return {m.move for m in more}, {m.move for m in fewer}


def test_a_second_rook_joins_the_attack_in_one_move() -> None:
    """e7 폰은 e8 룩 하나로 버티지만, a1 룩이 e1에 겹쳐 서면 무너진다."""
    more, _ = scan("4r1k1/4pp1p/6p1/8/8/4R3/5PPP/R5K1 w - - 0 1", "e7")
    assert "a1e1" in more


def test_a_piece_that_is_traded_off_does_not_reinforce() -> None:
    """g4 비숍이 f3 나이트와 맞바꾸면 되잡혀 사라지므로 e4 폰에 화력을 더하지 못한다."""
    more, fewer = scan(ITALIAN, "e4", chess.BLACK)
    assert "d6d5" in more and "g4f3" not in more | fewer


def test_taking_the_only_guard_brings_the_target_down() -> None:
    """f3 나이트가 d4 폰을 지킨다. g4 비숍이 나이트를 잡으면 d4가 무너진다."""
    fen = "3r2k1/ppp2ppp/2n5/8/3P2b1/4BN2/PP3PPP/6K1 b - - 0 1"
    more, fewer = scan(fen, "d4", chess.BLACK)
    assert "g4f3" in fewer
    guards = {m.move: m.guard for m in one_ply_moves(chess.Board(fen), chess.D4, chess.BLACK)[1]}
    assert guards["g4f3"] == "f3"


def test_a_target_that_already_falls_needs_no_extra_move() -> None:
    fen = "6k1/8/8/3p4/8/8/3R4/6K1 w - - 0 1"
    assert scan(fen, "d5") == (set(), set())


def _collapses(board: chess.Board, by: chess.Color, found: PressureMove) -> bool:
    """found를 실제로 두고, 상대가 한 수 쉬면 타깃을 이득으로 잡거나 공격 수가 앞서는지 본다."""
    goal, move = chess.parse_square(found.target), chess.Move.from_uci(found.move)
    after = mover(board, by)
    assert move in after.legal_moves
    after.push(move)
    if found.guard is not None and (guard := chess.parse_square(found.guard)) != move.to_square:
        assert guard in after.attacks(move.to_square)  # 쫓는 수는 수비 기물을 실제로 겨눈다
        after.remove_piece_at(guard)
    after = mover(after, by)
    if found.wins:
        return exchange_wins(after, goal) > 0
    return free_pieces(after, by, goal) > free_pieces(after, not by, goal)


@pytest.mark.parametrize("seed", range(3))
def test_every_one_ply_threat_works_when_it_is_played(seed: int) -> None:
    more_found = fewer_found = 0
    for board in random_boards(400 + seed, 60):
        for by in chess.COLORS:
            if board.turn != by and board.is_check():
                continue
            for target in chess.SquareSet(board.occupied_co[not by] & ~board.kings):
                more, fewer = one_ply_moves(board, target, by)
                more_found, fewer_found = more_found + len(more), fewer_found + len(fewer)
                for found in (*more, *fewer):
                    assert _collapses(board, by, found), (board.fen(), found)
    assert more_found > 20 and fewer_found > 5


def test_pressure_points_become_reasons_with_their_moves() -> None:
    board = chess.Board(ITALIAN)
    point = next(f for f in position_factors(board) if f.kind is FactorKind.PRESSURE_POINT)
    proof = prove(board, point)
    assert proof.target_squares == ("e4",)
    assert "d6d5" in {m.move for m in proof.reinforcer_moves}
    assert lamps(board, point)[LedRole.TARGET] == {"e4"}
    assert "d5" in told(board, point)


def test_the_one_ply_scan_is_fast() -> None:
    boards = random_boards(77, 120)
    spent = []
    for board in boards:
        start = time.perf_counter()
        for by in chess.COLORS:
            for target in chess.SquareSet(board.occupied_co[not by] & ~board.kings):
                one_ply_moves(board, target, by)
        spent.append(time.perf_counter() - start)
    # 모든 기물을 타깃으로 본 최악의 경우다. 느린 기계에서도 넘지 않을 넉넉한 상한을 둔다.
    assert sorted(spent)[len(spent) // 2] < 0.05


# --- 3단계: 수순을 먼저 대조하고 순위를 정한다 -----------------------------------------


def planned(
    fen: str, kind: FactorKind, *lines: tuple[str, ...], side: Side | None = None
) -> EvidenceItem:
    """엔진 대신 직접 준 수순으로 근거 하나를 만든다. 첫 수순이 최선이다."""
    board = chess.Board(fen)
    factor = next(
        f for f in position_factors(board) if f.kind is kind and side in (None, f.side)
    )
    plans = _Plans(board, factor.favors is Side.WHITE, DemoMode.PV, lines)
    item = _item(board, factor, Severity.CLEAR, plans, False)
    assert item is not None
    return item


HIT = ("d6a6", "a8a6", "f1a6")  # INVADED에서 백이 a6 폰을 잡는 수순
QUIET = ("c1b1", "e8e7", "b1c1")  # 타깃과 상관없는 킹 이동
WHITE_INVADED = INVADED.replace(" b ", " w ")


def test_the_line_that_hits_the_target_sets_the_bonus() -> None:
    best = planned(WHITE_INVADED, FactorKind.CROSS_FIRE, HIT, QUIET)
    good = planned(WHITE_INVADED, FactorKind.CROSS_FIRE, QUIET, HIT)
    missed = planned(WHITE_INVADED, FactorKind.CROSS_FIRE, QUIET)
    assert [i.anchor for i in (best, good, missed)] == [
        PlanAnchor.BEST,
        PlanAnchor.GOOD,
        PlanAnchor.MISSED,
    ]
    assert best.priority_score - good.priority_score == 60
    assert good.priority_score > missed.priority_score
    assert best.layer3_plan is not None and best.layer3_plan.plan_aligned
    assert missed.layer3_plan is not None and not missed.layer3_plan.plan_aligned
    assert good.layer3_plan is not None and good.layer3_plan.demo_moves_uci[0] == HIT[0]


def test_moving_the_attacker_away_does_not_match() -> None:
    """겨누던 룩이 움직였다는 것만으로는 근거와 맞물리지 않는다."""
    away = planned(WHITE_INVADED, FactorKind.CROSS_FIRE, ("d6d2", "e8e7", "d2d1"))
    assert "d6" in {a.square for a in away.target_pressure.attackers}
    assert away.anchor is PlanAnchor.MISSED


@pytest.mark.parametrize("first", ["e8e4", "e8e6", "e8e7"])
@pytest.mark.parametrize("reply", ["e1f1", "c1e3"])
def test_doubling_on_the_file_matches_even_when_a_piece_steps_in(first: str, reply: str) -> None:
    """백이 e3에 비숍을 놓아 줄을 막아도, a8 룩을 e파일에 겹치는 수는 그 줄을 노리는 수다."""
    fen = BLOCKED_FILE.replace(" w ", " b ")
    for kind in (FactorKind.KING_CENTER, FactorKind.ROOK_FILE, FactorKind.KING_FILE):
        item = planned(fen, kind, (first, reply, "a8e8"))
        assert item.anchor is PlanAnchor.BEST, kind


def test_a_quiet_move_after_a_piece_steps_in_does_not_match() -> None:
    item = planned(BLOCKED_FILE.replace(" w ", " b "), FactorKind.ROOK_FILE, ("a7a6", "c1e3", "b7b5"))
    assert item.anchor is PlanAnchor.MISSED


def test_playing_the_prepared_move_matches() -> None:
    board = chess.Board(ITALIAN)
    board.turn = chess.BLACK
    item = planned(board.fen(), FactorKind.PRESSURE_POINT, ("d6d5", "c4b3", "g8h8"))
    assert item.anchor is PlanAnchor.BEST
    assert [m.move for m in item.target_pressure.one_ply if m.played] == ["d6d5"]


async def test_reasons_on_the_engine_line_come_before_the_others() -> None:
    fens = (INVADED, BLOCKED_FILE, HALF_OPEN, FRENCH, BROKEN_SHIELD, RIM_KNIGHT)
    for fen in fens:
        found = await diagnose(fen, 10)
        for items in (found.evidence, found.counters):
            scores = [i.priority_score for i in items]
            assert scores == sorted(scores, reverse=True)
            seen_missed = False
            for item in items:
                plan = item.layer3_plan
                assert plan is None or plan.plan_aligned == item.is_anchored
                if item.factor.kind is FactorKind.MATERIAL:
                    continue
                seen_missed |= item.anchor is PlanAnchor.MISSED
                assert not (seen_missed and item.is_anchored), (fen, item.factor)
        if found.kind is DiagnosisKind.EVIDENCE:
            top = found.evidence[0]
            assert top.is_anchored or top.factor.kind is FactorKind.MATERIAL, fen


async def test_asking_again_after_a_line_only_demo_goes_on_instead_of_repeating() -> None:
    """근거 없이 수순만 보여 준 국면에서 더 물으면 같은 시연을 처음부터 되풀이하지 않는다."""
    fen = "r1b1kbnr/2pp1ppp/p2q4/np1N3Q/4Pp2/1B6/PPPP2PP/R1B1K1NR w KQkq - 0 9"
    async with open_table(fen, SessionMode.REVIEW) as table:
        await table.say("왜 유리해?")
        await table.say("왜?")
        shown = table.session.fen
        first = [beat.speak for beat in table.last_script().beats]
        assert shown != fen
        await table.say("그게 왜 문제인데?")
        assert [beat.speak for beat in table.last_script().beats] != first
        assert table.session.fen not in (fen, shown)
        await table.say("알겠어")
        assert table.session.fen == fen
        table.assert_in_sync()


async def test_without_a_matching_reason_only_the_line_is_told() -> None:
    fen = "r1b1kbnr/2pp1ppp/p2q4/np1N3Q/4Pp2/1B6/PPPP2PP/R1B1K1NR w KQkq - 0 9"
    found = await diagnose(fen, 10)
    assert found.kind is DiagnosisKind.DYNAMIC_LINE_ONLY
    assert found.line is not None and found.line.demo_moves_uci


ISOLATED_QUEEN_PAWN = "r2r2k1/pp2bppp/2n1p3/3q4/3P4/P3BN2/1P3PPP/R2QR1K1 b - - 0 1"


async def test_the_name_of_the_weakness_comes_with_its_pressure() -> None:
    """d4가 급소이면서 고립 폰이면 두 번 말하지 않고, 왜 약한지를 아는 고립 폰으로 말한다."""
    found = await diagnose(ISOLATED_QUEEN_PAWN, 12)
    told = [(i.concept_id, i.target_pressure.target_squares[:1]) for i in found.evidence]
    assert (ConceptId.ISOLATED_PAWN, ("d4",)) in told
    assert (ConceptId.PRESSURE_POINT, ("d4",)) not in told


async def test_what_both_sides_share_does_not_explain_the_lead() -> None:
    """좌우가 아니라 백과 흑이 거울처럼 같은 국면에서는 먼저 두는 수만이 차이다."""
    fen = "r1bqkb1r/pppp1ppp/2n2n2/1B2p3/1b2P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 6 5"
    board = chess.Board(fen)
    board.set_piece_at(chess.F8, None)
    found = await diagnose(board.fen(), 10)
    for item in found.evidence:
        flipped = {chess.square_name(chess.square_mirror(chess.parse_square(p.square))) for p in item.factor.pieces}
        assert item.factor.pieces and not any(
            i.factor.kind is item.factor.kind and {p.square for p in i.factor.pieces} == flipped
            for i in found.counters
        )


def test_a_discovered_attack_needs_only_one_piece_to_step_aside() -> None:
    """d4 폰도 비켜야 d8 룩이 d3에 닿는다면 'd6 폰이 비키면 d3을 노린다'는 거짓말이다."""
    fen = "r1br2k1/pp2bppp/3p1n2/4n3/3P4/P1NB3P/1P2NPP1/R1Q1K2R w KQ - 3 18"
    found = tactic_factor(chess.Board(fen), ("d4e5", "d6e5", "e1g1", "d8d3"), chess.BLACK, 300)
    assert found is None or found.kind is not FactorKind.DISCOVERED_ATTACK
    opened = fen.replace("3P4", "8")
    line = ("e1g1", "d6d5", "a3a4", "e5d3")
    assert tactic_factor(chess.Board(opened), line, chess.BLACK, 300) is not None


def test_a_fork_that_opens_later_is_not_told_as_happening_now() -> None:
    """f4 나이트가 비켜야 g3 퀸이 d6까지 닿는다. 지금 둘을 노린다고 하면 거짓말이다."""
    board = chess.Board("4rr1k/1b1p2pp/1p1b1p2/p7/P1B1PNn1/1P4Q1/1BPN1PPP/2R2RK1 w - - 1 20")
    line = ("f4g6", "h7g6", "g3d6")
    found = tactic_factor(board, line, chess.WHITE, 300)
    assert found is None or found.kind is not FactorKind.FORK


@pytest.mark.parametrize("ahead", [Side.WHITE, Side.BLACK])
def test_extra_material_is_told_with_a_weakness_nobody_attacks_yet(ahead: Side) -> None:
    pawns = "PPP" if ahead is Side.WHITE else "ppp"
    board = chess.Board("r2q1rk1/5p1p/8/8/8/8/5PPP/R2Q1RK1 w - - 0 1")
    for file, symbol in enumerate(pawns):
        rank = 1 if ahead is Side.WHITE else 6
        board.set_piece_at(chess.square(file, rank), chess.Piece.from_symbol(symbol))
    material, shield = (
        next(f for f in position_factors(board) if f.kind is kind)
        for kind in (FactorKind.MATERIAL, FactorKind.PAWN_SHIELD)
    )
    assert shield.side is Side.BLACK and not prove(board, shield).attackers
    text = (
        bound_material(material, shield, pressed=False)
        if ahead is Side.WHITE
        else outweighed_material(material, shield, pressed=False)
    )
    assert MIN_SPEAK_CHARS <= len(text) <= MAX_SPEAK_CHARS and "약점" in text and "압박" not in text


async def test_a_weak_pawn_question_is_answered_about_that_pawn() -> None:
    async with open_table(ISOLATED_QUEEN_PAWN, SessionMode.REVIEW) as table:
        await table.say("지금 형세가 어때?")
        for text in ("왜 d4 폰이 약하다는 거야?", "백 폰이 왜 약해?"):
            decision = await table.say(text)
            assert decision.piece is PieceKind.PAWN
            spoken = [beat.speak for beat in table.last_script().beats]
            assert spoken[0] == CARDS[ConceptId.ISOLATED_PAWN].layer1_measure.criterion
            assert "d4 폰" in " ".join(spoken)


async def test_a_question_about_one_file_is_answered_about_that_file() -> None:
    async with open_table(BLOCKED_FILE, SessionMode.REVIEW) as table:
        await table.say("지금 형세가 어때?")
        decision = await table.say("e파일이 왜 문제라는 거야?")
        assert decision.file == "e" and decision.layer is Layer.MEASURE
        spoken = " ".join(beat.speak for beat in table.last_script().beats)
        assert "e8 룩" in spoken and "e2 비숍" in spoken
        moved = await table.say("룩이 e파일로 가면 어때?")
        assert moved.file is None


@pytest.mark.parametrize(
    ("fen", "question", "expected"),
    [
        # f파일이 열려 있고, 양쪽 룩 사이를 나이트 둘이 막고 있다
        ("r1bq1rk1/ppp3pp/2np1n2/4p3/4P3/2NP1N2/PPP3PP/R1BQ1RK1 w - - 0 1", "f파일이 열려 있으니까 위험한 거 아니야?", "f3 나이트와 f6 나이트가 막고 있어서 당장은 괜찮아요."),
        ("4k3/pppp1ppp/8/8/8/8/PPPP1PPP/4K3 w - - 0 1", "열린 e파일이 뭐야?", "e파일은 열려 있지만 룩도 퀸도 없어요."),
        ("4k3/pppp1ppp/8/8/8/8/PPPP1PPP/R3K3 w - - 0 1", "열린 파일이 뭐야?", "e파일은 열려 있지만 룩도 퀸도 없어요."),
        ("4k3/pppppppp/8/8/8/8/PPPPPPPP/R3K3 w - - 0 1", "열린 파일이 뭐야?", "열린 파일이 보이지 않아요."),
    ],
)
async def test_an_open_file_is_never_denied(fen: str, question: str, expected: str) -> None:
    """근거로 꼽지 않은 파일이라도 열려 있으면 '열린 파일이 없다'고 하지 않는다."""
    async with open_table(fen, SessionMode.REVIEW) as table:
        await table.say(question)
        spoken = " ".join(beat.speak for beat in table.last_script().beats)
        assert expected in spoken, spoken


async def test_a_pawn_move_question_is_not_about_weakness() -> None:
    async with open_table(ISOLATED_QUEEN_PAWN, SessionMode.REVIEW) as table:
        decision = await table.say("d4 폰이 d5로 가면 어떻게 돼?")
        assert decision.piece is None


# --- 문구 -------------------------------------------------------------------------


def test_a_king_shut_on_its_last_rank_is_told_without_counting_pawns() -> None:
    fen = "6k1/3R4/8/8/8/8/5PPP/6K1 w - - 0 1"
    board, seventh = chess.Board(fen), factors(fen, FactorKind.ROOK_SEVENTH)[0]
    text = told(board, seventh)
    assert "0개" not in text and "g8 킹" in text and "가뒀어요" in text
    assert "g8" in lamps(board, seventh)[LedRole.TARGET]
    item = planned(fen, FactorKind.ROOK_SEVENTH, ("d7a7",))
    request = BeatRequest(
        tool=CoachTool.EXPLAIN_POSITION, fen=fen, layer=Layer.MEASURE, evidence=item
    )
    assert "0개" not in " ".join(beat.speak for beat in explain_layer(request))


@pytest.mark.parametrize(
    ("question", "fears", "lead"),
    [
        ("e파일이 열려 있으니 위험한 거 아니야?", True, "아직은 아니에요, "),
        ("그래도 비숍이 막고 있으니 괜찮은 거 아니야?", False, "맞아요, "),
        ("안전하지 않은 거 아니야?", True, "아직은 아니에요, "),
    ],
)
def test_the_answer_agrees_only_with_a_right_guess(question: str, fears: bool, lead: str) -> None:
    assert fears_trouble(question) is fears
    item = planned(
        BLOCKED_FILE.replace(" w ", " b "), FactorKind.KING_FILE, ("g4f3", "g2f3", "e8e2")
    )
    request = BeatRequest(
        tool=CoachTool.EXPLAIN_POSITION,
        fen=BLOCKED_FILE,
        layer=Layer.VALUE,
        evidence=item,
        question=question,
        concept=ConceptId.BLOCKED_OPEN_FILE,
        challenge=True,
    )
    spoken = [beat.speak for beat in explain_layer(request)]
    assert spoken[0].startswith(lead) and "괜찮아요" in spoken[0], spoken


def test_variant_cards_follow_the_same_rules() -> None:
    for kind, card in VARIANTS.items():
        assert card_of(card.id, kind) is card and card is not CARDS[card.id]
        spoken = (
            card.layer1_measure.criterion,
            card.layer2_value.mechanism,
            card.layer2_value.principle,
            card.layer2_value.misconception,
            card.layer3_consequence.template,
        )
        for text in spoken:
            assert MIN_SPEAK_CHARS <= len(text) <= MAX_SPEAK_CHARS, (kind, text)


def test_the_page_shows_the_new_fields() -> None:
    page = Path("web/index.html").read_text(encoding="utf-8")
    for name in ("reinforcer_moves", "remover_moves", *(a.value for a in PlanAnchor)):
        assert name in page, name


def test_the_counterexample_target_is_still_the_a_pawn() -> None:
    fire = factor_of(chess.Board(INVADED), FactorKind.CROSS_FIRE)
    assert prove(chess.Board(INVADED), fire).target_squares == ("a6",)
