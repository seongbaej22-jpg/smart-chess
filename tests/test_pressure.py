"""타깃과 화력 겹침(TargetPressure), 유효 활동성, LED 색 문법 테스트.

탐지기 테스트의 국면은 손으로 확인할 수 있는 작은 국면이고, 기대값은 구현이 아니라 판에서 눈으로 센 것이다.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import chess
import pytest
from coach_table import open_table

from app.analyzer.activity import FORWARD_WEIGHT, activity_of, forward_squares
from app.analyzer.evidence import (
    AXIS_OF,
    ConceptId,
    EvaluationAxis,
    EvidenceExtractor,
    EvidenceItem,
    PositionDiagnosis,
    static_evidence,
)
from app.analyzer.fact_extractor import FactExtractor, best_exchange
from app.analyzer.position_factors import Factor, FactorKind, position_factors
from app.analyzer.pressure import (
    CastlingSide,
    LineType,
    cross_fires,
    invasion,
    is_hole,
    king_zone,
    tied_defenders,
    weak_squares,
)
from app.analyzer.proof import LED_COLORS, LedColor, LedRole, leds, prove
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.concept_cards import CARDS, Physics
from app.coach.layers import explain_layer
from app.coach.pressure_lines import claims
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    CoachTool,
    Layer,
    SessionMode,
)
from app.core.schemas import AnalysisFactBundle, Side

# 백은 폰 하나를 앞서고, d6 룩이 열린 d파일로 들어와 f1 비숍과 함께 a6 폰을 겨눈다.
INVADED = "r3k2r/1p3ppp/p2Rbn2/2p5/4P3/2N5/PPP2PPP/2K2B1R b kq - 0 1"


async def diagnose(fen: str, depth: int) -> PositionDiagnosis:
    async with StockfishEngine() as engine:
        best = (await engine.analyze_position(fen, 1, depth=depth)).lines[0].move
        facts = await FactExtractor(engine).extract(fen, best, depth=depth)
        assert isinstance(facts, AnalysisFactBundle)
        return await EvidenceExtractor(engine, depth=depth).diagnose(facts)


def names(squares: object) -> set[str]:
    assert isinstance(squares, tuple | list | set | frozenset | chess.SquareSet)
    return {chess.square_name(s) for s in squares}


def lit(item: EvidenceItem) -> dict[LedRole, set[str]]:
    return {group.role: set(group.squares) for group in item.layer1_evidence.led_groups}


def random_boards(seed: int, count: int) -> list[chess.Board]:
    picker = random.Random(seed)
    boards: list[chess.Board] = []
    while len(boards) < count:
        board = chess.Board()
        for _ in range(picker.randint(8, 70)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(picker.choice(moves))
        boards.append(board)
    return boards


# --- 탐지기 1: 폰이 지킬 수 없는 칸 ---------------------------------------------------


def test_a_square_no_pawn_can_ever_guard_is_a_hole() -> None:
    # 흑의 c폰은 없고 e폰은 이미 e5까지 나와서, d5는 어떤 흑 폰도 지킬 수 없다.
    board = chess.Board("r2q1rk1/pp3ppp/3p1n2/4p3/4P3/1BN5/PPP2PPP/R2Q1RK1 w - - 0 1")
    assert is_hole(board, chess.D5, chess.WHITE)
    hole = next(w for w in weak_squares(board, chess.WHITE) if w.square == chess.D5)
    assert names(hole.attackers) == {"b3", "c3", "d1"}
    assert hole.margin == 4 - 1  # 백은 e4 폰까지 넷, 흑은 f6 나이트 하나
    proof = prove(board, next(f for f in position_factors(board) if f.key_square == "d5"))
    assert proof.target_squares == ("d5",)
    assert proof.metrics["is_pawn_undefendable_hole"] == 1
    assert {a.square: a.line_type for a in proof.attackers} == {
        "b3": LineType.DIAGONAL,
        "c3": LineType.KNIGHT,
        "d1": LineType.FILE,
        "e4": LineType.PAWN,
    }


def test_a_square_a_pawn_can_still_reach_is_not_a_hole() -> None:
    # c7 폰이 c6으로 나오면 d5를 지킨다.
    board = chess.Board("r2q1rk1/ppp2ppp/3p1n2/4p3/4P3/1BN5/PPP2PPP/R2Q1RK1 w - - 0 1")
    assert not is_hole(board, chess.D5, chess.WHITE)
    assert all(w.square != chess.D5 for w in weak_squares(board, chess.WHITE))


# --- 탐지기 2: 교차 협공 -------------------------------------------------------------


def test_two_pieces_on_different_lines_make_a_cross_fire() -> None:
    board = chess.Board(INVADED)
    (fire,) = [c for c in cross_fires(board, chess.WHITE) if c.target == chess.A6]
    assert names(fire.attackers) == {"d6", "f1"}
    assert fire.margin == 0  # b7 폰과 a8 룩이 지킨다
    assert names(fire.tied) == {"b7"}  # b7이 비키면 a6를 정말로 잃는다
    factor = next(f for f in position_factors(board) if f.kind is FactorKind.CROSS_FIRE)
    proof = prove(board, factor)
    assert {a.square: a.line_type for a in proof.attackers} == {
        "d6": LineType.RANK,
        "f1": LineType.DIAGONAL,
    }
    assert {d.square: d.is_tied_down for d in proof.defenders} == {"b7": True, "a8": False}


def test_one_attacker_or_plenty_of_defenders_is_not_a_cross_fire() -> None:
    lone = chess.Board("r3k3/1p6/p2R4/8/8/8/8/4K3 w - - 0 1")
    assert not cross_fires(lone, chess.WHITE)
    # f6 나이트를 둘이 겨누지만 g7 폰, e7 비숍, d7 나이트가 지키고, 하나가 빠져도 잃지 않는다.
    guarded = chess.Board("6k1/3nbppp/5n2/6B1/4N3/8/8/6K1 w - - 0 1")
    assert all(c.target != chess.F6 for c in cross_fires(guarded, chess.WHITE))


# --- 탐지기 3: 킹 존 화력 겹침 ---------------------------------------------------------


def test_fire_on_the_king_zone_adds_up_and_comes_first() -> None:
    board = chess.Board("r1bq1rk1/ppp2ppp/2n5/7Q/8/3B4/PPP2PPP/R1B2RK1 w - - 0 1")
    zone = king_zone(board, chess.BLACK)
    assert zone is not None
    assert names(zone.attackers) == {"d3", "h5"}
    assert names(zone.overlaps) == {"h7"}
    factor = next(
        f
        for f in position_factors(board)
        if f.kind is FactorKind.KING_ATTACK and f.side is Side.BLACK
    )
    proof = prove(board, factor)
    assert proof.target_squares[0] == "h7"
    assert proof.metrics["king_zone_attackers"] == 2
    assert (proof.metrics["attacker_count"], proof.metrics["defender_count"]) == (2, 1)
    first, second = claims(board, factor, proof)
    assert "h5 퀸" in first and "d3 비숍" in first and "흑 킹 옆 h7" in first
    assert "2개" in second and "1개" in second
    king = static_evidence(board, ConceptId.KING_SAFETY)
    assert king is not None
    others = [
        item
        for concept in ConceptId
        if (item := static_evidence(board, concept)) is not None
        and item.axis not in (EvaluationAxis.KING_SAFETY, EvaluationAxis.MATERIAL)
    ]
    assert others and all(item.priority_score < king.priority_score for item in others)


def test_a_single_attacker_near_the_king_is_not_a_convergence() -> None:
    board = chess.Board("r1bq1rk1/ppp2ppp/2n5/8/8/3B4/PPP2PPP/R1B2RK1 w - - 0 1")
    assert not any(
        f.kind is FactorKind.KING_ATTACK and f.side is Side.BLACK for f in position_factors(board)
    )


# --- 탐지기 4: 침투한 룩과 타깃 ---------------------------------------------------------


def test_an_open_file_is_told_through_what_the_rook_hits() -> None:
    view = invasion(chess.Board(INVADED), chess.D6)
    assert view.open_file
    assert names(view.prey) == {"a6", "e6"}
    assert names(view.entries) == {"d7"}
    assert (view.castling, names(view.castling_squares)) == (CastlingSide.LONG, {"d8"})
    assert view.partners == ()  # h1 룩은 f1 비숍에 막혀 d파일로 올 수 없다


def test_a_second_rook_that_can_join_the_file_is_a_battery() -> None:
    board = chess.Board("r3k2r/1p3ppp/p2R1n2/8/4P3/8/PPP2PPP/4R1K1 b kq - 0 1")
    assert names(invasion(board, chess.D6).partners) == {"e1"}


def test_an_open_file_without_a_target_is_not_a_reason() -> None:
    # d파일은 열려 있지만 d1 룩의 길을 d4의 자기 비숍이 막아 겨누는 것이 없다.
    board = chess.Board("4r1k1/ppp2ppp/8/8/3B4/8/PPP2PPP/3R2K1 w - - 0 1")
    rooks = [f for f in position_factors(board) if f.kind is FactorKind.ROOK_FILE]
    assert all(f.pieces[0].square != "d1" for f in rooks)


# --- 반례 국면 ----------------------------------------------------------------------


@pytest.mark.parametrize("depth", [8, 12])
async def test_the_invading_rook_outranks_an_ordinary_knight(depth: int) -> None:
    board = chess.Board(INVADED)
    found = await diagnose(INVADED, depth)
    assert found.leader is Side.WHITE
    positional = [i for i in found.evidence if i.concept_id is not ConceptId.MATERIAL]
    top = positional[0]
    assert found.evidence[0] == top  # 폰 하나보다 타깃 근거를 앞세운다
    assert top.axis in (EvaluationAxis.PIECE_ACTIVITY, EvaluationAxis.KING_SAFETY)
    assert "d6" in {a.square for a in top.target_pressure.attackers}
    assert {"a6", "e6", "d8"} & set(top.target_pressure.target_squares)
    assert activity_of(board, chess.D6).excess > activity_of(board, chess.C3).excess
    for item in (*found.evidence, *found.counters, *found.observations):
        pieces = [ref.square for ref in item.factor.pieces]
        assert not (item.factor.kind is FactorKind.STRONG_PIECE and pieces == ["c3"])
        assert not {"b1", "d1", "e2"} & lit(item).get(LedRole.CONTROL, set())
    beats = explain_layer(
        BeatRequest(tool=CoachTool.EXPLAIN_POSITION, fen=INVADED, diagnosis=found)
    )
    spoken = " ".join(beat.speak for beat in beats)
    assert "d6 룩" in spoken and "a6 폰" in spoken
    assert "폰 하나 앞선 데다" in spoken  # 기물 차이는 따로 떼지 않고 압박과 묶어 말한다
    assert "활약" not in spoken


async def test_one_attacker_is_not_told_as_two_reasons() -> None:
    """e8 룩이 e2 비숍을 겨눈다는 말과, 그 비숍에 막혀 있다는 말은 같은 이야기다."""
    fen = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1"
    found = await diagnose(fen, 12)
    for later, item in enumerate(found.evidence):
        hunters = [a.square for a in item.target_pressure.attackers]
        for first in found.evidence[:later]:
            goals = set(first.target_pressure.target_squares)
            named = [a.square for a in first.target_pressure.attackers[:1]]
            assert hunters != named or not goals & set(item.target_pressure.target_squares)
    beats = explain_layer(BeatRequest(tool=CoachTool.EXPLAIN_POSITION, fen=fen, diagnosis=found))
    assert sum("e8 룩" in beat.speak for beat in beats) <= 1
    # 막힌 파일을 따로 물으면 여전히 답할 수 있다
    assert found.find(ConceptId.BLOCKED_OPEN_FILE) is not None


async def test_the_whole_drill_down_works_on_the_counterexample() -> None:
    async with open_table(INVADED, SessionMode.REVIEW) as table:
        for layer in (0, 1, 2, 3):
            await table.say("왜 불리해?" if layer == 0 else "왜?")
            assert table.session.explanation is not None
            assert table.session.explanation.current_layer == layer
            assert all(beat.speak for beat in table.last_script().beats)
        await table.say("알겠어")
        assert table.session.fen == INVADED
        table.assert_in_sync()


# --- 유효 활동성 ---------------------------------------------------------------------


def test_retreats_never_count_as_activity() -> None:
    work = activity_of(chess.Board(INVADED), chess.C3)
    assert work.forward == ("d5",)
    assert {"b1", "d1", "e2"} <= set(work.retreats)
    assert "b5" not in (*work.forward, *work.retreats)  # a6 폰에게 바로 잡히는 칸


def test_role_bonuses_match_the_piece() -> None:
    def score(fen: str, square: str) -> float:
        return activity_of(chess.Board(fen), chess.parse_square(square)).score

    kings = "6k1/{}/8/8/{}/8/8/6K1 w - - 0 1"
    assert score(kings.format("8", "N7"), "a4") < score(kings.format("8", "3N4"), "d4")
    closed = "6k1/3p4/8/8/8/8/3P4/3R2K1 w - - 0 1"
    opened = "6k1/8/8/8/8/8/8/3R2K1 w - - 0 1"
    assert score(closed, "d1") < score(opened, "d1") < score("6k1/8/3R4/8/8/8/8/6K1 w - - 0 1", "d6")
    walled = "6k1/8/8/8/8/3P4/4B3/6K1 w - - 0 1"
    assert score(walled, "e2") < score("6k1/8/8/8/8/8/4B3/6K1 w - - 0 1", "e2")


def test_a_retreat_that_saves_a_friend_is_worth_more() -> None:
    # b1로 물러난 룩은 공격받는 b2 폰을 지킨다. 퀸이 없으면 지킬 것도 없다.
    needed = activity_of(chess.Board("6k1/8/8/8/1q6/8/1P6/R6K w - - 0 1"), chess.A1).score
    idle = activity_of(chess.Board("6k1/8/8/8/8/8/1P6/R6K w - - 0 1"), chess.A1).score
    assert needed != idle


# --- 모든 근거에 공통인 약속 --------------------------------------------------------------


def test_every_factor_belongs_to_one_axis_in_order_of_danger() -> None:
    assert set(AXIS_OF) == set(FactorKind)
    assert [axis.value for axis in EvaluationAxis] == [
        "king_safety",
        "material",
        "piece_activity",
        "pawn_structure",
        "space_center",
        "development_initiative",
    ]


def test_pressure_can_be_recounted_on_the_board() -> None:
    """적힌 공격·수비 기물과 수를 구현과 따로 python-chess로 다시 센다."""
    checked = 0
    for board in random_boards(5, 60):
        for factor in position_factors(board):
            proof, by = prove(board, factor), factor.favors is Side.WHITE
            if not proof.target_squares:
                continue
            main = chess.parse_square(proof.target_squares[0])
            for color, key in ((by, "attacker_count"), (not by, "defender_count")):
                free = [s for s in board.attackers(color, main) if main in board.pin(color, s)]
                assert proof.metrics[key] == len(free), (board.fen(), factor.kind)
            named = [(a.square, a.piece) for a in proof.attackers]
            named += [(d.square, d.piece) for d in proof.defenders]
            named += [(b.square, b.piece) for b in proof.blockers]
            for square, name in named:
                piece = board.piece_at(chess.parse_square(square))
                assert piece is not None
                assert chess.piece_name(piece.piece_type) == name
            assert all(board.color_at(chess.parse_square(a.square)) == by for a in proof.attackers)
            checked += 1
    assert checked > 200


def test_a_tied_defender_really_cannot_leave() -> None:
    checked = 0
    for board in random_boards(8, 80):
        for by in chess.COLORS:
            view = board.copy(stack=False)
            view.turn, view.ep_square = by, None
            for target in chess.SquareSet(board.occupied_co[not by] & ~board.kings):
                for guard in tied_defenders(board, target, by):
                    assert best_exchange(view, target) == 0
                    after = view.copy(stack=False)
                    after.remove_piece_at(guard)
                    assert best_exchange(after, target) > 0
                    checked += 1
    assert checked > 30


def test_led_grammar_is_the_same_for_every_factor() -> None:
    assert LED_COLORS == {
        LedRole.TARGET: LedColor.RED,
        LedRole.ATTACKER: LedColor.ORANGE,
        LedRole.CONTROL: LedColor.GREEN,
        LedRole.DEFENDER: LedColor.BLUE,
        LedRole.BLOCKER: LedColor.YELLOW,
    }
    active = {FactorKind.STRONG_PIECE, FactorKind.OUTPOST, FactorKind.BISHOP_PAIR,
              FactorKind.ROOK_FILE, FactorKind.ROOK_SEVENTH, FactorKind.MOBILITY}  # fmt: skip
    for board in random_boards(21, 60):
        for factor in position_factors(board):
            proof, by = prove(board, factor), factor.favors is Side.WHITE
            groups = {g.role: g.squares for g in leds(board, factor, proof)}
            for square in groups.get(LedRole.ATTACKER, ()):
                assert board.color_at(chess.parse_square(square)) == by
            for square in groups.get(LedRole.DEFENDER, ()):
                assert board.color_at(chess.parse_square(square)) != by
            if factor.kind in active:
                assert set(groups.get(LedRole.CONTROL, ())) <= forward_squares(board, by)
    assert FORWARD_WEIGHT == 1.0


def test_the_page_knows_every_led_color_and_role() -> None:
    page = (Path(__file__).parents[1] / "web" / "index.html").read_text(encoding="utf-8")
    kinds = re.search(r"const LED_KINDS = \[(.*?)\]", page)
    assert kinds is not None
    for color in LedColor:
        assert f'"{color}"' in kinds[1] and f".cell.{color} " in page
    legend = re.search(r"evidence: \[(.*?)\]\],", page)
    assert legend is not None and legend[1].count("[") == len(LedRole)
    assert all(f"{axis}:" in page for axis in EvaluationAxis)


# --- 문장 -------------------------------------------------------------------------


def test_reasons_name_the_target_instead_of_a_label() -> None:
    banned = ("열려 있어요", "활약", "활발하게")
    for board in random_boards(31, 80):
        for factor in position_factors(board):
            proof = prove(board, factor)
            lines = claims(board, factor, proof)
            assert 1 <= len(lines) <= 2
            for line in lines:
                assert MIN_SPEAK_CHARS <= len(line) <= MAX_SPEAK_CHARS, (line, board.fen())
                assert not any(word in line for word in banned), line
            if factor.kind in (FactorKind.CROSS_FIRE, FactorKind.ROOK_SEVENTH, FactorKind.ROOK_FILE):
                assert proof.target_squares[0] in lines[0], (lines[0], board.fen())


def test_values_are_explained_by_what_happens_on_the_board() -> None:
    assert {card.layer2_value.physics for card in CARDS.values()} == set(Physics)
    for card in CARDS.values():
        value = card.layer2_value
        for text in (value.mechanism, value.principle, value.misconception):
            assert not re.search(r"것과 같아요|셈이에요\.$.*처럼|복도|벤치|고속도로", text), text


def factor_of(board: chess.Board, kind: FactorKind) -> Factor:
    return next(f for f in position_factors(board) if f.kind is kind)


def test_layer_two_points_at_the_tied_piece_on_this_board() -> None:
    item = static_evidence(chess.Board(INVADED), ConceptId.CROSS_FIRE)
    assert item is not None
    beats = explain_layer(
        BeatRequest(
            tool=CoachTool.EXPLAIN_LAYER,
            fen=INVADED,
            layer=Layer.VALUE,
            concept=ConceptId.CROSS_FIRE,
            evidence=item,
        )
    )
    assert "b7 폰은 a6 폰을 지키느라 묶여 있어요." in [beat.speak for beat in beats]
