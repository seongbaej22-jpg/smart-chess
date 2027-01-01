"""원인 → 제약 → 실질 손익으로 설명하고, 원인이 확인되지 않으면 수순만 보여 주는 관문의 회귀 테스트.

X-ray 화력과 교환은 제품의 계산 대신 spoken_truth의 독립 계산으로 다시 확인한다.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import chess
import pytest
from coach_table import Table, open_table
from spoken_truth import fire, lies
from test_pressure import diagnose, random_boards

from app.analyzer.consequence import (
    BreachTrigger,
    PathKind,
    breach_forecast,
    development_gap,
    entry_denied,
    power_gap,
    unstoppable,
)
from app.analyzer.evidence import (
    ANCHOR_THRESHOLD,
    ConceptId,
    EvidenceItem,
    ExplanationMode,
    GateTrack,
    PositionDiagnosis,
    material_lead,
)
from app.analyzer.position_factors import FactorKind, position_factors
from app.analyzer.pressure import (
    CastlingSide,
    escape_route,
    fire_on,
    king_zone,
    potential_attackers,
    xray_attackers,
)
from app.analyzer.proof import prove
from app.coach.causal import unique_beats
from app.coach.concept_cards import CARDS, VARIANTS
from app.coach.layers import LINE_ONLY_LINES, explain_layer
from app.coach.questions import asks_meaning
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    BeatRole,
    CausalBeat,
    CoachTool,
    Layer,
    LayerExplained,
    SessionMode,
)
from app.core.schemas import Beat, MoveAction, Side

# e4·e8 룩이 e3 비숍 앞에 겹쳐 있고, 백 킹은 아직 가운데에 있다.
BATTERY = "4r1k1/ppq2ppp/2pb1n2/3p4/3Pr1b1/2PQBN2/PP2BPPP/R3K2R w KQ - 1 15"
# 기물 차이는 없거나 불리한 쪽이 오히려 많고, 킹 옆 어느 칸에도 화력이 겹치지 않았는데 수순으로만 크게 기우는
# 국면. Stockfish 16과 19, 깊이 8~14에서 모두 1.2폰 넘게 기운다.
LINE_ONLY = (
    "r1b1kbnr/2pp1ppp/p2q4/np1N3Q/4Pp2/1B6/PPPP2PP/R1B1K1NR w KQkq - 0 9",
    "r1bqr1k1/3n1pp1/3b1n1p/1Bp5/N2pp3/PP2P1P1/1BQP1P1P/3RNRK1 b - - 0 16",
    "r2qr1k1/1Bpnbpp1/3p3p/pP2nP2/P1b5/4N1P1/2PB3P/R2QK1NR w KQ - 1 20",
)
DEFINITIONS = {card.layer1_measure.criterion for card in (*CARDS.values(), *VARIANTS.values())}


def e3_pressure(found: PositionDiagnosis) -> EvidenceItem:
    return next(i for i in found.evidence if i.target_pressure.target_squares[:1] == ("e3",))


def beats_of(found: PositionDiagnosis, question: str = "왜 불리해?") -> tuple[Beat, ...]:
    return explain_layer(
        BeatRequest(
            tool=CoachTool.EXPLAIN_POSITION,
            fen=found.fen,
            question=question,
            diagnosis=found,
            plan=found.line,
        )
    )


def speaks(beats: Sequence[Beat]) -> list[str]:
    return [beat.speak for beat in beats if beat.board_action is None]


def layer_of(table: Table) -> LayerExplained:
    event = table.seen(LayerExplained)[-1]
    assert isinstance(event, LayerExplained)
    return event


# --- 요청받은 국면: 룩 배터리 -----------------------------------------------------------


@pytest.mark.parametrize("depth", [8, 12])
async def test_the_battery_is_explained_from_cause_to_cost(depth: int) -> None:
    found = await diagnose(BATTERY, depth)
    assert found.explanation_mode is ExplanationMode.CAUSAL_EXPLAINED
    top = found.evidence[0]
    assert top is e3_pressure(found)
    proof = top.target_pressure
    assert proof.metrics["attacker_count"] == 2
    assert {a.square: a.xray for a in proof.attackers if a.square[0] == "e"} == {"e4": False, "e8": True}
    assert [a.square for a in proof.xray_attackers] == ["e8"]
    joins = {(a.square, a.to, a.target) for a in proof.potential_attackers}
    assert ("d6", "f4", "e3") in joins

    assert top.track is GateTrack.ANCHORED and top.anchor_score >= ANCHOR_THRESHOLD
    gap, breach = top.consequence.active_power_gap, top.consequence.breach_forecast
    assert gap is not None and (gap.gap, gap.idle_rooks) == (2, ("a1", "h1"))
    assert breach is not None and breach.flips and breach.trigger is BreachTrigger.REINFORCE
    assert (breach.attackers, breach.defenders) == (2, 2)
    assert (breach.attackers_after, breach.defenders_after) == (3, 2)
    assert {"d3", "e2"} <= {ref.square for ref in breach.exposed}
    assert "e1" in {ref.square for ref in breach.behind}
    denied = top.consequence.escape_denied
    if depth < 12 and denied is None:
        return  # 얕은 깊이에서는 캐슬링이 손해라는 확인이 안 될 수 있고, 그러면 말하지 않는다
    assert denied is not None and denied.cost_cp > 0
    assert (denied.route.shield, denied.route.guard, denied.route.remover) == ("h2", "f3", "g4f3")


@pytest.mark.parametrize("question", ["왜 불리해?", "왜 유리해?"])
async def test_the_battery_is_told_in_four_linked_beats(question: str) -> None:
    beats = beats_of(await diagnose(BATTERY, 12), question)
    roles = [beat.tag.role for beat in beats if isinstance(beat, CausalBeat)]
    assert roles == [BeatRole.DIAGNOSIS, BeatRole.CONSTRAINT, BeatRole.BREACH, BeatRole.ESCAPE]
    cause, constraint, breach, escape = speaks(beats)
    assert "e4·e8 룩이 e3" in cause and "겹쳐" in cause
    assert "a1·h1 룩이 놀고" in constraint and "룩 2개 더" in constraint
    assert "f4" in breach and "3대2" in breach and "노출" in breach
    assert "f3" in escape and "h2" in escape
    board = chess.Board(BATTERY)
    for text in (cause, constraint, breach, escape):
        assert MIN_SPEAK_CHARS <= len(text) <= MAX_SPEAK_CHARS
        assert not lies(board, text)


async def test_the_battery_never_opens_with_a_definition_or_repeats_itself() -> None:
    async with open_table(BATTERY, SessionMode.REVIEW) as table:
        said: list[str] = []
        for text, layer in (("왜 불리해?", Layer.DIAGNOSIS), ("왜?", Layer.MEASURE)):
            await table.say(text)
            assert layer_of(table).current_layer is layer
            said += speaks(table.last_script().beats)
        assert len(said) == len(set(said))
        assert not DEFINITIONS & set(said)
        assert "열린 파일은 폰이 하나도 없는" not in " ".join(said)
        assert "공격 2개" in " ".join(said) and "공격 3개, 수비 2개" in " ".join(said)

        await table.say("왜?")  # 가치 레이어에서는 말뜻을 짚어도 된다
        assert layer_of(table).current_layer is Layer.VALUE
        value = speaks(table.last_script().beats)
        assert DEFINITIONS & set(value) and not set(value) & set(said)


async def test_a_definition_is_told_when_the_word_itself_is_asked() -> None:
    async with open_table(BATTERY, SessionMode.REVIEW) as table:
        await table.say("왜 불리해?")
        await table.say("고립 폰이 뭐야?")
        first = speaks(table.last_script().beats)[0]
        assert first == CARDS[ConceptId.ISOLATED_PAWN].layer1_measure.criterion


@pytest.mark.parametrize(
    ("text", "asked"),
    [
        ("열린 파일이 뭐야?", True),
        ("그게 무슨 뜻이야?", True),
        ("왜 열린 파일이 문제야?", False),
        ("왜 불리해?", False),
    ],
)
def test_only_a_question_about_the_word_asks_its_meaning(text: str, asked: bool) -> None:
    assert asks_meaning(text) is asked


# --- 원인이 확인되지 않은 국면: Fail-Closed ----------------------------------------------


@pytest.mark.parametrize("depth", [8, 12])
@pytest.mark.parametrize("fen", LINE_ONLY)
async def test_a_deep_line_is_shown_without_a_positional_story(fen: str, depth: int) -> None:
    board, found = chess.Board(fen), await diagnose(fen, depth)
    assert found.leader is not None and abs(found.white_cp) >= 120
    # 정적으로는 대등하거나 오히려 반대다
    assert material_lead(board, found.leader) <= 0
    zone = king_zone(board, found.leader is not Side.WHITE)
    assert zone is None or not zone.overlaps

    assert found.explanation_mode is ExplanationMode.DYNAMIC_LINE_ONLY
    assert found.evidence == ()
    beats = beats_of(found)
    lines = speaks(beats)
    assert tuple(lines[1:3]) == LINE_ONLY_LINES
    assert not any(isinstance(beat, CausalBeat) for beat in beats)
    shown = [beat for beat in beats if isinstance(beat.board_action, MoveAction)]
    assert 3 <= len(shown) <= 4
    # 판의 구조를 까닭으로 드는 말이 하나도 없다
    for word in ("파일", "폰 구조", "고립", "겹폰", "겹쳐", "활동", "놀고", "약점", "겨누", "중앙", "공간"):
        assert word not in " ".join(lines), word


@pytest.mark.parametrize("fen", LINE_ONLY)
async def test_line_only_positions_reach_the_demo_and_stay_honest(fen: str) -> None:
    async with open_table(fen, SessionMode.REVIEW) as table:
        await table.say("왜 불리해?")
        event = layer_of(table)
        assert (event.current_layer, event.active_concept_id) == (Layer.CONSEQUENCE, None)
        assert table.session.exploring_depth == 1
        await table.say("다른 이유는 없어?")
        assert speaks(table.last_script().beats) == ["수순 말고 따로 짚을 만한 구조적인 이유는 없어요."]
        await table.say("알겠어")
        assert table.session.fen == fen
        table.assert_in_sync()


# --- 관문을 지난 근거는 모두 손익이 있다 ---------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
async def test_every_told_reason_has_a_cost_and_no_beat_repeats(seed: int) -> None:
    explained = 0
    for board in random_boards(700 + seed, 14):
        if board.is_game_over():
            continue
        found = await diagnose(board.fen(), 6)
        if found.explanation_mode is not ExplanationMode.CAUSAL_EXPLAINED:
            assert found.evidence == () or found.explanation_mode is ExplanationMode.BALANCED
            continue
        explained += 1
        for item in found.evidence:
            if item.track is GateTrack.ANCHORED and item.factor.engine_cp is None:
                assert item.anchor_score >= ANCHOR_THRESHOLD, (board.fen(), item.factor)
            if abs(found.white_cp) >= 120 and item.concept_id is not ConceptId.MATERIAL:
                known = item.consequence.is_concrete or item.track is GateTrack.STRUCTURE
                assert known, (board.fen(), item.factor)
        beats = beats_of(found)
        lines = speaks(beats)
        tags = [beat.tag for beat in beats if isinstance(beat, CausalBeat)]
        assert 2 <= len(lines) <= 4 and len(lines) == len(set(lines)), (board.fen(), lines)
        assert len(tags) == len(set(tags)) and not DEFINITIONS & set(lines)
        assert not [lie for text in lines for lie in lies(board, text)]
    assert explained >= 8


def test_beats_with_the_same_tag_or_words_are_dropped() -> None:
    found = [Beat(speak="같은 문장은 한 번만 말해요."), Beat(speak="같은 문장은 한 번만 말해요.")]
    assert len(unique_beats(found)) == 1
    move = MoveAction(uci="e2e4")
    moving = [Beat(speak="이 수를 두 번 보여 줄게요.", board_action=move) for _ in range(2)]
    assert len(unique_beats(moving)) == 2


# --- 계산 하나하나 -------------------------------------------------------------------


def test_xray_fire_matches_an_independent_count() -> None:
    stacked = 0
    for board in random_boards(31, 80):
        for color in chess.COLORS:
            for square in chess.SQUARES:
                found = fire_on(board, square, color)
                assert set(found) == set(fire(board, color, square)), (board.fen(), square)
                assert len(found) == len(set(found))
                stacked += len(xray_attackers(board, square, color))
    assert stacked > 100


def test_xray_stops_at_pieces_that_do_not_shoot_that_way() -> None:
    rooks = chess.Board("4r1k1/8/8/8/4r3/4B3/8/4K3 w - - 0 1")
    assert xray_attackers(rooks, chess.E3, chess.BLACK) == [chess.E8]
    knight = chess.Board("4r1k1/8/8/8/4n3/4B3/8/4K3 w - - 0 1")
    assert fire_on(knight, chess.E3, chess.BLACK) == []
    diagonal = chess.Board("6k1/1q6/2b5/8/8/8/6P1/6K1 w - - 0 1")
    assert fire_on(diagonal, chess.G2, chess.BLACK) == [chess.C6, chess.B7]


def test_joining_pieces_land_safely_and_add_fire() -> None:
    board = chess.Board(BATTERY)
    found = {(p.square, p.to) for p in potential_attackers(board, chess.E3, chess.BLACK)}
    assert ("d6", "f4") in found
    for square, to in found:
        after = board.copy()
        after.turn = chess.BLACK
        after.push(chess.Move.from_uci(square + to))
        assert len(fire(after, chess.BLACK, chess.E3)) > len(fire(board, chess.BLACK, chess.E3))


def test_castling_away_is_denied_only_when_the_shield_falls() -> None:
    route = escape_route(chess.Board(BATTERY), chess.WHITE)
    assert route is not None
    assert (route.wing, route.shield, route.guard) == (CastlingSide.SHORT, "h2", "f3")
    assert {"d6", "c7"} <= set(route.attackers)
    safe = chess.Board(BATTERY)
    safe.remove_piece_at(chess.G4)  # f3 나이트를 잡을 비숍이 없으면 h2가 버틴다
    assert escape_route(safe, chess.WHITE) is None
    gone = chess.Board(BATTERY.replace(" KQ ", " - "))
    assert escape_route(gone, chess.WHITE) is None


def test_the_power_gap_needs_a_king_left_in_the_middle() -> None:
    gap = power_gap(chess.Board(BATTERY), chess.BLACK)
    assert gap is not None and gap.active_rooks == ("e4", "e8")
    assert power_gap(chess.Board(BATTERY), chess.WHITE) is None
    castled = chess.Board(BATTERY)
    castled.push_uci("e1g1")
    assert power_gap(castled, chess.BLACK) is None


def test_a_target_that_holds_has_no_breach() -> None:
    board = chess.Board("4r1k1/8/8/8/8/4B3/3P1P2/6K1 w - - 0 1")
    for factor in position_factors(board):
        if factor.favors is Side.BLACK:
            found = breach_forecast(board, prove(board, factor), chess.BLACK)
            assert found is None or found.trigger is not BreachTrigger.NOW


@pytest.mark.parametrize(
    ("fen", "pawn", "wins"),
    [
        ("8/8/8/P7/8/8/8/K6k w - - 0 1", chess.A5, True),
        ("8/8/2k5/P7/8/8/8/K7 w - - 0 1", chess.A5, False),  # 킹이 따라잡는다
        ("8/8/8/P7/8/7n/8/K6k w - - 0 1", chess.A5, False),  # 나이트가 막으러 올 수 있다
        ("8/p7/8/P7/8/8/8/K6k w - - 0 1", chess.A5, False),  # 통과 폰이 아니다
    ],
)
def test_an_unstoppable_pawn(fen: str, pawn: chess.Square, wins: bool) -> None:
    assert unstoppable(chess.Board(fen), pawn) is wins


async def test_clear_structures_pass_without_a_matching_line() -> None:
    """트랙 B: 큰 기물 차이와 막을 수 없는 통과 폰은 수순에 나타나지 않아도 까닭이다."""
    runner = await diagnose("8/8/8/P7/8/8/8/K6k w - - 0 1", 8)
    paths = {
        i.consequence.material_or_promotion_path.kind
        for i in runner.evidence
        if i.consequence.material_or_promotion_path is not None
    }
    assert runner.explanation_mode is ExplanationMode.CAUSAL_EXPLAINED
    assert paths & {PathKind.UNSTOPPABLE, PathKind.PROMOTION}
    rook_up = await diagnose("r4rk1/ppp2ppp/8/8/8/8/PPP2PPP/R5K1 w - - 0 1", 8)
    top = rook_up.evidence[0]
    assert rook_up.explanation_mode is ExplanationMode.CAUSAL_EXPLAINED
    assert (top.factor.kind, top.track) == (FactorKind.MATERIAL, GateTrack.STRUCTURE)


def test_everything_is_the_same_with_colours_swapped() -> None:
    picker = random.Random(3)
    boards = [chess.Board(BATTERY), *random_boards(picker.randint(0, 999), 40)]

    def turned(name: str) -> str:
        return chess.square_name(chess.square_mirror(chess.parse_square(name)))

    for board in boards:
        mirror = board.mirror()
        for by in chess.COLORS:
            first, second = power_gap(board, by), power_gap(mirror, not by)
            assert (first is None) == (second is None)
            if first is not None and second is not None:
                assert {turned(s) for s in first.idle_rooks} == set(second.idle_rooks)
            here, there = escape_route(board, by), escape_route(mirror, not by)
            assert (here is None) == (there is None), board.fen()
            if here is not None and there is not None:
                assert here.shield == turned(there.shield)
            for square in chess.SquareSet(board.occupied_co[not by]):
                joins = {(p.square, p.to) for p in potential_attackers(board, square, by)}
                other = potential_attackers(mirror, chess.square_mirror(square), not by)
                assert joins == {(turned(p.square), turned(p.to)) for p in other}


def test_an_entry_is_denied_only_where_the_runner_is_taken() -> None:
    board = chess.Board("3r2k1/8/8/8/8/2N5/8/6K1 w - - 0 1")
    denied = entry_denied(board, ("d5", "e4"), chess.BLACK)
    assert denied is not None
    assert (denied.runner.square, denied.square, denied.guard.square) == ("c3", "d5", "d8")
    assert entry_denied(board, ("e4",), chess.BLACK) is None


def test_unfinished_development_is_counted_as_missing_pieces() -> None:
    # 백은 나이트와 비숍을 다 꺼냈고 흑은 하나도 꺼내지 않았다. 기물 수는 같다.
    board = chess.Board("rnbqkbnr/pppppppp/8/8/2BPPB2/2N2N2/PPP2PPP/R2Q1RK1 b kq - 0 1")
    gap = development_gap(board, chess.WHITE)
    assert gap is not None and gap.gap == 4 and gap.side is Side.WHITE
    assert set(gap.idle_minors) == {"b8", "c8", "f8", "g8"}
    assert development_gap(board, chess.BLACK) is None
    # 기물 하나를 내주고 앞선 전개는 '기물을 더 쓴다'고 말하지 않는다.
    board.remove_piece_at(chess.C4)
    assert development_gap(board, chess.WHITE) is None


def test_the_checker_sees_a_line_opened_by_the_recapture() -> None:
    board = chess.Board("1k2qr2/2p1b2p/2P2pp1/5n2/Pr1R4/1P1Qp1PB/5P1P/1R5K w - - 0 31")
    # Qc3 뒤 Rxb4 Bxb4 Qxb4가 되면 e7 비숍이 사라져 f8까지 길이 열린다.
    assert lies(board, "b4가 뚫리면 b8 킹과 f8 룩이 바로 공격받아요.") == []
    assert lies(board, "b4가 뚫리면 b8 킹과 e8 퀸이 바로 공격받아요.") != []


async def test_a_king_without_castling_rights_is_told_as_such() -> None:
    fen = "r2qr1k1/ppp2ppp/2nb1n2/3p1b2/3P4/2P1BN2/PP2BPPP/RN1QK2R w {} - 0 9"
    for rights, lost in (("-", Side.WHITE), ("KQ", None)):
        found = await diagnose(fen.format(rights), 12)
        items = (*found.evidence, *found.counters, *found.observations)
        kings = [i for i in items if i.factor.kind is FactorKind.KING_CENTER]
        assert all(i.consequence.castling_lost is lost for i in kings)
        assert kings or lost is None
