"""형세 설명의 3레이어(측정 → 가치 → 결과) 테스트.

LLM 서버 없이 실행한다. 엔진이 필요한 테스트는 실제 Stockfish를 쓰므로, 얕은 깊이에서도
흔들리지 않는 국면을 골라 점수 대신 분류, 근거, 판의 상태를 확인한다.
"""

from __future__ import annotations

import asyncio
import json
import random

import chess
import httpx
import pytest
from coach_table import Table, as_slots, ask, open_table

from app.analyzer.evidence import (
    ConceptCategory,
    ConceptId,
    DemoMode,
    DiagnosisKind,
    EvidenceExtractor,
    EvidenceItem,
    PositionDiagnosis,
    measure,
    static_evidence,
)
from app.analyzer.fact_extractor import FactExtractor, describe_position
from app.analyzer.position_factors import (
    Factor,
    FactorKind,
    center_control,
    position_factors,
)
from app.analyzer.proof import LedColor, LedRole
from app.analyzer.severity import Severity, leader_of, severity_of, symbol_of
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.beat_generator import BeatGenerator
from app.coach.concept_cards import CARDS, find_concept
from app.coach.grounding import unfaithful
from app.coach.korean import josa
from app.coach.layers import CLOSING_LINE, explain_layer
from app.coach.llm_client import FallbackRuleCoach, LlmClient, LlmConfig
from app.coach.router import Router
from app.coach.schemas import (
    MAX_SPEAK_CHARS,
    MIN_SPEAK_CHARS,
    BeatRequest,
    CoachTool,
    DiagnosisReady,
    Layer,
    LayeredHighlight,
    LayerExplained,
    RouterDecision,
    RouterInput,
    ScriptSource,
    SessionMode,
)
from app.core.schemas import AnalysisFactBundle, BeatStarted, MoveAction, PieceKind, Side

DEPTH = 10

# 백 킹이 열린 e파일에 있고, e8 룩과의 사이를 자기 비숍 e2가 막고 있다.
BLOCKED_FILE = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1"
UNBLOCKED_FILE = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP3PPP/R1B1K2R w - - 0 1"
# 프렌치 구조. 흑은 중앙이 좁고 d7 비숍이 자기 폰에 막혀 있다.
SPACE = "r2q1rk1/pp1bbppp/2n1p3/2npP3/5P2/2N1BN2/PPPQB1PP/R4RK1 w - - 0 12"
BALANCED = "r2q1rk1/ppp2ppp/2nb1n2/3p4/3P4/2NB1N2/PPP2PPP/R2Q1RK1 w - - 0 1"
# 백은 d5의 퀸을 그냥 잡을 수 있다. 백의 a파일 겹폰은 이 형세와 상관없다.
HANGING_QUEEN = "4k3/ppp2ppp/8/3q4/8/P1N5/P1P2PPP/4K3 w - - 0 1"
BACK_RANK = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
# 백이 Nxc7+로 이어지는 수순으로 룩을 얻는다. 그만한 이득을 설명할 이름 있는 타깃은 판에 없다.
LINE_ONLY = "r1b1kbnr/2pp1ppp/p2q4/np1N3Q/4Pp2/1B6/PPPP2PP/R1B1K1NR w KQkq - 0 9"
CHECKMATED = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"


async def diagnose(fen: str) -> PositionDiagnosis:
    async with StockfishEngine() as engine:
        best = (await engine.analyze_position(fen, 1, depth=DEPTH)).lines[0].move
        facts = await FactExtractor(engine).extract(fen, best, depth=DEPTH)
        assert isinstance(facts, AnalysisFactBundle)
        return await EvidenceExtractor(engine, depth=DEPTH).diagnose(facts)


def king_file(fen: str) -> Factor:
    return next(f for f in position_factors(chess.Board(fen)) if f.kind is FactorKind.KING_FILE)


def lit(item: EvidenceItem) -> dict[LedRole, tuple[str, ...]]:
    return {group.role: group.squares for group in item.layer1_evidence.led_groups}


# --- 확정 기준 -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cp", "severity", "white_symbol"),
    [
        (0, Severity.EQUAL, "="),
        (39, Severity.EQUAL, "="),
        (40, Severity.SLIGHT, "+="),
        (119, Severity.SLIGHT, "+="),
        (120, Severity.CLEAR, "±"),
        (249, Severity.CLEAR, "±"),
        (250, Severity.WINNING, "+-"),
        (900, Severity.WINNING, "+-"),
    ],
)
def test_severity_thresholds(cp: int, severity: Severity, white_symbol: str) -> None:
    assert severity_of(cp) is severity_of(-cp) is severity
    assert symbol_of(cp) == white_symbol
    equal = severity is Severity.EQUAL
    assert leader_of(cp) is (None if equal else Side.WHITE)
    assert leader_of(-cp) is (None if equal else Side.BLACK)


def test_a_forced_mate_is_winning_for_the_mating_side() -> None:
    assert severity_of(0, 3) is severity_of(0, -3) is Severity.WINNING
    assert (leader_of(0, 3), leader_of(0, -3)) == (Side.WHITE, Side.BLACK)
    assert symbol_of(0, 3) == "+-"


def test_a_blocker_on_the_king_file_is_told_apart_from_a_direct_threat() -> None:
    blocked = describe_position(chess.Board(BLOCKED_FILE)).white
    opened = describe_position(chess.Board(UNBLOCKED_FILE)).white
    # 기존 필드는 막힌 파일을 구분하지 않는다. 새 필드가 막는 기물의 칸과 이름을 함께 남긴다.
    old = [p.square for p in blocked.enemy_heavy_pieces_on_those_files]
    assert old == [p.square for p in opened.enemy_heavy_pieces_on_those_files] == ["e8"]

    (line,) = [entry for entry in blocked.king_file_lines if entry.file == "e"]
    assert not line.immediate
    assert [(b.square, b.kind) for b in line.blockers] == [("e2", PieceKind.BISHOP)]
    (line,) = [entry for entry in opened.king_file_lines if entry.file == "e"]
    assert line.immediate and not line.blockers

    assert king_file(BLOCKED_FILE).weight_cp < king_file(UNBLOCKED_FILE).weight_cp


def test_blocked_and_open_files_are_different_concepts_with_different_leds() -> None:
    blocked = static_evidence(chess.Board(BLOCKED_FILE), ConceptId.BLOCKED_OPEN_FILE)
    opened = static_evidence(chess.Board(UNBLOCKED_FILE), ConceptId.OPEN_FILE)
    assert blocked is not None and opened is not None
    assert static_evidence(chess.Board(UNBLOCKED_FILE), ConceptId.BLOCKED_OPEN_FILE) is None
    colors = {g.role: g.color for g in blocked.layer1_evidence.led_groups}
    assert colors[LedRole.BLOCKER] is LedColor.YELLOW
    assert colors[LedRole.TARGET] is LedColor.RED
    assert colors[LedRole.ATTACKER] is LedColor.ORANGE
    assert lit(blocked)[LedRole.BLOCKER] == ("e2",)
    assert lit(blocked)[LedRole.ATTACKER] == ("e8",)
    assert lit(blocked)[LedRole.TARGET] == ("e1",)
    assert LedRole.BLOCKER not in lit(opened)
    metrics = blocked.layer1_evidence.metrics
    board = chess.Board(BLOCKED_FILE)
    assert metrics["blocker_attackers"] == len(board.attackers(chess.BLACK, chess.E2))
    assert metrics["blocker_defenders"] == len(board.attackers(chess.WHITE, chess.E2))


# --- 진단과 근거 ----------------------------------------------------------------


async def test_an_even_position_gets_no_made_up_reasons() -> None:
    found = await diagnose(BALANCED)
    assert (found.kind, found.severity, found.leader) == (DiagnosisKind.EQUAL, Severity.EQUAL, None)
    assert found.evidence == ()
    beats = explain_layer(
        BeatRequest(tool=CoachTool.EXPLAIN_POSITION, fen=BALANCED, diagnosis=found)
    )
    assert "비슷" in beats[0].speak
    assert all(beat.highlight is None and beat.board_action is None for beat in beats)


async def test_evidence_carries_data_for_every_layer() -> None:
    found = await diagnose(BLOCKED_FILE)
    assert (found.kind, found.severity) == (DiagnosisKind.EVIDENCE, Severity.CLEAR)
    assert (found.leader, found.symbol) == (Side.BLACK, "∓")
    item = found.find(ConceptId.BLOCKED_OPEN_FILE)
    assert item is not None
    assert (item.side, item.favors) == (Side.WHITE, Side.BLACK)
    assert item.category is ConceptCategory.POSITIONAL
    plan = item.layer3_plan
    assert plan is not None
    assert plan.demo is DemoMode.BLOCKER_REMOVAL and plan.side is Side.BLACK
    assert plan.assumes_pass  # 지금은 백의 차례라, 백이 한 수 쉰 국면에서 위협을 본다
    assert 2 <= len(plan.demo_moves_uci) <= 4
    board = chess.Board(plan.start_fen)
    for uci in plan.demo_moves_uci:
        assert chess.Move.from_uci(uci) in board.legal_moves
        board.push_uci(uci)
    assert plan.plan_aligned
    scores = [entry.priority_score for entry in found.evidence]
    assert scores == sorted(scores, reverse=True)


async def test_central_space_counts_squares_that_the_board_confirms() -> None:
    found = await diagnose(SPACE)
    item = found.find(ConceptId.CENTRAL_SPACE)
    assert item is not None and item.favors is Side.WHITE
    metrics, leds = item.layer1_evidence.metrics, lit(item)
    held = {chess.square_name(s) for s in center_control(chess.Board(SPACE), chess.WHITE)}
    assert metrics["white_center_ctrl"] == len(held) > metrics["black_center_ctrl"]
    # 빨강은 상대 진영에서 누르는 칸, 초록은 나머지 지배하는 칸이다
    assert set(leds[LedRole.TARGET]) | set(leds.get(LedRole.CONTROL, ())) <= held
    assert all(square[1] in "56" for square in leds[LedRole.TARGET])
    assert item in found.evidence


async def test_big_tactics_outrank_small_pawn_weaknesses() -> None:
    found = await diagnose(HANGING_QUEEN)
    assert (found.severity, found.leader) == (Severity.WINNING, Side.WHITE)
    top = found.evidence[0]
    assert top.concept_id is ConceptId.HANGING_PIECE
    assert [p.square for p in top.factor.pieces] == ["d5"]
    minor = (ConceptId.DOUBLED_PAWN, ConceptId.ISOLATED_PAWN)
    small = [i for i in (*found.evidence, *found.counters, *found.observations)
             if i.concept_id in minor]
    assert small, "비교할 작은 약점이 판에 있어야 한다"
    assert all(item.priority_score * 10 < top.priority_score for item in small)

    found = await diagnose(BACK_RANK)
    assert found.evidence[0].concept_id is ConceptId.BACK_RANK
    assert found.evidence[0].side is Side.BLACK
    plan = found.evidence[0].layer3_plan
    assert plan is not None and plan.mates and plan.demo_moves_uci == ("d1d8",)


def test_factors_do_not_depend_on_color() -> None:
    """색을 뒤집은 국면에서는 편만 바뀌고 같은 근거가 같은 순서로 나와야 한다."""

    def summary(board: chess.Board, flip: bool) -> list[tuple[object, ...]]:
        def place(square: str) -> str:
            index = chess.parse_square(square)
            return chess.square_name(chess.square_mirror(index) if flip else index)

        return sorted(
            (
                f.kind,
                (f.side is Side.WHITE) is not flip,
                f.weight_cp,
                f.amount,
                tuple(place(p.square) for p in f.pieces),
                tuple(sorted(place(p.square) for p in f.others)),
            )
            for f in position_factors(board)
        )

    picker = random.Random(7)
    for _ in range(60):
        board = random_board(picker)
        assert summary(board, False) == summary(board.mirror(), True), board.fen()


def random_board(picker: random.Random) -> chess.Board:
    board = chess.Board()
    for _ in range(picker.randint(6, 80)):
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(picker.choice(moves))
    return board


# --- 개념 카드 -----------------------------------------------------------------


def test_cards_follow_the_three_layer_schema() -> None:
    assert set(CARDS) == set(ConceptId) and 20 <= len(CARDS) <= 27
    for concept, card in CARDS.items():
        assert card.id is concept and card.name_ko
        assert card.layer1_measure.metrics and card.layer1_measure.leds
        assert card.layer3_consequence.demo in DemoMode
        spoken = (
            card.layer1_measure.criterion,
            card.layer2_value.mechanism,
            card.layer2_value.principle,
            card.layer2_value.misconception,
            card.layer3_consequence.template,
        )
        for text in spoken:
            assert MIN_SPEAK_CHARS <= len(text) <= MAX_SPEAK_CHARS, (concept, text)
        found = find_concept(f"{josa(card.name_ko, '이/가')} 뭐야?")
        assert found is not None and found[0] is concept, card.name_ko


def test_every_layer_speaks_in_short_sentences_about_real_pieces() -> None:
    """무작위 국면에서 나온 근거를 모두 말해 보고, 빈칸이나 없는 기물이 없는지 확인한다."""
    names = {"킹": chess.KING, "퀸": chess.QUEEN, "룩": chess.ROOK, "비숍": chess.BISHOP,
             "나이트": chess.KNIGHT, "폰": chess.PAWN}  # fmt: skip
    picker, heard = random.Random(11), set()
    for _ in range(80):
        board = random_board(picker)
        for concept in ConceptId:
            item = static_evidence(board, concept)
            heard |= {concept} if item is not None else set()
            for layer in (Layer.MEASURE, Layer.VALUE):
                for challenge in (False, True):
                    request = BeatRequest(
                        tool=CoachTool.EXPLAIN_LAYER,
                        fen=board.fen(),
                        layer=layer,
                        concept=concept,
                        evidence=item,
                        challenge=challenge,
                    )
                    for beat in explain_layer(request):
                        assert MIN_SPEAK_CHARS <= len(beat.speak) <= MAX_SPEAK_CHARS, beat.speak
                        assert "{" not in beat.speak and "None" not in beat.speak
                        words = beat.speak.split()
                        for square, word in zip(words, words[1:], strict=False):
                            if square not in chess.SQUARE_NAMES:
                                continue
                            kinds = [k for name, k in names.items() if word.startswith(name)]
                            if kinds:
                                at = board.piece_type_at(chess.parse_square(square))
                                assert at == kinds[0], (beat.speak, board.fen())
    assert len(heard) >= 12  # 무작위 국면만으로도 절반은 나와야 의미 있는 검사다


def test_leds_match_the_factor_they_explain() -> None:
    picker = random.Random(13)
    for _ in range(60):
        board = random_board(picker)
        for factor in position_factors(board):
            groups = measure(board, factor).led_groups
            assert all(group.squares for group in groups)
            shown = [square for group in groups for square in group.squares]
            assert len(shown) == len(set(shown)), "한 칸은 한 가지 색으로만 켤 수 있다"


# --- 라우팅 --------------------------------------------------------------------


def follow_up(text: str, layer: Layer, concept: ConceptId | None) -> RouterInput:
    request = ask(text, fen=BLOCKED_FILE)
    return request.model_copy(update={"context_layer": layer, "context_concept": concept})


async def route(request: RouterInput) -> RouterDecision:
    return await Router(None).route(request)


@pytest.mark.parametrize(
    ("text", "layer", "concept"),
    [
        ("왜 불리해?", Layer.DIAGNOSIS, None),
        ("지금 형세 어때?", Layer.DIAGNOSIS, None),
        ("이게 왜 불리한 형세인데?", Layer.DIAGNOSIS, None),
        ("흑이 왜 넓다는 거야?", Layer.MEASURE, ConceptId.CENTRAL_SPACE),
        ("왜 공간이 넓다는 거야?", Layer.MEASURE, ConceptId.CENTRAL_SPACE),
        ("열린 파일이 뭐야?", Layer.MEASURE, ConceptId.OPEN_FILE),
        ("공간 넓으면 왜 좋은데?", Layer.VALUE, ConceptId.CENTRAL_SPACE),
        ("캐슬링은 왜 해야 해?", Layer.VALUE, ConceptId.UNCASTLED_KING),
        ("나이트가 막고 있으니까 괜찮은 거 아니야?", Layer.VALUE, ConceptId.BLOCKED_OPEN_FILE),
        (
            "파일이 열려있어도 다른 기물들이 막고 있으니까 괜찮은거 아니야?",
            Layer.VALUE,
            ConceptId.BLOCKED_OPEN_FILE,
        ),
        ("그래서 당장 뭐가 문제야?", Layer.CONSEQUENCE, None),
        ("상대가 어떻게 공격하는데?", Layer.CONSEQUENCE, None),
    ],
)
async def test_first_questions_reach_their_layer(
    text: str, layer: Layer, concept: ConceptId | None
) -> None:
    decision = await route(ask(text, fen=BLOCKED_FILE))
    assert (decision.layer, decision.concept_id) == (layer, concept)


async def test_a_question_about_one_piece_is_a_measurement() -> None:
    decision = await route(ask("내 비숍이 왜 못 움직여?", fen=BLOCKED_FILE))
    assert (decision.layer, decision.piece) == (Layer.MEASURE, PieceKind.BISHOP)


@pytest.mark.parametrize("text", ["왜?", "왜 그런데?", "더 자세히", "좀 더 자세히 설명해줘", "이해가 안 돼"])
async def test_a_bare_why_goes_one_layer_down(text: str) -> None:
    concept = ConceptId.CENTRAL_SPACE
    for layer in (Layer.DIAGNOSIS, Layer.MEASURE, Layer.VALUE):
        decision = await route(follow_up(text, layer, concept))
        assert (decision.layer, decision.concept_id) == (layer + 1, concept)
        assert not decision.more
    decision = await route(follow_up(text, Layer.CONSEQUENCE, concept))
    assert decision.layer is Layer.CONSEQUENCE and decision.more


async def test_moves_and_self_talk_are_not_taken_for_layer_questions() -> None:
    for text in ("나이트 e5 두면 어때?", "여기 캐슬링해도 돼?"):
        decision = await route(follow_up(text, Layer.VALUE, ConceptId.CENTRAL_SPACE))
        assert decision.tool is CoachTool.WHAT_IF_MOVE, text
    decision = await route(follow_up("그럼 어떻게 막아?", Layer.CONSEQUENCE, None))
    assert decision.tool is CoachTool.SUGGEST_BEST
    for text in ("아 불리하네", "아 비숍이 왜 못 움직여", "캐슬링이 문제네", "왜?"):
        decision = await route(ask(text, mode=SessionMode.PLAY, fen=BLOCKED_FILE))
        assert decision.tool is CoachTool.IGNORE, text


# --- 연속 드릴다운 ----------------------------------------------------------------


def layer_of(table: Table) -> LayerExplained:
    event = table.seen(LayerExplained)[-1]
    assert isinstance(event, LayerExplained)
    return event


async def test_drill_down_from_diagnosis_to_demo_and_back() -> None:
    async with open_table(BLOCKED_FILE, SessionMode.REVIEW) as table:
        start = table.session.board.placement()

        await table.say("왜 불리해?")
        event = layer_of(table)
        assert event.current_layer is Layer.DIAGNOSIS
        # 엔진 판에 따라 점수가 2.5폰을 넘기도 한다(Stockfish 16은 1.9, 19는 3.0 안팎)
        assert event.severity in (Severity.CLEAR, Severity.WINNING)
        assert 3 <= len(table.last_script().beats) <= 4  # 결론 → 제약 → 돌파 위협 → 도피 차단
        concept = event.active_concept_id
        assert concept is not None and event.active_evidence is not None

        await table.say("왜?")
        assert (layer_of(table).current_layer, layer_of(table).active_concept_id) == (1, concept)
        measured = table.last_script().beats
        assert all(isinstance(beat.highlight, LayeredHighlight) for beat in measured)
        first = measured[0].highlight  # 뒤의 문장은 자기가 말하는 칸을 켠다
        assert isinstance(first, LayeredHighlight)
        assert first.groups == event.active_evidence.layer1_evidence.led_groups
        assert isinstance(table.hardware.highlight, LayeredHighlight)  # LED까지 여러 색으로 간다

        await table.say("왜?")
        assert (layer_of(table).current_layer, layer_of(table).active_concept_id) == (2, concept)
        value = CARDS[concept].layer2_value
        spoken = [beat.speak for beat in table.last_script().beats]
        assert {value.mechanism, value.principle, value.misconception} <= set(spoken)
        assert table.session.exploring_depth == 0  # 여기까지는 기물을 움직이지 않는다

        await table.say("왜?")
        last = layer_of(table)
        assert (last.current_layer, last.active_concept_id) == (3, concept)
        assert last.active_evidence is not None and last.active_evidence.layer3_plan is not None
        moved = [
            beat.board_action.uci
            for beat in table.last_script().beats
            if isinstance(beat.board_action, MoveAction)
        ]
        assert tuple(moved) == last.active_evidence.layer3_plan.demo_moves_uci
        assert table.last_script().beats[-1].speak == CLOSING_LINE
        assert table.session.exploring_depth == 1
        assert table.session.fen != BLOCKED_FILE
        table.assert_in_sync()

        await table.say("알겠어")
        assert table.session.fen == BLOCKED_FILE
        assert table.session.board.placement() == start
        assert table.session.exploring_depth == 0
        table.assert_in_sync()
        assert table.hardware.highlight is None
        assert len(table.seen(DiagnosisReady)) == 1  # 같은 국면은 한 번만 진단한다


async def test_asking_about_the_blocker_answers_from_the_board() -> None:
    async with open_table(BLOCKED_FILE, SessionMode.REVIEW) as table:
        await table.say("왜 불리해?")
        await table.say("나이트가 막고 있으니까 괜찮은 거 아니야?")
        event = layer_of(table)
        assert (event.current_layer, event.active_concept_id) == (2, ConceptId.BLOCKED_OPEN_FILE)
        spoken = " ".join(beat.speak for beat in table.last_script().beats)
        assert "e2 비숍" in spoken  # 사용자가 말한 나이트가 아니라 실제로 막는 기물을 말한다
        assert CARDS[ConceptId.BLOCKED_OPEN_FILE].layer2_value.misconception in spoken


async def test_going_back_up_a_layer_first_undoes_the_demo() -> None:
    async with open_table(BLOCKED_FILE, SessionMode.REVIEW) as table:
        await table.say("왜 불리해?")
        await table.say("그래서 당장 뭐가 문제야?")
        demo = table.session.fen
        assert demo != BLOCKED_FILE

        await table.say("더 자세히")  # 가장 깊은 레이어에서는 수순을 더 이어 간다
        assert table.session.fen not in (demo, BLOCKED_FILE)
        assert table.session.explanation is not None
        table.assert_in_sync()

        await table.say("그게 왜 중요해?")  # LED와 수치는 시연하기 전 국면의 것이다
        assert table.session.fen == BLOCKED_FILE
        assert layer_of(table).current_layer is Layer.VALUE
        table.assert_in_sync()


async def test_other_reasons_become_the_next_topic() -> None:
    async with open_table(SPACE, SessionMode.REVIEW) as table:
        await table.say("왜 불리해?")
        found = table.session.diagnosis
        assert found is not None
        told = table.session.explanation.told if table.session.explanation else 0
        assert 1 <= told < len(found.evidence)
        await table.say("다른 이유는?")
        assert layer_of(table).active_concept_id is found.evidence[told].concept_id
        await table.say("왜?")
        assert layer_of(table).current_layer is Layer.MEASURE
        assert layer_of(table).active_concept_id is found.evidence[told].concept_id


async def test_line_only_positions_go_straight_to_the_demo() -> None:
    """정적 약점이 없는 국면은 개념을 붙이지 않고 바로 수순을 보여 준다."""
    async with open_table(LINE_ONLY, SessionMode.REVIEW) as table:
        await table.say("왜 불리해?")
        event = layer_of(table)
        assert event.diagnosis_kind is DiagnosisKind.DYNAMIC_LINE_ONLY
        assert (event.current_layer, event.active_concept_id) == (Layer.CONSEQUENCE, None)
        assert any(isinstance(b.board_action, MoveAction) for b in table.last_script().beats)
        assert table.session.exploring_depth == 1
        await table.say("알겠어")
        assert table.session.fen == LINE_ONLY
        table.assert_in_sync()


async def test_the_question_chain_about_space() -> None:
    """왜 불리해? → 왜 공간이 넓다는 거야? → 넓으면 왜 좋은데? → 당장 뭐가 문제야?"""
    async with open_table(SPACE, SessionMode.REVIEW) as table:
        for layer, text in enumerate(
            ("왜 불리해?", "왜 공간이 넓다는 거야?", "넓으면 왜 좋은데?", "당장 뭐가 문제야?")
        ):
            await table.say(text)
            assert layer_of(table).current_layer == layer
            if layer:
                assert layer_of(table).active_concept_id is ConceptId.CENTRAL_SPACE
        assert table.session.exploring_depth == 1
        await table.say("알겠어")
        assert table.session.fen == SPACE
        table.assert_in_sync()


async def test_evidence_leds_stay_on_until_the_board_changes() -> None:
    async with open_table(SPACE, SessionMode.REVIEW) as table:
        await table.say("흑이 왜 좁다는 거야?")
        shown = table.hardware.highlight
        assert isinstance(shown, LayeredHighlight)
        assert {group.color for group in shown.groups} >= {LedColor.RED, LedColor.BLUE}
        await table.move("f3", "g5")
        await asyncio.sleep(0.05)
        assert table.hardware.highlight is None


async def test_play_mode_explains_without_touching_the_pieces() -> None:
    async with open_table(BLOCKED_FILE, SessionMode.PLAY) as table:
        for text in ("왜 불리해?", "그래서 당장 뭐가 문제야?"):
            await table.say(text)
            assert all(beat.board_action is None for beat in table.last_script().beats)
        assert layer_of(table).current_layer is Layer.CONSEQUENCE
        assert (table.session.fen, table.session.exploring_depth) == (BLOCKED_FILE, 0)


async def test_concepts_can_be_asked_after_the_game_is_over() -> None:
    async with open_table(CHECKMATED, SessionMode.REVIEW) as table:
        await table.say("열린 파일이 뭐야?")
        spoken = [beat.speak for beat in table.last_script().beats]
        assert spoken[0] == CARDS[ConceptId.OPEN_FILE].layer1_measure.criterion


async def test_a_hint_after_the_threat_is_about_the_position_before_it() -> None:
    async with open_table(BLOCKED_FILE, SessionMode.REVIEW) as table:
        await table.say("왜 불리해?")
        await table.say("상대가 어떻게 공격하는데?")
        started = len(table.seen(BeatStarted))
        await table.say("그럼 어떻게 막아?")
        first = next(
            event.beat.board_action
            for event in table.seen(BeatStarted)[started:]
            if isinstance(event.beat.board_action, MoveAction)
        )
        assert chess.Move.from_uci(first.uci) in chess.Board(BLOCKED_FILE).legal_moves
        table.assert_in_sync()


# --- LLM 제한 -------------------------------------------------------------------


def space_request(layer: Layer) -> BeatRequest:
    board = chess.Board(SPACE)
    return BeatRequest(
        tool=CoachTool.EXPLAIN_LAYER,
        question="공간 넓으면 왜 좋은데?",
        fen=SPACE,
        layer=layer,
        concept=ConceptId.CENTRAL_SPACE,
        evidence=static_evidence(board, ConceptId.CENTRAL_SPACE),
    )


def replying(speaks: list[str], prompts: list[str]) -> LlmClient:
    def answer(request: httpx.Request) -> httpx.Response:
        prompts.append(json.loads(request.content)["messages"][1]["content"])
        content = as_slots(speaks)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return LlmClient(LlmConfig(rewrite=True), transport=httpx.MockTransport(answer))


async def test_llm_sees_only_the_asked_layer() -> None:
    card = CARDS[ConceptId.CENTRAL_SPACE]
    prompts: list[str] = []
    for layer in (Layer.MEASURE, Layer.VALUE):
        await BeatGenerator(replying(["-"], prompts)).generate(space_request(layer))
    measured, valued = prompts[0], prompts[-1]
    assert "center_ctrl" in measured and card.layer2_value.mechanism not in measured
    assert card.layer2_value.mechanism in valued and "center_ctrl" not in valued
    for text in (measured, valued):
        assert card.layer3_consequence.template not in text


async def test_llm_sentences_that_leave_the_facts_fall_back_one_by_one() -> None:
    request = space_request(Layer.VALUE)
    draft = FallbackRuleCoach().script(request)
    good = draft.beats[2].speak.replace("돌아가야 해요", "돌아가게 돼요")
    assert good != draft.beats[2].speak
    speaks = [
        "가운데 h7 룩은 어느 쪽이든 한두 수면 닿아요.",  # 판에 없는 기물과 칸
        "흑은 곧 체크메이트를 당하게 되는 상황이에요.",  # 초안에 없는 주장
        good,
        *(beat.speak for beat in draft.beats[3:]),
    ]
    script = await BeatGenerator(replying(speaks, [])).generate(request)
    assert [beat.speak for beat in script.beats] == [
        *(beat.speak for beat in draft.beats[:2]),
        good,
        *(beat.speak for beat in draft.beats[3:]),
    ]
    assert script.source is ScriptSource.LLM
    assert [beat.highlight for beat in script.beats] == [beat.highlight for beat in draft.beats]


@pytest.mark.parametrize(
    ("text", "draft", "accepted"),
    [
        ("그 줄은 지금 폰에 막혔지만 곧 힘이 커져요.", "지금 폰에 막혀 있어도 곧 힘이 커져요.", True),
        ("지금은 e2 비숍이 막고 있어서 괜찮아요.", "지금은 e2 비숍이 막아서 괜찮아요.", True),
        ("지금은 e2 비숍이 막혀 있어서 괜찮아요.", "지금은 e2 비숍이 막아서 괜찮아요.", False),
        # 실제 모델이 냈던 문장: '조금'이 빠져 진단이 세지고, 말투와 문법이 어긋났다
        ("현재 흑이 불리한 형세예요.", "지금은 흑이 조금 불리한 형세예요.", False),
        (
            "넓은 공간이 기물을 필요한 곳에 빨리 보내는 것을 좋습니다.",
            "공간이 넓으면 기물을 필요한 곳에 빨리 보내요.",
            False,
        ),
    ],
)
def test_rewording_must_keep_the_claim_degree_and_tone(
    text: str, draft: str, accepted: bool
) -> None:
    assert (unfaithful(text, draft) == []) is accepted
