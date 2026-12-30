"""코치가 판에 대해 한 말이 모두 참인지 spoken_truth로 다시 확인한다.

특정 국면의 문장을 외우지 않고, 무작위 국면에서 나오는 모든 근거의 모든 레이어를 본다.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

import chess
import pytest
from spoken_truth import lies

from app.analyzer.evidence import ConceptId, EvidenceExtractor, EvidenceItem, static_evidence
from app.analyzer.fact_extractor import FactExtractor
from app.analyzer.position_factors import Factor, FactorKind, piece_note, piece_ref, position_factors
from app.analyzer.proof import prove
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.layers import explain_layer
from app.coach.pressure_lines import claims
from app.coach.schemas import BeatRequest, CoachTool, Layer
from app.core.schemas import AnalysisFactBundle, Beat, Side

STACKED = "6k1/8/8/8/r7/P7/P7/6K1 w - - 0 1"  # a4 룩은 a3 폰까지만 닿고 a2 폰에는 닿지 않는다


def random_board(picker: random.Random) -> chess.Board:
    board = chess.Board()
    for _ in range(picker.randint(8, 80)):
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(picker.choice(moves))
    return board


def pointed_at(item: EvidenceItem, beat: Beat) -> str | None:
    """'그 룩', '그 비숍'이 가리키는 칸."""
    about_wall = "버텨요" in beat.speak or "노리는 상대 기물은 없" in beat.speak
    refs = item.factor.blockers if about_wall else item.factor.pieces
    return refs[0].square if refs else None


def spoken(fen: str, item: EvidenceItem) -> Iterator[Beat]:
    for layer in (Layer.MEASURE, Layer.VALUE):
        for challenge in (False, True):
            yield from explain_layer(
                BeatRequest(
                    tool=CoachTool.EXPLAIN_LAYER,
                    fen=fen,
                    layer=layer,
                    concept=item.concept_id,
                    evidence=item,
                    challenge=challenge,
                )
            )


@pytest.mark.parametrize(
    "text",
    [
        "겹쳐 선 백 a2 폰을 a4 룩이 겨눠요.",  # a3 폰에 막혀 닿지 않는다
        "a4 룩과 g8 킹이 백 a3 폰을 함께 겨눠요.",
        "흑 기물 2개가 백 a3 폰을 함께 겨눠요.",
        "a3 폰은 공격 2개를 받고 수비는 0개예요.",
        "a3 폰은 a2 폰을 지키느라 묶여 있어요.",
        "a4 룩이 a3 폰을 a2 폰 앞에 묶었어요. g1 룩이 있어요.",
        "열린 a파일에서 a4 룩이 a3 폰을 겨눠요.",
        "a4 룩이 백 킹 옆 f1을 겨눠요.",
    ],
)
def test_the_checker_catches_false_claims(text: str) -> None:
    assert lies(chess.Board(STACKED), text)


@pytest.mark.parametrize(
    "text",
    [
        "겹쳐 선 백 a3 폰을 a4 룩이 겨눠요.",
        "a3 폰은 공격 1개를 받고 수비는 0개예요.",
        "지금 a3 폰을 지키는 기물은 없어요.",
        "a4 룩이 a3 폰을 a2 폰 앞에 묶었어요.",
    ],
)
def test_the_checker_accepts_true_claims(text: str) -> None:
    assert not lies(chess.Board(STACKED), text)


def test_only_the_pawn_that_is_really_hit_is_named() -> None:
    board = chess.Board(STACKED)
    factor = next(f for f in position_factors(board) if f.kind is FactorKind.DOUBLED_PAWN)
    assert claims(board, factor, prove(board, factor))[0] == "겹쳐 선 백 a3 폰을 a4 룩이 겨눠요."


@pytest.mark.parametrize("seed", range(4))
def test_every_claim_about_a_random_board_is_true(seed: int) -> None:
    picker, checked = random.Random(seed), 0
    wrong: list[str] = []
    for _ in range(60):
        board = random_board(picker)
        for factor in position_factors(board):
            for line in claims(board, factor, prove(board, factor)):
                wrong += lies(board, line)
                checked += 1
        for concept in ConceptId:
            item = static_evidence(board, concept)
            for beat in spoken(board.fen(), item) if item is not None else ():
                wrong += lies(board, beat.speak, that=pointed_at(item, beat)) if item else []
                checked += 1
    assert not wrong, "\n".join(wrong[:10])
    assert checked > 3000


def test_strong_and_weak_pieces_are_described_truthfully() -> None:
    """이 두 근거는 엔진이 고르므로, 모든 기물에 대해 골라졌다고 치고 문장을 본다."""
    picker, wrong = random.Random(9), []
    for _ in range(60):
        board = random_board(picker)
        officers = board.occupied & ~board.pawns & ~board.kings
        for square in chess.SquareSet(officers):
            for good in (True, False):
                factor = Factor(
                    kind=FactorKind.STRONG_PIECE if good else FactorKind.WEAK_PIECE,
                    side=Side.WHITE if board.color_at(square) else Side.BLACK,
                    good=good,
                    pieces=(piece_ref(board, square),),
                    note=piece_note(board, square, good),
                    weight_cp=50,
                )
                for line in claims(board, factor, prove(board, factor)):
                    wrong += lies(board, line)
    assert not wrong, "\n".join(wrong[:10])


@pytest.mark.parametrize("seed", [40, 41])
async def test_the_whole_diagnosis_is_true_down_to_the_demo(seed: int) -> None:
    """엔진이 고른 전술과 수순까지. 수순의 문장은 둔 뒤의 판이나 두기 전의 판에서 본다."""
    picker, wrong = random.Random(seed), []
    async with StockfishEngine() as engine:
        for _ in range(8):
            board = random_board(picker)
            if board.is_game_over():
                continue
            fen = board.fen()
            best = (await engine.analyze_position(fen, 1, depth=8)).lines[0].move
            facts = await FactExtractor(engine).extract(fen, best, depth=8)
            assert isinstance(facts, AnalysisFactBundle)
            found = await EvidenceExtractor(engine, depth=8).diagnose(facts)
            told = BeatRequest(tool=CoachTool.EXPLAIN_POSITION, fen=fen, diagnosis=found)
            for beat in explain_layer(told):
                wrong += lies(board, beat.speak) if beat.board_action is None else []
            for item in (*found.evidence, *found.counters, *found.observations):
                for beat in spoken(fen, item):
                    wrong += lies(board, beat.speak, that=pointed_at(item, beat))
                if item.layer3_plan is None:
                    continue
                before = after = chess.Board(item.layer3_plan.start_fen)
                moves = iter(item.layer3_plan.demo_moves_uci)
                for beat in explain_layer(
                    told.model_copy(
                        update={
                            "tool": CoachTool.EXPLAIN_LAYER,
                            "layer": Layer.CONSEQUENCE,
                            "concept": item.concept_id,
                            "evidence": item,
                            "plan": item.layer3_plan,
                        }
                    )
                ):
                    if beat.board_action is not None:
                        before, after = after, after.copy(stack=False)
                        after.push_uci(next(moves))
                    if lies(before, beat.speak) and (problems := lies(after, beat.speak)):
                        wrong += problems
    assert not wrong, "\n".join(wrong[:10])
