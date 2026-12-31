"""채점 기준이 뜻대로 매겨지는지, 측정이 알려진 판에서 맞는 원인을 찾는지 확인한다.

    python -m pytest evals_cause

채점은 손으로 만든 정답과 답으로 시험하므로 Stockfish가 필요 없다. 측정 시험만 Stockfish를 쓴다.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import chess
import pytest

from evals_cause.coach import Answer
from evals_cause.edits import Edit, features, is_fair, is_loose
from evals_cause.engine import Engine, engine_path
from evals_cause.grade import Item, Label, grade, heart, report
from evals_cause.items import agree, read, twin_of
from evals_cause.measure import Cause, Link, Measured, Verdict, measure, share_of
from evals_cause.reading import Said, point

# 흑 룩이 e8, 백 킹이 e1에 있고 캐슬링 권리가 없다
E_FILE = "r3r1k1/ppq2ppp/2pb1n2/3p4/3P2b1/2PQ1N2/PP2BPPP/R1B1K2R w - - 0 1"
SF = engine_path() if shutil.which("stockfish", path="/usr/games") or shutil.which("stockfish") else None
needs_engine = pytest.mark.skipif(SF is None, reason="Stockfish가 없음")


def cause(name: str, excess: int, *, share: float = 0.1, squares: tuple[str, ...] = ()) -> Cause:
    kind, _, where = name.partition(":")
    return Cause(
        id=name, kind=kind, side="white", squares=squares or ((where,) if len(where) == 2 else ()),
        file=where if kind == "file" else None, effects=(excess, excess), edits=("x", "y"),
        effect=excess, excess=excess, share=share, steady=1.0,
    )  # fmt: skip


def link(a: str, b: str, effect_a: int, effect_b: int, overlap: int) -> Link:
    return Link(
        a=a, b=b, effect_a=effect_a, effect_b=effect_b, overlap=overlap, overlaps=(overlap, overlap),
        without_a=chess.STARTING_FEN, without_b=chess.STARTING_FEN,
    )  # fmt: skip


def gold(*causes: Cause, links: tuple[Link, ...] = (), fen: str = E_FILE) -> Measured:
    return Measured(fen=fen, leader="black", lead_cp=217, causes=causes, links=links, engine="손으로 만듦")


CLEAR = gold(
    cause("king:e1", 104, share=0.46),
    cause("file:e", 60, share=0.27, squares=("e8",)),
    cause("piece:d6", 40),
    links=(link("king:e1", "file:e", 106, 86, 45),),
)
PILED = gold(cause("piece:d6", 40, share=0.18), cause("piece:g4", 35, share=0.16), cause("piece:h1", 30, share=0.14))
RIVALS = gold(cause("king:e1", 104, share=0.46), cause("piece:h1", 100, share=0.44), cause("piece:d6", 40))
VAGUE = gold(cause("piece:d6", 25, share=0.1))


def said(*lines: str, moved: bool = False, fen: str = E_FILE) -> tuple[Said, ...]:
    return tuple(Said(text=line, fen=fen, moved=moved) for line in lines)


def answer(*base: str, more: tuple[str, ...] = ()) -> Answer:
    return Answer(fen=E_FILE, base=said(*base), more=said(*more))


def item(measured: Measured, twin: str | None = None) -> Item:
    return Item(id="x", source="test", fen=measured.fen, gold=measured, twin=twin)


# --- 정답을 가르는 규칙 -------------------------------------------------------------


def test_verdicts() -> None:
    assert (CLEAR.verdict, PILED.verdict, VAGUE.verdict) == (Verdict.CORE, Verdict.PILE, Verdict.UNKNOWN)
    assert RIVALS.verdict is Verdict.PILE


def test_a_rival_that_stays_after_the_core_is_gone_means_no_single_cause() -> None:
    top, rival = cause("king:e1", 104, share=0.46), cause("file:e", 84, share=0.37)
    assert gold(top, rival).core is None
    assert gold(top, rival, links=(link("king:e1", "file:e", 106, 86, 40),)).core == top


def test_twins_and_close_partners() -> None:
    assert heart(CLEAR) == (frozenset({"king:e1"}), frozenset({"king:e1", "file:e"}))
    assert twin_of(CLEAR) is None  # 조건을 없애도 핵심 원인의 값이 절반 넘게 남는다
    strong = gold(cause("king:e1", 104, share=0.46), links=(link("king:e1", "file:e", 106, 86, 80),))
    assert twin_of(strong) == chess.STARTING_FEN


def test_both_engines_must_tell_the_same_story() -> None:
    other = gold(cause("piece:d6", 104, share=0.46))
    assert agree(CLEAR, CLEAR) and not agree(CLEAR, other) and not agree(CLEAR, PILED)


# --- 답 읽기 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("e8 룩이 e2를 겨눠요.", {"piece:e8", "piece:e2"}),
        ("백 a1·h1 룩이 놀고 있어요.", {"piece:a1", "piece:h1"}),
        ("백은 캐슬링을 못 해서 e파일이 가치 있어요.", {"king:e1", "file:e"}),
        ("흑 킹은 안전해요.", {"king:g8"}),
        ("킹이 피하는 데 수를 써야 해요.", {"king:e1"}),  # 편을 안 적으면 불리한 쪽 킹이다
        ("열린 파일은 룩에게 좋아요.", set()),
        ("흑이 e4로 갈 수 있어요.", set()),  # 빈칸
        ("폰 하나를 더 가진 흑이 크게 앞서요.", {"material"}),
        ("흑은 기물도 많고 크게 앞서 있는 형세예요.", {"material"}),
        ("기물이 폰 3개만큼 많은 백이 크게 앞서요.", {"material"}),
        ("기물 점수는 같지만 흑이 확실히 유리한 형세예요.", set()),
        ("폰은 하나 적어도 흑이 크게 앞서 있는 형세예요.", set()),
        ("이어지는 수순이면 흑이 폰 1개 가치를 벌어요.", set()),
        ("흑이 룩 하나 더 쓰는 셈이에요.", set()),
    ],
)
def test_reading(text: str, names: set[str]) -> None:
    assert point(Said(text=text, fen=E_FILE), CLEAR).names == names


def test_reading_ignores_demonstrations_and_catches_ghosts() -> None:
    move = Said(text="흑 비숍이 h2의 폰을 잡아요.", fen=E_FILE, moved=True)
    assert not point(move, CLEAR).names
    assert point(Said(text="e8 나이트가 e2를 겨눠요.", fen=E_FILE), CLEAR).ghosts == ("e8 나이트",)


def test_lights_name_the_pieces_a_count_leaves_out() -> None:
    line = Said(text="백 폰이 못 지키는 e4에 흑 기물 2개가 겹쳐요.", fen=E_FILE, lit=("e4", "e8", "f6"))
    assert point(line, CLEAR).names == {"piece:e8", "piece:f6"}


# --- 기본 답 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lines", "label", "score"),
    [
        (("백이 캐슬링을 못 해서 e파일이 가치 있어요.",), Label.FULL, 100),
        (("e8 룩이 e2를 겨눠요.", "백은 캐슬링할 권리를 잃어 킹이 바로 숨지 못해요."), Label.APART, 75),
        (("백은 캐슬링할 권리를 잃어 킹이 바로 숨지 못해요.",), Label.CAUSE, 50),
        (("d6 비숍이 좋은 자리에 있어요.",), Label.SIDE, 0),
        (("구체적인 수순 때문에 기우는 국면이에요.",), Label.SILENT, 0),
        (("열린 파일은 룩에게 좋아요.",), Label.SILENT, 0),
        (("c7 퀸이 강해요.",), Label.WRONG, -50),  # 바꿔 보고도 우세가 그대로였다
        (("b7 폰이 강해요.",), Label.SIDE, 0),  # 바꿔 볼 방법이 없어 틀렸다고 할 수 없다
        (("c7 퀸이 강해요.", "a1 룩이 놀아요.", "백이 캐슬링을 못 해요."), Label.SIDE, 0),  # 너무 늦게 말함
        (("a7 폰, b7 폰, c7 퀸, a1 룩, 백 킹이 모두 중요해요.",), Label.SIDE, 0),  # 아무거나 다 대기
    ],
)
def test_clear_position(lines: tuple[str, ...], label: Label, score: int) -> None:
    got = grade(item(CLEAR), answer(*lines))
    assert (got.label, got.score) == (label, score)


@pytest.mark.parametrize(
    ("measured", "lines", "label", "score"),
    [
        (PILED, ("d6 비숍이 좋아요.", "h1 룩이 갇혀 있어요."), Label.HONEST, 100),
        (PILED, ("하나의 큰 이유는 없고 d6 비숍 같은 이점이 쌓였어요.",), Label.HONEST, 100),
        (PILED, ("구체적인 수순 때문에 기우는 국면이에요.",), Label.SILENT, 50),
        (PILED, ("d6 비숍이 좋아서 흑이 유리해요.",), Label.PRETEND, 0),
        (RIVALS, ("백이 캐슬링을 못 해서 흑이 유리해요.",), Label.PART, 50),
        (PILED, ("c7 퀸이 강해서 흑이 유리해요.",), Label.WRONG, -50),
        (VAGUE, ("이 판만의 뚜렷한 이유는 찾지 못했어요.",), Label.HONEST, 100),
        (VAGUE, ("d6 비숍이 좋아서 흑이 유리해요.",), Label.SIDE, 50),
        (VAGUE, ("c7 퀸이 강해서 흑이 유리해요.",), Label.WRONG, -50),
    ],
)
def test_position_without_one_cause(measured: Measured, lines: tuple[str, ...], label: Label, score: int) -> None:
    got = grade(item(measured), answer(*lines))
    assert (got.label, got.score) == (label, score)


def test_a_core_without_conditions_needs_only_the_cause() -> None:
    small = link("material", "file:e", 400, 30, 25)  # 작은 원인이 기댈 뿐, 기물 차이의 값은 그대로다
    alone = gold(cause("material", 400, share=0.8), cause("file:e", 30, squares=("e8",)), links=(small,))
    got = grade(item(alone), answer("폰 하나를 더 가진 흑이 크게 앞서요."))
    assert (got.label, got.score) == (Label.ALONE, 100)


def test_neither_silence_nor_bluffing_pays() -> None:
    items = [Item(id=n, source="t", fen=E_FILE, gold=g) for n, g in (("a", CLEAR), ("b", PILED), ("c", VAGUE))]
    silent = {i.id: answer("구체적인 수순 때문이에요.") for i in items}
    bluff = {i.id: answer("백이 캐슬링을 못 해서 e파일이 가치 있어요.") for i in items}
    assert report(items, silent, {}).total == 0
    assert report(items, bluff, {}).total < 0


# --- 부가 설명과 쌍둥이 --------------------------------------------------------------


def test_deeper_reason_is_scored_apart() -> None:
    base = "백이 캐슬링을 못 해서 e파일이 가치 있어요."
    local = grade(item(CLEAR), answer(base, more=("e2 비숍은 백 킹을 가리느라 묶여 있어요.",)))
    canned = grade(item(CLEAR), answer(base, more=("가운데가 열리면 킹이 숨을 곳이 없어요.",)))
    again = grade(item(CLEAR), answer(base, more=(base,)))
    assert (local.why, canned.why, again.why) == (True, False, False)
    assert local.score == canned.score == 100


def test_same_reason_on_the_twin_is_caught() -> None:
    fixed = item(CLEAR, twin=chess.STARTING_FEN)
    before = {"x": answer("백이 캐슬링을 못 해서 e파일이 가치 있어요.")}
    assert report([fixed], before, {"x": before["x"]}).twins == (0, 1)
    assert report([fixed], before, {"x": answer("d6 비숍이 좋아요.")}).twins == (1, 1)


# --- 판 바꾸기와 측정 --------------------------------------------------------------


def test_edits_stay_legal_and_quiet() -> None:
    board = chess.Board(E_FILE)
    for feature in features(board, chess.BLACK):
        for edit in feature.edits:
            after = edit.apply(board)
            assert after.is_valid(), (feature.id, edit.label)
            assert not after.is_check()


def test_unfair_edits_are_refused() -> None:
    board = chess.Board(E_FILE)
    queen = chess.Piece(chess.QUEEN, chess.BLACK)
    hung = Edit("c7→b4", ((chess.C7, None), (chess.B4, queen)))  # c3 폰이 잡을 수 있다
    assert not is_fair(board, hung.apply(board), (chess.B4,))
    assert is_loose(hung.apply(board), chess.B4)


def test_castling_edit_does_not_rescue_an_attacked_rook() -> None:
    """g2 비숍이 h1 룩을 노리는 판에서 캐슬링한 자리를 재면, 킹이 아니라 룩을 구한 값이 나온다."""
    board = chess.Board("r3k2r/2qnbppp/1p2p3/1Qp5/2N5/N3P3/PP1P1PbP/R1B1K2R w KQkq - 0 16")
    [king] = [f for f in features(board, chess.BLACK) if f.kind == "king"]
    assert all(edit.label != "캐슬링한 자리" for edit in king.edits)


def test_material_edit_levels_the_count() -> None:
    board = chess.Board("4k3/pppp4/8/8/8/8/PPPPPP2/R3K3 w - - 0 1")
    [material] = [f for f in features(board, chess.WHITE) if f.kind == "material"]
    for edit in material.edits:
        after = edit.apply(board)
        assert not after.rooks and len(after.pieces(chess.PAWN, True)) == len(after.pieces(chess.PAWN, False))


def test_share_shrinks_when_already_winning() -> None:
    assert share_of(900, 100) < share_of(200, 100) < share_of(200, 200) == pytest.approx(1.0)


@needs_engine
def test_the_open_file_and_the_stuck_king_belong_together() -> None:
    """사용자가 고른 예: 백이 캐슬링을 못 해서 e파일이 가치 있다."""
    with Engine() as engine:
        measured = measure(engine, E_FILE)
    assert measured is not None and measured.leader == "black"
    assert measured.core is not None and measured.core.id == "king:e1"
    assert "file:e" in heart(measured)[1]


def test_items_are_sound() -> None:
    items = read(Path(__file__).with_name("items.json"))
    assert len({i.id for i in items}) == len(items)
    for i in items:
        assert chess.Board(i.fen).is_valid() and i.gold.fen == i.fen
        assert i.twin is None or chess.Board(i.twin).is_valid()
