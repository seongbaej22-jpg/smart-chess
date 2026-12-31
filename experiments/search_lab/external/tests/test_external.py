from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import chess
import pytest

from experiments.search_lab.external import bank, build, futures, run_eval, sources
from experiments.search_lab.external.bank import Question
from experiments.search_lab.external.grade import Claim, Row, match, names, sound, summarize
from experiments.search_lab.external.themes import THEMES
from experiments.search_lab.external.tests.dummies import reason
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness_v2 import vault

DUMMIES = "experiments.search_lab.external.tests.dummies"
START = chess.STARTING_FEN
# 백이 Re8로 첫 줄 메이트. Ra1에 두면 아무 일도 없다
BACK_RANK = "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1"


def claim(kind: str | None = "fork", side: str = "white", *, good: bool = True, after: str = "move", **more: Any) -> Claim:
    form = "feature" if kind else "plan"
    return Claim.model_validate({"form": form, "kind": kind, "side": side, "good": good, "after": after} | more)


def row(theme: str, *kinds: str, n: int = 0) -> Row:
    claims = tuple(claim(k) for k in kinds)
    return Row(
        id=f"{theme}{n}", source="lichess", theme=theme, mover="white",
        status="explained" if kinds else "unclear", claims=claims,
    )  # fmt: skip


def questions() -> tuple[Question, ...]:
    return (
        Question(id="q1", source="lichess", theme="back_rank", origin="x", fen=BACK_RANK, move="e1e8"),
        Question(id="q2", source="lichess", theme="fork", origin="y", fen=START, move="e2e4"),
    )


@pytest.fixture
def small_bank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """문항 둘짜리 문제은행. 봉인용의 열쇠를 돌려준다."""
    key = vault.new_key()
    monkeypatch.setattr(bank, "DATASETS", tmp_path)
    monkeypatch.setattr(bank, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(run_eval, "LEDGER", tmp_path / "runs.jsonl")
    for split in ("practice", "sealed"):
        bank.path_of(split).write_text(bank.encode(split, questions(), key), encoding="utf-8")
    sha = bank.digest(questions())
    bank.MANIFEST.write_text(json.dumps({"sha256": {"practice": sha, "sealed": sha}}), encoding="utf-8")
    return key


# --- 세는 규칙 ---------------------------------------------------------------


def test_the_same_answer_everywhere_has_no_lift() -> None:
    rows = [row(theme, "fork", "pin", "skewer", n=n) for theme in ("fork", "pin", "skewer") for n in range(4)]
    found = match(rows, names)
    assert (found.rate, found.lift) == (1.0, 0.0)


def test_answers_that_follow_the_theme_have_lift() -> None:
    rows = [row(theme, theme, n=n) for theme in ("fork", "pin", "skewer") for n in range(4)]
    found = match(rows, names)
    assert found.rate == 1.0
    assert found.lift > 0.7


def test_abstaining_is_counted_apart_from_a_different_reason() -> None:
    found = summarize([row("fork"), row("fork", "pin", n=1), row("clearance", "material", n=2)])
    assert (found.unclear, found.explained, found.nameable) == (1, 2, 2)
    assert found.named_any.rate == 0.0
    assert found.related_any.rate == pytest.approx(0.333)


@pytest.mark.parametrize(
    ("side", "good", "after", "right"),
    [
        ("white", True, "move", True),  # 둔 쪽에 이로운 것이 이 수 뒤에
        ("black", False, "move", True),  # 상대에게 해로운 것이 이 수 뒤에
        ("white", False, "against", True),  # 다른 수를 두면 둔 쪽에 해로운 것이 생김
        ("white", False, "move", False),
        ("white", True, "against", False),
    ],
)
def test_a_reason_must_speak_for_the_move(side: str, good: bool, after: str, right: bool) -> None:
    assert sound(claim("outpost", side, good=good, after=after), "white") is right


def test_a_plan_is_prepared_by_us_or_stopped_for_them() -> None:
    assert sound(claim(None, "white", piece="b1", to="c3"), "white")
    assert sound(claim(None, "black", after="against", piece="b7", to="b4"), "white")
    assert not sound(claim(None, "black", piece="b7", to="b4"), "white")


def test_a_backwards_reason_does_not_match_the_theme() -> None:
    wrong = row("pin").model_copy(update={"status": "explained", "claims": (claim("pin", good=False),)})
    assert not names(wrong, "pin")
    assert summarize([wrong]).backwards == 1


# --- 처음 보는 미래 ------------------------------------------------------------


def test_only_a_difference_between_the_futures_is_confirmed() -> None:
    mate = claim("checkmate")
    nothing = claim("bishop_pair")
    unseen = claim("fork")
    with Engine() as engine:
        found = futures.confirm(engine, BACK_RANK, "e1e8", "e1a1", [mate, nothing, unseen], "seed")
    assert found == [True, False, None]


def test_futures_follow_a_piece_and_its_plans() -> None:
    board = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
    now = {chess.square_name(s): chess.square_name(s) for s in board.piece_map()}
    assert futures._push(board, chess.Move.from_uci("e1g1"), now) == "e1"
    assert now == {"e1": "g1", "h1": "f1", "e8": "e8"}
    future = futures.Future(board, (), frozenset({("h1", "f7")}), now, 0)
    assert futures.shows(claim(None, piece="h1", to="f7"), future)
    assert not futures.shows(claim(None, piece="h1", to="f8"), future)


def test_material_means_more_than_now_not_already_ahead() -> None:
    ahead = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"  # 백이 이미 룩을 앞서 있고, 더 얻을 것은 없다
    fork = "r3k3/8/8/3N4/8/8/8/R3K3 w - - 0 1"  # Nc7+로 룩을 얻는다
    with Engine() as engine:
        assert futures.confirm(engine, ahead, "a1a7", "e1d1", [claim("material")], "s") == [False]
        assert futures.confirm(engine, fork, "d5c7", "e1f1", [claim("material")], "s") == [True]


def test_en_passant_removes_the_right_pawn() -> None:
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    now = {chess.square_name(s): chess.square_name(s) for s in board.piece_map()}
    futures._push(board, chess.Move.from_uci("e5d6"), now)
    assert now == {"e5": "d6", "e1": "e1", "e8": "e8"}


# --- 실행 --------------------------------------------------------------------


def test_dummies_get_what_they_deserve() -> None:
    every = questions()
    silent = summarize(run_eval.run(f"{DUMMIES}:Silent", every))
    assert (silent.unclear, silent.claims, silent.broken) == (2, 0, 0)
    parrot = summarize(run_eval.run(f"{DUMMIES}:Parrot", every))
    assert (parrot.explained, parrot.claims, parrot.checked) == (2, 6, 6)
    assert parrot.confirmed_rate < 0.5
    assert parrot.named_any.lift <= 0.0
    broken = run_eval.run(f"{DUMMIES}:Broken", every)
    assert [r.status for r in broken] == ["broken", "broken"]
    assert "기물이 없습니다" in broken[0].detail


@pytest.mark.parametrize("against", ["e2e4", "e2e5", "None"])
def test_the_other_move_must_be_legal_and_different(against: str) -> None:
    from types import SimpleNamespace

    answer = SimpleNamespace(verdict="explained", against=against, reasons=[reason("outpost", "white")])
    with pytest.raises(ValueError):
        run_eval.read(answer, questions()[1])


def test_sealed_questions_need_a_key_and_run_once(
    small_bank: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "sealed.json"
    args = ["--explainer", f"{DUMMIES}:Silent", "--split", "sealed", "--out", str(out)]
    assert run_eval.main(args) == 2
    args.append("--allow-sealed")
    monkeypatch.delenv(bank.KEY_NAME, raising=False)
    assert run_eval.main(args) == 2
    monkeypatch.setenv(bank.KEY_NAME, small_bank)
    assert run_eval.main([*args, "--limit", "1"]) == 2
    monkeypatch.setenv(bank.KEY_NAME, small_bank)
    assert run_eval.main(args) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["rows"] is None and report["themes"] is None
    monkeypatch.setenv(bank.KEY_NAME, small_bank)
    assert run_eval.main(args) == 2
    assert "이미 실행" in capsys.readouterr().err


# --- 자료 --------------------------------------------------------------------


def test_every_theme_has_an_entry() -> None:
    wanted = {f"sts{n:02d}" for n in range(1, sources.STS_THEMES + 1)} | set(sources.LICHESS)
    assert wanted == set(THEMES)


def test_puzzles_are_read_after_the_mistake_and_need_one_theme() -> None:
    header = "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags,DailyDate\n"
    kept = f"a1,{START},e2e4 e7e5 g1f3,1500,80,95,900,fork short middlegame,u,,\n"
    easy = f"a2,{START},e2e4 e7e5 g1f3,900,80,95,900,fork short,u,,\n"
    mixed = f"a3,{START},e2e4 e7e5 g1f3,1500,80,95,900,fork pin short,u,,\n"
    odd = f"a4,{START},e2e4 e7e5 g1f3,1500,80,95,900,fork zugzwang short,u,,\n"
    (found,) = sources.lichess(io.StringIO(header + kept + easy + mixed + odd))
    assert (found.origin, found.theme, found.move) == ("a1", "fork", "e7e5")
    assert chess.Board(found.fen).turn is chess.BLACK


def test_sts_positions_are_not_stored() -> None:
    text = bank.path_of("practice").read_text(encoding="utf-8")
    items = json.loads(text)["questions"]
    strategic = [item for item in items if item["source"] == "sts"]
    assert strategic and all(set(item) == {"id", "source", "theme", "origin"} for item in strategic)


def test_a_wrong_key_does_not_open_the_sealed_file() -> None:
    with pytest.raises(vault.WrongKey):
        bank.load("sealed", vault.new_key())


def test_a_position_with_two_themes_is_dropped() -> None:
    items = [["fork", "a", START, "e2e4"], ["pin", "b", START, "d2d4"], ["pin", "c", BACK_RANK, "e1e8"]]
    assert [f.origin for f in build._distinct(items)] == ["c"]
