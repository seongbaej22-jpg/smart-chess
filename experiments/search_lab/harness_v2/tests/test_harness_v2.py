"""2판 심판의 검증. 봉인이 새지 않는지, 묶음마다 정해진 것만 돌려주는지를 주로 본다."""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import pytest

from experiments.search_lab.harness import run_eval as first
from experiments.search_lab.harness import validate_dataset as rules
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness.schema import AnalysisResult
from experiments.search_lab.harness.scorer import Metrics, summarize
from experiments.search_lab.harness.tests.test_harness import MANDATED, AlwaysAbstain, Hallucinator
from experiments.search_lab.harness_v2 import build, dataset, ledger, mine, run_eval, vault
from experiments.search_lab.harness_v2.dataset import Case, Category, Split
from experiments.search_lab.harness_v2.mine import Found
from experiments.search_lab.harness_v2.second_opinion import disagreements

HERE = "experiments.search_lab.harness_v2.tests.test_harness_v2"
FROZEN_JUDGE = "6aec21cd643e561461db7c97db671b821d92aff22f7c5705b414025d84cdc0de"
KEYS = {"validation": "11" * 32, "holdout": "22" * 32}
SEALED: tuple[Split, ...] = ("validation", "holdout")


class Peeker:
    """불러올 때 환경 변수에 열쇠가 남아 있는지 보고, 답은 늘 기권한다."""

    name = "dummy_peeker"
    saw: list[str] = []

    def __init__(self) -> None:
        type(self).saw = [k for k in os.environ if k.startswith("SEARCH_LAB")]

    def analyze(self, fen: str, resources: Any, params: dict[str, Any] | None = None) -> AnalysisResult:
        return AnalysisResult(explanation_mode="dynamic_line_only")


@pytest.fixture(scope="module")
def dev() -> tuple[Case, ...]:
    return dataset.load("dev")


@pytest.fixture
def small(dev: tuple[Case, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[Split, list[Case]]:
    """진짜 봉인 문항 대신, dev에서 떼어 낸 작은 문제은행으로 실행 절차를 시험한다."""
    by_kind = {k: [c for c in dev if c.category is k] for k in Category}
    banks: dict[Split, list[Case]] = {
        split: [by_kind[k][i] for k in Category] for i, split in enumerate(build.SPLITS)
    }
    monkeypatch.setattr(dataset, "DATASETS", tmp_path)
    monkeypatch.setattr(dataset, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(ledger, "LEDGER", tmp_path / "runs.jsonl")
    for split, cases in banks.items():
        dataset.path_of(split).write_text(dataset.encode(split, cases, KEYS.get(split)), encoding="utf-8")
    build.lock({split: cases for split, cases in banks.items()})
    for split in SEALED:
        monkeypatch.setenv(dataset.KEY_NAMES[split], KEYS[split])
    return banks


def run(split: Split, out: Path, *extra: str, strategy: str = "Peeker") -> int:
    return run_eval.main(["--strategy", f"{HERE}:{strategy}", "--split", split, "--out", str(out), *extra])


# --- 고정한 것 -------------------------------------------------------------------------


def test_the_first_judge_is_untouched() -> None:
    assert first.judge_digest() == FROZEN_JUDGE


# --- 봉인 ------------------------------------------------------------------------------


def test_sealing_hides_the_text_and_opens_only_with_its_key() -> None:
    key = vault.new_key()
    sealed = vault.seal("국면 " * 50, key)
    assert "국면" not in sealed
    assert vault.unseal(sealed, key) == "국면 " * 50
    assert vault.unseal(sealed.replace("\n", "\r\n"), key) == "국면 " * 50
    assert vault.seal("국면", key) != vault.seal("국면", key)
    with pytest.raises(vault.WrongKey):
        vault.unseal(sealed, vault.new_key())


def test_a_changed_seal_is_noticed() -> None:
    key = vault.new_key()
    sealed = vault.seal("abc" * 40, key)
    at = len(sealed) - 20
    broken = sealed[:at] + ("A" if sealed[at] != "A" else "B") + sealed[at + 1 :]
    with pytest.raises(vault.WrongKey):
        vault.unseal(broken, key)


@pytest.mark.parametrize("split", SEALED)
def test_the_stored_sealed_bundles_show_nothing(split: Split) -> None:
    text = dataset.path_of(split).read_text(encoding="utf-8")
    assert text.startswith(vault.HEADER)
    assert "fen" not in text.splitlines()[0] and " w " not in text and " b " not in text
    assert not (dataset.DATASETS / f"{split}.json").exists()
    with pytest.raises(vault.WrongKey):
        dataset.load(split)


def test_the_folder_holds_no_key_or_candidate() -> None:
    root = Path(dataset.__file__).parent
    assert not [p for p in root.rglob("*") if p.suffix == ".key" or p.name == "checked.txt"]
    with pytest.raises(Exception, match="저장소 안"):
        mine.outside_repository(root / "pool")


# --- 묶음마다 돌려주는 것 ----------------------------------------------------------------


def test_validation_returns_only_the_total_and_the_verdict(
    small: dict[Split, list[Case]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "v.json"
    assert run("validation", out) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["metrics"]) == {*run_eval.VALIDATION_METRICS, "passed"}
    assert report["results"] is None
    assert report["metrics"]["total_score"] == 0.0 and report["metrics"]["passed"] is False
    shown = capsys.readouterr().out + out.read_text(encoding="utf-8")
    shown += ledger.LEDGER.read_text(encoding="utf-8")
    for case in small["validation"]:
        assert case.fen not in shown and case.id not in shown
    for word in ("tactical", "trap", "환각", "틀린 해설"):
        assert word not in shown


def test_the_strategy_never_sees_the_key(small: dict[Split, list[Case]], tmp_path: Path) -> None:
    os.environ.pop(dataset.KEY_NAMES["holdout"], None)
    assert run("validation", tmp_path / "v.json") == 0
    assert Peeker.saw == []
    assert run("validation", tmp_path / "v.json") == 2  # 열쇠는 한 번 쓰면 환경에서 사라진다


def test_validation_runs_are_counted_and_limited(
    small: dict[Split, list[Case]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(ledger.LIMITS, "validation", 2)
    codes = []
    for _ in range(3):
        monkeypatch.setenv(dataset.KEY_NAMES["validation"], KEYS["validation"])
        codes.append(run("validation", tmp_path / "v.json"))
    assert codes == [0, 0, 2]
    assert len(ledger.runs("validation", dataset.digest("validation"))) == 2
    assert ledger.runs("validation", "다른 문제은행") == []


def test_holdout_needs_the_flag_and_runs_once(
    small: dict[Split, list[Case]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "h.json"
    assert run("holdout", out) == 2 and not out.exists()
    assert run("holdout", out, "--allow-holdout") == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["results"] is None and "trap_abstention_acc" in report["metrics"]
    monkeypatch.setenv(dataset.KEY_NAMES["holdout"], KEYS["holdout"])
    assert run("holdout", out, "--allow-holdout") == 2


def test_dev_returns_every_case_and_leaves_no_record(small: dict[Split, list[Case]], tmp_path: Path) -> None:
    out = tmp_path / "d.json"
    assert run("dev", out) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert [r["id"] for r in report["results"]] == [c.id for c in small["dev"]]
    assert report["dataset_sha256"] == dataset.digest("dev")
    assert not ledger.LEDGER.exists()


def test_an_edited_bank_is_refused(small: dict[Split, list[Case]]) -> None:
    dataset.path_of("dev").write_text(dataset.encode("dev", small["holdout"]), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        dataset.load("dev")


# --- 점수 ------------------------------------------------------------------------------


def test_the_dummies_score_as_in_the_first_judge(dev: tuple[Case, ...]) -> None:
    traps = sum(c.category is Category.TRAP for c in dev)
    quiet = summarize(first.evaluate(AlwaysAbstain(), dev, None, None))
    assert quiet.total_score == 3 * traps - (len(dev) - traps)
    assert not run_eval.passed(quiet)
    lying = summarize(first.evaluate(Hallucinator(), dev, None, None))
    assert lying.total_score == -15 * len(dev) and lying.hallucination_count == len(dev)
    assert not run_eval.passed(lying)


@pytest.mark.parametrize(
    ("changes", "verdict"),
    [
        ({}, True),
        ({"normalized_score": 0.49}, False),
        ({"false_positive_rate": 0.06}, False),
        ({"hallucination_count": 1}, False),
        ({"error_count": 1}, False),
        ({"passes_rpi5": False}, False),
    ],
)
def test_passing_needs_every_condition(dev: tuple[Case, ...], changes: dict[str, Any], verdict: bool) -> None:
    base = summarize(first.evaluate(AlwaysAbstain(), dev, None, None)).dump()
    good = {"normalized_score": 0.5, "false_positive_rate": 0.05, "passes_rpi5": True}
    values: dict[str, Any] = base | good | changes
    metrics = Metrics(**values)
    assert run_eval.passed(metrics) is verdict


# --- 문제은행 ---------------------------------------------------------------------------


def test_the_bank_is_large_and_even_enough() -> None:
    counts = json.loads(dataset.MANIFEST.read_text(encoding="utf-8"))["counts"]
    for kind in Category:
        assert sum(counts[split][kind.value] for split in build.SPLITS) >= 50
    for split in SEALED:
        assert len(set(counts[split].values())) == 1


def test_dev_still_proves_its_own_labels(dev: tuple[Case, ...]) -> None:
    assert [e for case in dev for e in rules.case_errors(case, None)] == []
    assert build.bank_errors({"dev": dev, "validation": [], "holdout": []}) == []
    assert any(c.fen == MANDATED and c.category is Category.PRESSURE for c in dev)


def found_from(case: Case, game: str) -> Found:
    return Found(category=case.category, fen=case.fen, game=game, record=case.engine)


def test_a_made_case_passes_the_first_validator(dev: tuple[Case, ...]) -> None:
    for case in dev[::7]:
        made = build.make_case("x", found_from(case, "g"))
        assert rules.case_errors(made, None) == []
        assert made.valid_target_squares == case.valid_target_squares


def test_choosing_drops_shared_games_and_lookalikes(dev: tuple[Case, ...]) -> None:
    quiet = [c for c in dev if c.category is Category.QUIET][:4]
    one_game = [found_from(c, "같은 대국") for c in quiet[:3]]
    need = dict.fromkeys(Category, 4)
    chosen = build.choose([*one_game, found_from(quiet[3], "다른 대국")], [], need)[Category.QUIET]
    assert Counter(f.game for f in chosen) == {"같은 대국": 1, "다른 대국": 1}
    assert build.choose([found_from(quiet[0], "새 대국")], quiet, need)[Category.QUIET] == []


def test_carried_cases_count_towards_dev(dev: tuple[Case, ...]) -> None:
    quiet = [c for c in dev if c.category is Category.QUIET]
    banks = build.deal({Category.QUIET: [found_from(c, c.id) for c in quiet[2:5]]}, quiet[:2], (3, 1, 1), "t")
    assert [len(banks[s]) for s in build.SPLITS] == [3, 1, 1]


def test_extending_adds_to_dev_and_leaves_the_seals_alone(
    small: dict[Split, list[Case]], dev: tuple[Case, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys, pool = tmp_path / "keys", tmp_path / "pool"
    keys.mkdir()
    pool.mkdir()
    for split in SEALED:
        (keys / f"{split}.key").write_text(KEYS[split], encoding="utf-8")
    *fresh, third = [c for c in dev if c.category is Category.QUIET][5:8]
    known = small["validation"][1]  # 봉인된 문항과 같은 국면은 dev에 들어가면 안 된다
    found = [found_from(c, f"g{i}") for i, c in enumerate([*fresh, known])]
    (pool / "a.jsonl").write_text("".join(f.model_dump_json() + "\n" for f in found), encoding="utf-8")
    good = [build.Checked(fen=f.fen, category=f.category, engine="t", problems=[]) for f in found]
    (pool / "checked.txt").write_text("".join(c.model_dump_json() + "\n" for c in good), encoding="utf-8")
    before = {split: dataset.path_of(split).read_bytes() for split in SEALED}
    command = ["extend", "--pool", str(pool), "--keys", str(keys), "--prefix", "x", "--add", "0", "9", "0", "0"]
    assert build.main(command) == 0
    after = build.unlocked("dev", keys)
    assert [c.id for c in after] == [c.id for c in small["dev"]] + ["x-B01", "x-B02"]
    assert {c.fen for c in after[-2:]} == {c.fen for c in fresh}
    assert {split: dataset.path_of(split).read_bytes() for split in SEALED} == before
    (pool / "a.jsonl").write_text(found_from(third, "g9").model_dump_json() + "\n", encoding="utf-8")
    with (pool / "checked.txt").open("a", encoding="utf-8") as out:
        out.write(build.Checked(fen=third.fen, category=third.category, engine="t", problems=[]).model_dump_json())
    assert build.main(command) == 0
    assert [c.id for c in build.unlocked("dev", keys)][-3:] == ["x-B01", "x-B02", "x-B03"]
    with pytest.raises(ValueError, match="manifest"):
        dataset.load("dev")


def test_dealing_splits_without_overlap(dev: tuple[Case, ...]) -> None:
    items = {k: [found_from(c, c.id) for c in dev if c.category is k][:6] for k in Category}
    banks = build.deal(items, [], (1, 2, 3), "t")
    assert {split: len(cases) for split, cases in banks.items()} == {"dev": 4, "validation": 8, "holdout": 12}
    assert build.bank_errors({split: cases for split, cases in banks.items()}) == []


def test_a_second_engine_must_give_a_compatible_answer(dev: tuple[Case, ...]) -> None:
    flip: Callable[[int], dict[str, int]] = lambda cp: {"eval_cp": -cp}
    for case in dev[::9]:
        assert disagreements(case.category, case.fen, case.engine, case.engine) == []
        other = case.engine.model_copy(update=flip(case.engine.eval_cp))
        assert disagreements(case.category, case.fen, case.engine, other)


def test_the_miner_recognises_a_known_question(dev: tuple[Case, ...]) -> None:
    mate = next(c for c in dev if c.engine.mate_in is not None and abs(c.engine.mate_in) == 2)
    with Engine() as engine:
        board = chess.Board(mate.fen)
        lines = engine.lines(mate.fen, depth=mine.GLANCE, multipv=4)
        assert mine._check(engine, Category.TACTICAL, board, lines) is not None
        start = chess.Board()
        lines = engine.lines(start.fen(), depth=mine.GLANCE, multipv=4)
        assert all(mine._check(engine, kind, start, lines) is None for kind in Category)


def test_a_sealed_bundle_grows_only_before_its_first_run(
    small: dict[Split, list[Case]], dev: tuple[Case, ...], tmp_path: Path
) -> None:
    keys, pool = tmp_path / "keys", tmp_path / "pool"
    keys.mkdir()
    pool.mkdir()
    for split in SEALED:
        (keys / f"{split}.key").write_text(KEYS[split], encoding="utf-8")
    new = [c for c in dev if c.category is Category.QUIET][5]
    (pool / "a.jsonl").write_text(found_from(new, "g").model_dump_json() + "\n", encoding="utf-8")
    good = build.Checked(fen=new.fen, category=new.category, engine="t", problems=[])
    (pool / "checked.txt").write_text(good.model_dump_json() + "\n", encoding="utf-8")
    command = ["extend", "--split", "holdout", "--pool", str(pool), "--keys", str(keys)]
    command += ["--prefix", "x", "--add", "0", "1", "0", "0"]
    assert run("holdout", tmp_path / "h.json", "--allow-holdout") == 0
    sealed = dataset.path_of("holdout").read_bytes()
    assert build.main(command) == 2 and dataset.path_of("holdout").read_bytes() == sealed
    ledger.LEDGER.unlink()
    assert build.main(command) == 0
    grown = build.unlocked("holdout", keys)
    assert list(grown[:-1]) == small["holdout"] and grown[-1].fen == new.fen
    assert new.fen not in dataset.path_of("holdout").read_text(encoding="utf-8")


def test_rated_games_give_playable_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mine, "NODES", (200,))
    seen = mine._rated_game(chess.Board())
    assert seen
    for fen in seen:
        board = chess.Board(fen)
        assert board.is_valid() and not board.is_check() and board.ply() >= mine.FIRST_PLY
