"""전략의 계약. 심판에게 넘기기 전에 스스로 지켜야 하는 것을 문제은행과 무관한 판에서 확인한다."""

from __future__ import annotations

import ast
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import chess
import pytest

from experiments.search_lab.harness.resources import Engine, engine_path
from experiments.search_lab.harness.run_eval import load_strategy
from experiments.search_lab.loop.bench import ROOTS, SPLIT
from experiments.search_lab.loop.optimizer import DESIGN, PROFILES, SPACE
from experiments.search_lab.resources import nnue_lut
from experiments.search_lab.strategies.common import Knobs
from experiments.search_lab.strategies.translate import candidates
from experiments.search_lab.tests.test_resources import boards
from experiments.search_lab.tests.tools import Counting

LAB = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    try:
        engine_path()
        nnue_lut.load()
    except (FileNotFoundError, nnue_lut.NnueUnavailable) as missing:
        pytest.skip(str(missing))
    with Engine() as found:
        yield found


@pytest.mark.parametrize("root", ROOTS)
def test_every_claim_is_true_on_the_board(root: str, engine: Engine) -> None:
    strategy, spoken = load_strategy(ROOTS[root]), 0
    for board in boards(30, seed=11):
        tools = Counting(engine)
        found = strategy.analyze(board.fen(), tools, {"min_eval": 0, "min_anchor": 0.0})
        assert found.budget_used.sf_calls == tools.calls
        if found.explanation_mode == "dynamic_line_only":
            assert not found.evidence_items and not found.consequence_summary
            continue
        spoken += 1
        assert found.primary_targets and found.culprit_pieces and found.evidence_items and found.consequence_summary
        then = board.copy(stack=False)
        for move in found.explained_line:
            then.push_uci(move)  # 둘 수 없는 수면 여기서 멈춘다
        assert len(found.explained_line) == found.explained_ply
        for item in found.evidence_items:
            if not item.target_square or not (item.attackers or item.defenders):
                continue
            target = chess.parse_square(item.target_square)
            standing = then.color_at(target)
            if standing is None and not item.attackers:
                continue
            by = then.color_at(chess.parse_square(item.attackers[0])) if standing is None else not standing
            assert by is not None
            assert {chess.parse_square(s) for s in item.attackers} == set(then.attackers(by, target))
            assert {chess.parse_square(s) for s in item.defenders} == set(then.attackers(not by, target))
    assert spoken, "말한 판이 하나도 없으면 이 검사는 아무것도 확인하지 않는다"


@pytest.mark.parametrize("root", ROOTS)
def test_the_same_question_gets_the_same_answer(root: str, engine: Engine) -> None:
    strategy = load_strategy(ROOTS[root])
    for board in boards(6, seed=12):
        one, two = (strategy.analyze(board.fen(), Counting(engine), {}) for _ in range(2))
        assert one.model_dump(exclude={"budget_used"}) == two.model_dump(exclude={"budget_used"})


def test_candidates_do_not_depend_on_colour() -> None:
    def flip(squares: tuple[chess.Square, ...]) -> set[chess.Square]:
        return {chess.square_mirror(s) for s in squares}

    for board in boards(80, seed=13):
        for leader in chess.COLORS:
            here = candidates(board, leader)
            there = candidates(board.mirror(), not leader)
            assert sorted((c.concept, sorted(flip(c.targets)), round(c.strength, 6)) for c in here) == sorted(
                (c.concept, sorted(c.targets), round(c.strength, 6)) for c in there
            )


def test_unknown_parameters_are_refused() -> None:
    with pytest.raises(ValueError, match="모르는 파라미터"):
        Knobs.of({"min_evil": 3})


def test_every_searched_value_is_a_real_knob() -> None:
    for root, space in SPACE.items():
        Knobs.of({name: low for name, (low, _, _) in space.items()} | DESIGN.get(root, {}))


def test_the_loop_never_opens_the_holdout() -> None:
    assert SPLIT == "dev"
    assert {p.name for p in PROFILES} == {"budget_rpi5", "budget_pc"}
    for path in [*(LAB / "loop").glob("*.py"), *(LAB / "strategies").glob("*.py"), *(LAB / "resources").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value != "holdout", path


def test_strategies_do_not_look_at_the_answers() -> None:
    """전략과 자원은 문제은행과 정답 규칙을 불러오지 않고, 국면을 적어 두지도 않는다."""
    closed = ("dataset", "proofs", "validate_dataset", "scorer", "verifier")
    for path in [*(LAB / "strategies").glob("*.py"), *(LAB / "resources").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
            if isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
            assert not [n for n in names if n.split(".")[-1] in closed], path
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value.count("/") < 7, f"{path}: 국면이 적혀 있다"


def test_r6_without_the_table_needs_neither_the_network_nor_numpy() -> None:
    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "from experiments.search_lab.harness.resources import Engine\n"
        "from experiments.search_lab.harness.run_eval import load_strategy\n"
        "from experiments.search_lab.tests.tools import Counting\n"
        f"strategy = load_strategy({ROOTS['R6']!r})\n"
        "with Engine() as engine:\n"
        "    strategy.analyze(sys.argv[1], Counting(engine), {'static_cf_weight': 0, 'min_eval': 0, 'agree_step': 1})\n"
    )
    board = boards(1, seed=14)[0]
    done = subprocess.run([sys.executable, "-c", code, board.fen()], cwd=LAB.parents[1], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_a_missing_network_is_reported_not_faked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """표를 못 찾으면 흉내 내지 않고 멈춘다."""
    monkeypatch.setenv("NNUE_PATH", str(tmp_path / "none.nnue"))
    monkeypatch.setattr(nnue_lut, "CACHE", tmp_path)
    monkeypatch.setattr(nnue_lut, "_engine_files", lambda: [])
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    with pytest.raises(nnue_lut.NnueUnavailable):
        nnue_lut.find_net_bytes()
