"""시험지 검증: 합법 국면인지, 정답이 실제 판과 고깊이 Stockfish의 평가에 맞는지 확인한다.

    python evals/validate_golden.py            # 깊이 18과 22 모두 확인
    python evals/validate_golden.py --depth 18

깊이를 바꿔도 평가치가 같은 구간의 안쪽(stable_zones_pawns)에 머물러야 통과다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess

from evals import truth
from evals.golden import GOLDEN, Case, actual_fact, load
from evals.reference import Line, Reference, leader_of

RESULT = Path(__file__).parent / "golden_validation.json"
COUNTS = {"A": 20, "B": 15, "C": 10, "D": 10}


def structure_errors(cases: tuple[Case, ...], concepts: set[str]) -> list[str]:
    """엔진 없이 확인할 수 있는 오류."""
    errors: list[str] = []
    by_id = {case.id: case for case in cases}
    if len(by_id) != len(cases):
        errors.append("문항 번호가 겹칩니다")
    placements = [case.fen.split()[0] for case in cases]
    if len(set(placements)) != len(placements):
        errors.append("같은 국면이 두 번 나옵니다")
    for group, count in COUNTS.items():
        found = sum(case.group == group for case in cases)
        if found != count:
            errors.append(f"{group}군이 {found}문항입니다(기대 {count})")
    for case in cases:
        errors += [f"{case.id}: {text}" for text in _case_errors(case, by_id, concepts)]
    return errors


def _case_errors(case: Case, by_id: dict[str, Case], concepts: set[str]) -> list[str]:
    errors: list[str] = []
    board = case.board
    if not board.is_valid():
        return [f"성립할 수 없는 국면입니다({board.status()!r})"]
    if board.is_game_over():
        errors.append("이미 끝난 국면입니다")
    if board.fen() != case.fen:
        errors.append(f"FEN이 표준형이 아닙니다: {board.fen()}")
    named = {*case.acceptable, *case.priority, *case.forbidden, *(c for t in case.turns for c in t.asked)}
    if unknown := named - concepts:
        errors.append(f"목록에 없는 개념: {sorted(unknown)}")
    if overlap := set(case.acceptable) & set(case.forbidden):
        errors.append(f"허용이면서 금지인 개념: {sorted(overlap)}")
    if not set(case.priority) <= set(case.acceptable):
        errors.append("우선 개념이 허용 개념에 없습니다")
    if (case.favored is None) != (case.severity == "equal"):
        errors.append("유리한 쪽과 정도가 맞지 않습니다")
    for fact in case.facts:
        if fact["fact"] == "mate_in":
            continue  # 엔진으로 확인한다
        actual, wanted = actual_fact(board, fact), fact["value"]
        if actual != (sorted(wanted) if isinstance(wanted, list) else wanted):
            errors.append(f"{fact['side']} {fact['fact']}: 적은 값 {wanted}, 실제 {actual}")
    if case.subgroup in ("B-1", "B-3") and "대칭" in case.title + case.rationale:
        flipped = truth.flip_fen(case.fen).split()[0]
        if "거울" in case.rationale and flipped != case.fen.split()[0]:
            errors.append("대칭이라고 했지만 배치가 대칭이 아닙니다")
    if case.mirror_of is not None:
        origin = by_id[case.mirror_of]
        if chess.Board(origin.fen).mirror().fen() != case.fen:
            errors.append(f"{origin.id}의 색 반전 국면이 아닙니다")
    if (case.subgroup == "B-2") != (case.probe is not None):
        errors.append("이어 묻는 말은 B-2 문항에만 있어야 합니다")
    if case.group == "D" and [t.expected_layer for t in case.turns] != [0, 1, 2, 3]:
        errors.append("0→1→2→3 네 턴이 아닙니다")
    return errors


def zone_error(case: Case, line: Line, zones: dict[str, list[float | None]]) -> str | None:
    """평가치가 기대 구간의 안쪽에 있으면 None."""
    low, high = zones[case.severity]
    size = abs(line.white_cp) / 100
    if (low is not None and size < low) or (high is not None and size > high):
        return f"{size:.2f}는 {case.severity} 구간({low}~{high}) 밖입니다"
    if leader_of(line.white_cp) != case.favored:
        return f"유리한 쪽이 {leader_of(line.white_cp)}입니다(정답지 {case.favored})"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="채점용 정답지를 검증합니다.")
    parser.add_argument("--depth", type=int, action="append", help="여러 번 쓸 수 있음(기본 18, 22)")
    depths: list[int] = parser.parse_args().depth or [18, 22]
    document: dict[str, Any] = json.loads(GOLDEN.read_text(encoding="utf-8"))
    cases = load()
    errors = structure_errors(cases, set(document["concepts"]))
    for text in errors:
        print("오류", text)
    rows: list[dict[str, Any]] = []
    with Reference() as reference:
        reference.prefetch((case.fen, 1, depth) for depth in depths for case in cases)
        for case in cases:
            scores: dict[str, float | str] = {}
            for depth in depths:
                line = reference.best(case.fen, depth=depth)
                if line is None:
                    errors.append(f"{case.id}: 수순이 없습니다")
                    continue
                shown = f"M{line.white_mate}" if line.white_mate is not None else line.white_cp / 100
                scores[f"depth_{depth}"] = shown
                if problem := zone_error(case, line, document["stable_zones_pawns"]):
                    errors.append(f"{case.id}: 깊이 {depth}에서 {problem}")
                    print("오류", errors[-1])
                for fact in case.facts:
                    if fact["fact"] == "mate_in":
                        found = abs(line.white_mate or 0)
                        if found != fact["value"] or line.leader != fact["side"]:
                            errors.append(f"{case.id}: 메이트까지 {found}수입니다")
                            print("오류", errors[-1])
            rows.append({"id": case.id, "severity": case.severity, "favored": case.favored, **scores})
        engine = reference.name
    for row in rows:
        print(*row.values(), sep="\t")
    result = {"engine": engine, "depths": depths, "errors": errors, "white_eval_pawns": rows}
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n{len(cases)}문항, 오류 {len(errors)}건 ({engine}, 깊이 {depths})")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
