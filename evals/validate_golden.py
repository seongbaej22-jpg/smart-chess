"""시험지 검증: 합법 국면인지, 정답이 실제 판과 고깊이 Stockfish의 평가에 맞는지 확인한다.

    python evals/validate_golden.py            # 깊이 18과 22 모두 확인
    python evals/validate_golden.py --depth 18

깊이를 바꿔도 평가치가 같은 구간의 안쪽(stable_zones_pawns)에 머물러야 통과다. 공략 대상
(expected_threat_targets)을 적은 문항은, 그 대상을 건드리는 좋은 수순이 실제로 있는지도 확인한다.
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
from evals.answer import Evidence, LedGroup
from evals.claims import holds
from evals.golden import GOLDEN, Case, actual_fact, load
from evals.reference import DEPTH, Line, Reference, leader_of, passed
from evals.scoring import GOOD_MOVE_CP
from evals.threats import hits

RESULT = Path(__file__).parent / "golden_validation.json"
COUNTS = {"A": 20, "B": 15, "C": 10, "D": 10, "E": 12}
SUBGROUPS = {"B-1": 4, "B-2": 4, "B-3": 3, "B-4": 4, "E-1": 6, "E-2": 6}
PLAN_LINES = 12  # 공략 대상을 건드리는 수를 찾을 후보 수
PLAN_PLIES = 4
# 이득을 보는 쪽이 가진 특징. 나머지 개념은 손해 보는 쪽의 약점이다.
STRENGTHS = frozenset({"passed_pawn", "outpost", "rook_open_file", "rook_seventh", "bishop_pair", "space", "center"})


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
    for name, count in SUBGROUPS.items():
        found = sum(case.subgroup == name for case in cases)
        if found != count:
            errors.append(f"{name}이 {found}문항입니다(기대 {count})")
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
    if (case.group == "D" or case.subgroup == "B-3") != (case.targets is not None):
        errors.append("공략 대상은 D군과 B-3 문항에 있어야 합니다")
    if case.targets is not None and case.favored is not None:
        weak = not truth.color_of(case.favored)
        errors += [
            f"공략 대상 {name}에 상대 기물이 없습니다"
            for name in case.targets.pieces
            if board.color_at(chess.parse_square(name)) != weak
        ]
        errors += [
            f"막는 기물이 {name}에 없습니다"
            for name in case.targets.blockers
            if board.piece_at(chess.parse_square(name)) is None
        ]
    if case.group == "E":
        errors += _imbalance_errors(case, board)
    return errors


def _imbalance_errors(case: Case, board: chess.Board) -> list[str]:
    """E-1은 기물과 폰 모양이 멀쩡해야 하고, E-2는 불리한 쪽이 기물에서 1~3점 앞서야 한다."""
    assert case.favored is not None
    strong = truth.color_of(case.favored)
    behind = truth.material(board, not strong) - truth.material(board, strong)
    errors = []
    if case.subgroup == "E-1":
        if behind != 0:
            errors.append(f"기물 점수가 같지 않습니다(차이 {behind})")
        if truth.isolated_pawns(board, not strong) or truth.doubled_pawns(board, not strong):
            errors.append("불리한 쪽에 고립 폰이나 겹폰이 있습니다")
        if truth.hanging(board, not strong):
            errors.append("불리한 쪽 기물이 걸려 있습니다")
    elif not 1 <= behind <= 3:
        errors.append(f"불리한 쪽이 기물에서 {behind}점 앞섭니다(기대 1~3)")
    everywhere = (LedGroup("all", "red", tuple(chess.SQUARE_NAMES)),)
    for concept in case.acceptable:
        owner = strong if concept in STRENGTHS else not strong
        claim = Evidence(concept, truth.side_name(owner), case.favored, leds=everywhere)
        if holds(claim, board) is False:
            errors.append(f"허용 근거 {concept}이(가) 판에서 확인되지 않습니다")
    return errors


def zone_error(case: Case, line: Line, zones: dict[str, list[float | None]]) -> str | None:
    """평가치가 기대 구간의 안쪽에 있으면 None."""
    low, high = zones[case.severity]
    size = abs(line.white_cp) / 100
    if (low is not None and size < low) or (high is not None and size > high):
        return f"{size:.2f}는 {case.severity} 구간({low}~{high}) 밖입니다"
    if leader_of(line.white_cp) != case.favored:
        return f"유리한 쪽이 {leader_of(line.white_cp)}입니다(정답지 {case.favored})"
    if case.subgroup == "E-1" and not 0.45 <= size <= 1.2:
        return f"{size:.2f}는 모호한 불균형 구간(0.45~1.2) 밖입니다"
    if case.subgroup == "E-2" and size < 0.8:
        return f"{size:.2f}는 역전이라기에 작습니다(0.8 이상이어야 함)"
    return None


def plan_starts(case: Case) -> list[str]:
    """유리한 쪽이 둘 차례인 국면. 아니면 상대가 한 수 쉰 국면을 쓴다."""
    if case.board.turn == truth.color_of(case.favored or "white"):
        return [case.fen]
    rested = passed(case.fen)
    return [rested] if rested is not None else []


def good_plans(case: Case, reference: Reference) -> list[str]:
    """공략 대상을 건드리면서 최선과 비슷하게 좋은 수순. 없으면 풀 수 없는 문항이다."""
    assert case.targets is not None and case.favored is not None
    side = truth.color_of(case.favored)
    sign = 1 if side == chess.WHITE else -1
    found = []
    for start in plan_starts(case):
        lines = reference.lines(start, multipv=PLAN_LINES, depth=DEPTH)
        for line in lines:
            loss = sign * (lines[0].white_cp - line.white_cp)
            if loss <= GOOD_MOVE_CP and (hit := hits(start, line.pv[:PLAN_PLIES], side, case.targets)):
                found.append(f"{hit[0]} (-{loss / 100:.2f})")
    return found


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
        planned = [case for case in cases if case.targets is not None]
        reference.prefetch(
            [(case.fen, 1, depth) for depth in depths for case in cases]
            + [(start, PLAN_LINES, DEPTH) for case in planned for start in plan_starts(case)]
        )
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
        plans = {case.id: good_plans(case, reference) for case in planned}
        for case_id, found_plans in plans.items():
            if not found_plans:
                errors.append(f"{case_id}: 공략 대상을 건드리는 좋은 수순이 없습니다")
                print("오류", errors[-1])
        engine = reference.name
    for row in rows:
        print(*row.values(), sep="\t")
    result = {"engine": engine, "depths": depths, "errors": errors, "white_eval_pawns": rows, "target_plans": plans}
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\n{len(cases)}문항, 오류 {len(errors)}건 ({engine}, 깊이 {depths})")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
