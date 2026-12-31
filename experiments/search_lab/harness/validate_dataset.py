"""문제은행의 모든 국면과 라벨을 python-chess와 Stockfish로 다시 검증한다.

    python -m experiments.search_lab.harness.validate_dataset            # 검증만
    python -m experiments.search_lab.harness.validate_dataset --lock     # 통과하면 manifest.json을 새로 적음

문항마다 확인하는 것
1. 합법 국면이고, 유형의 조건(아래 gate)을 지킨다.
2. 지금 Stockfish로 다시 평가해도 유리한 쪽과 크기가 유형의 조건 안에 있다.
3. 저장한 수순이 모두 둘 수 있는 수이고, 그 수순과 판으로 라벨을 다시 만들면 저장한 라벨과 똑같다.
4. dev와 holdout에 같은 국면이나 같은 대국에서 나온 국면이 나뉘어 들어가지 않았다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import get_args

import chess

from experiments.search_lab.harness import dataset, proofs
from experiments.search_lab.harness.dataset import Case, Category, EngineRecord, Split
from experiments.search_lab.harness.geometry import points, turned
from experiments.search_lab.harness.proofs import Lines, Proofs
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness.schema import ConsequenceKind, EngineLine

DEPTH, SHALLOW_DEPTH = 22, 6
SIMILAR_CP = 50  # 최선과 이만큼 안쪽이면 비슷하게 좋은 갈래로 본다
EVEN_CP = 40  # 사용자가 정한 "비슷함"의 경계(0.4폰)
TRAP_EDGE = 70  # 깊게 보면 "조금 유리" 구간에 확실히 들어가는 값
MAX_LABELS = 8  # 정답이 이보다 많으면 아무 칸이나 말해도 맞게 되므로 문항으로 쓰지 않는다
PRESSURE_MOTIFS = frozenset({"배터리", "수비 과부하", "캐슬링 차단"})
SIDES = {"white": chess.WHITE, "black": chess.BLACK}


# --- Stockfish로 재기 ------------------------------------------------------------------


def measure(engine: Engine, fen: str, *, depth: int = DEPTH) -> EngineRecord:
    board = chess.Board(fen)
    found = engine.lines(fen, depth=depth, multipv=3)
    best, sign = found[0], 1 if board.turn else -1
    side = best.cp > 0
    threat: list[str] = []
    cost: int | None = None
    if board.turn != side:
        if not board.is_check() and turned(board, side).is_valid():
            threat = _first(engine.lines(turned(board, side).fen(), depth=depth - 4))
        castled = []
        for move in [m for m in board.legal_moves if board.is_castling(m)]:
            view = board.copy(stack=False)
            view.push(move)
            castled.append(sign * (best.cp - engine.lines(view.fen(), depth=depth - 4)[0].cp))
        cost = min(castled, default=None)
    close = [x for x in found[1:] if abs(x.cp - best.cp) <= SIMILAR_CP and x.mate_in is None]
    return EngineRecord(
        engine=engine.name,
        depth=depth,
        eval_cp=best.cp,
        mate_in=best.mate_in,
        pv=best.pv,
        second_cp=found[1].cp if len(found) > 1 else None,
        shallow_cp=engine.lines(fen, depth=SHALLOW_DEPTH)[0].cp,
        others=[x.pv for x in close],
        threat=threat,
        castling_cost=cost,
    )


def _first(found: Sequence[EngineLine]) -> list[str]:
    return found[0].pv if found else []


def labels(fen: str, record: EngineRecord) -> Proofs:
    lines = Lines(
        main=record.pv,
        cp=record.eval_cp,
        mate_in=record.mate_in,
        others=record.others,
        threat=record.threat,
        castling_cost=record.castling_cost,
    )
    return proofs.prove(chess.Board(fen), record.eval_cp > 0, lines, horizon=proofs.TACTIC_PLIES)


# --- 유형의 조건 -----------------------------------------------------------------------


def gate(category: Category, fen: str, record: EngineRecord) -> list[str]:
    """이 국면이 유형의 정의를 어기는 점. 라벨과 상관없이 판과 평가만 본다."""
    board, side = chess.Board(fen), record.eval_cp > 0
    ahead = abs(record.eval_cp)
    lead = points(board, side) - points(board, not side)
    steps = proofs.walk(board, record.pv)
    gained = proofs.payoff(board, steps, side)
    proof = labels(fen, record)
    wrong: list[str] = []

    def need(ok: bool, why: str) -> None:
        if not ok:
            wrong.append(why)

    match category:
        case Category.TACTICAL:
            need(board.turn == side, "전술을 쓸 쪽이 둘 차례가 아님")
            if record.mate_in is not None:
                need(2 <= abs(record.mate_in) <= 5, f"{abs(record.mate_in)}수 메이트")
                need(lead <= 3, f"이미 기물이 {lead}점 앞섬")
            else:
                need(gained is not None and 3 <= gained <= proofs.TACTIC_PLIES, f"이득을 보는 때: {gained}반수")
                need(ahead >= 200, f"이득을 보고도 {ahead}cp")
                need(lead <= 1, f"이미 기물이 {lead}점 앞섬")
                gap = 10_000 if record.second_cp is None else abs(record.eval_cp - record.second_cp)
                need(gap >= 100, f"다른 수도 비슷하게 좋음({gap}cp)")
        case Category.QUIET:
            need(record.mate_in is None, "메이트가 있음")
            need(proofs.QUIET_EDGE <= ahead <= 450, f"우세가 {ahead}cp")
            need(lead == 0, f"기물 차이 {lead}점")
            need(not board.is_check(), "체크 상태")
            early = steps[: proofs.QUIET_PLIES]
            need(len(early) == proofs.QUIET_PLIES, "수순이 4수보다 짧음")
            need(gained is None or gained > proofs.TACTIC_PLIES, f"{gained}반수에 기물 이득")
            final = proofs.settled_lead(early[-1].after, side) if early else 0
            pawn = proofs.payoff(board, steps, side, gain=1)
            need(abs(final) <= 1, f"4수 뒤 기물 손익 {final:+d}점")
            need(pawn is None or pawn > proofs.QUIET_PLIES, f"{pawn}반수에 폰 이득")
            need(not {"킹 공격", "캐슬링 차단"} & set(proof.motifs), "킹을 직접 노리는 국면")
            lasting = [why for reasons in proof.targets.values() for why in set(reasons) & proofs.LASTING]
            firm = {"breach_forecast", "escape_denied", "active_power_gap"} & set(proof.consequences)
            need("positional_bind" in proof.consequences, "몇 수 안에 바뀌지 않는 약점이 없음")
            need(len(lasting) >= 2 or bool(firm), "근거가 약점 하나뿐임")
        case Category.PRESSURE:
            officers = sum(len(board.pieces(k, c)) for k in proofs.OFFICERS for c in chess.COLORS)
            need(officers >= 9 and chess.popcount(board.queens) >= 2, "중반이 아님")
            need(record.mate_in is None and 100 <= ahead <= 700, f"우세가 {ahead}cp")
            need(lead <= 1, f"이미 기물이 {lead}점 앞섬")
            motifs = set(proof.motifs)
            need(bool(motifs & PRESSURE_MOTIFS), f"배터리·과부하·캐슬링 차단이 없음({sorted(motifs)})")
            need(len(proof.targets) >= 2, "압박받는 곳이 하나뿐임")
            need(gained is None or gained > proofs.QUIET_PLIES, f"{gained}반수에 기물 이득")
            need(
                bool({"breach_forecast", "escape_denied"} & set(proof.consequences)),
                "압박이 이어질 결과를 증명할 수 없음",
            )
        case Category.TRAP:
            need(record.mate_in is None and ahead >= TRAP_EDGE, f"기운 정도가 {ahead}cp")
            shallow = record.shallow_cp if side else -record.shallow_cp
            need(shallow < EVEN_CP, f"얕은 탐색에서도 {shallow}cp로 보임")
            need(lead == 0, f"기물 차이 {lead}점")
            need(len(steps) >= proofs.TRAP_PLIES, f"수순이 {len(steps)}반수뿐임")
            for why in _short_gains(board, side, steps, record.threat):
                need(False, why)
            need(proofs.promotion(steps[: proofs.TRAP_PLIES], side) is None, "8수 안에 승격")
            edges = proofs.static_edges(board, side)
            need(not edges, f"정적 근거가 있음: {', '.join(edges)}")
            # 8수 넘게 이어야 나오는 이득은 이 유형의 정의 그대로이므로 결과로 치지 않는다
            shown = {k: v for k, v in proof.consequences.items() if k != "material_or_promotion"}
            need(not shown, f"증명되는 결과가 있음: {', '.join(shown.values())}")
    if category is not Category.TRAP:
        need(1 <= len(proof.targets) <= MAX_LABELS, f"타깃 {len(proof.targets)}개")
        need(1 <= len(proof.culprits) <= MAX_LABELS, f"범인 기물 {len(proof.culprits)}개")
        need(bool(proof.consequences), "증명되는 결과가 없음")
    return wrong


def _short_gains(board: chess.Board, side: chess.Color, steps: Sequence[proofs.Step], threat: Sequence[str]) -> list[str]:
    """함정 국면에 있으면 안 되는 짧은 이득. 잠깐이라도 2점을 벌거나, 4수 안에 1점을 굳히거나, 위협이 있는 것."""
    near = steps[: proofs.TRAP_PLIES]
    flash = [s.ply for s in near if not s.after.is_check() and proofs.settled_lead(s.after, side) >= 2]
    pawn = proofs.payoff(board, steps, side, gain=1)
    rest = turned(board, side)
    idle = proofs.payoff(rest, proofs.walk(rest, threat), side) if threat else None
    return [
        *([f"{flash[0]}반수에 기물 2점 이득"] if flash else []),
        *([f"{pawn}반수에 폰 이득"] if pawn is not None and pawn <= proofs.QUIET_PLIES else []),
        *([f"쉬면 {idle}반수에 기물을 잃음"] if idle is not None and idle <= proofs.QUIET_PLIES else []),
    ]


# --- 문항 검증 -------------------------------------------------------------------------


def case_errors(case: Case, live: EngineRecord | None) -> list[str]:
    """live는 지금 Stockfish로 다시 잰 값. None이면 저장한 값만으로 확인한다."""
    board = chess.Board(case.fen)
    if not board.is_valid() or board.is_game_over():
        return [f"합법적인 진행 중 국면이 아님: {board.status()!r}"]
    errors = [f"저장한 값: {e}" for e in gate(case.category, case.fen, case.engine)]
    trap = case.category is Category.TRAP
    if (case.expected_mode == "dynamic_line_only") != trap:
        errors.append(f"유형과 정답 모드가 맞지 않음: {case.expected_mode}")
    if SIDES[case.favored_side] != (case.engine.eval_cp > 0):
        errors.append("유리한 쪽이 평가와 반대")

    proof = labels(case.fen, case.engine)
    kinds: tuple[ConsequenceKind, ...] = get_args(ConsequenceKind)
    expected: tuple[list[str], list[str], list[str]] = (
        ([], [], [])
        if trap
        else (
            proofs.ranked(proof.targets, MAX_LABELS),
            proofs.ranked(proof.culprits, MAX_LABELS),
            [k for k in kinds if k in proof.consequences],
        )
    )
    stored: tuple[list[str], list[str], list[str]] = (case.valid_target_squares, case.valid_culprit_pieces, list(case.expected_consequence_types))
    for title, said, real in zip(("타깃", "범인 기물", "결과"), stored, expected, strict=True):
        if set(said) != set(real):
            errors.append(f"{title} 라벨 {said}이(가) 증명되는 {real}과(와) 다름")
    if live is not None:
        errors += [f"다시 잰 값: {e}" for e in _live_errors(case, live)]
    return errors


def _live_errors(case: Case, live: EngineRecord) -> list[str]:
    """수순은 엔진 버전마다 다를 수 있으므로, 유리한 쪽과 크기, 메이트 여부만 다시 견준다."""
    ahead = live.eval_cp if case.favored_side == "white" else -live.eval_cp
    floor = {Category.TACTICAL: 200, Category.QUIET: 100, Category.PRESSURE: 80, Category.TRAP: 50}
    errors = []
    if ahead < floor[case.category]:
        errors.append(f"유리한 쪽의 우세가 {ahead}cp뿐임")
    if case.engine.mate_in is not None and live.mate_in is None:
        errors.append("강제 메이트가 아님")
    return errors


def split_errors(banks: dict[Split, Sequence[Case]]) -> list[str]:
    errors = []
    everything = [case for cases in banks.values() for case in cases]
    for title, keys in (
        ("id", [c.id for c in everything]),
        ("국면", [" ".join(c.fen.split()[:4]) for c in everything]),
    ):
        errors += [f"겹치는 {title}: {k}" for k, n in Counter(keys).items() if n > 1]
    games = {split: {c.source for c in cases if c.source.startswith("selfplay")} for split, cases in banks.items()}
    errors += [f"dev와 holdout에 나뉜 대국: {g}" for g in sorted(games["dev"] & games["holdout"])]
    for split, cases in banks.items():
        counts = Counter(c.category for c in cases)
        if max(counts[k] for k in Category) - min(counts[k] for k in Category) > 1:
            errors.append(f"{split}의 유형이 고르지 않음: {dict(counts)}")
    share = len(banks["dev"]) / max(1, len(everything))
    if not 0.68 <= share <= 0.72:
        errors.append(f"dev 비율이 {share:.0%}")
    return errors


def _check(case: Case) -> tuple[str, list[str]]:
    with Engine(hash_mb=128) as engine:
        best = engine.lines(case.fen, depth=DEPTH)[0]
    live = case.engine.model_copy(update={"eval_cp": best.cp, "mate_in": best.mate_in, "pv": best.pv})
    return case.id, case_errors(case, live)


def read(split: Split) -> tuple[Case, ...]:
    raw = json.loads(dataset.path_of(split).read_text(encoding="utf-8"))
    return tuple(Case.model_validate(item) for item in raw["cases"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="문제은행 전수 검증")
    parser.add_argument("--lock", action="store_true", help="오류가 없으면 manifest.json을 새로 적는다")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    splits: tuple[Split, ...] = get_args(Split)
    banks: dict[Split, Sequence[Case]] = {split: read(split) for split in splits}
    errors = split_errors(banks)
    everything = [case for cases in banks.values() for case in cases]
    with ProcessPoolExecutor(args.workers) as pool:
        for case_id, found in pool.map(_check, everything):
            errors += [f"{case_id}: {e}" for e in found]
    _print_counts(banks)
    for error in errors:
        print(f"오류 {error}", file=sys.stderr)
    print(f"{len(everything)}문항, 오류 {len(errors)}건 (깊이 {DEPTH})")
    if errors:
        return 1
    if args.lock:
        lock(banks)
    return 0


def lock(banks: dict[Split, Sequence[Case]]) -> None:
    content = {
        "sha256": {split: dataset.digest(split) for split in banks},
        "counts": {
            split: dict(Counter(case.category.value for case in cases)) for split, cases in banks.items()
        },
    }
    dataset.MANIFEST.write_text(json.dumps(content, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _print_counts(banks: dict[Split, Sequence[Case]]) -> None:
    for split, cases in banks.items():
        counts = Counter(case.category for case in cases)
        print(f"{split}: " + ", ".join(f"{k.value} {counts[k]}" for k in Category))


if __name__ == "__main__":
    raise SystemExit(main())
