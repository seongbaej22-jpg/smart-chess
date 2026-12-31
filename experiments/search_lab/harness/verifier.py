"""전략이 내놓은 답에 거짓 사실이 없는지 python-chess로 다시 확인한다. 정답지는 보지 않는다."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import chess

from experiments.search_lab.harness.geometry import can_join, guards, names, xray
from experiments.search_lab.harness.schema import AnalysisResult, EvidenceItem


class ViolationKind(StrEnum):
    INVALID_SQUARE = "invalid_square"  # 체스판에 없는 좌표
    EMPTY_CULPRIT = "empty_culprit"  # 범인 기물이 있다는 칸이 비어 있음
    WRONG_ATTACKERS = "wrong_attackers"
    WRONG_DEFENDERS = "wrong_defenders"
    WRONG_XRAY = "wrong_xray"
    WRONG_POTENTIAL = "wrong_potential"
    BROKEN_LINE = "broken_line"  # explained_line이 둘 수 없는 수순이거나 t*보다 짧음


@dataclass(frozen=True)
class Violation:
    kind: ViolationKind
    detail: str


@dataclass(frozen=True)
class Verification:
    violations: tuple[Violation, ...]  # 거짓 사실. 하나라도 있으면 환각이다
    incomplete: str | None  # 원인을 설명한다면서 빠뜨린 것
    unverified: int  # t*가 미래인데 수순을 적지 않아 확인하지 못한 근거의 수

    @property
    def truthful(self) -> bool:
        return not self.violations


def verify(fen: str, result: AnalysisResult) -> Verification:
    board = chess.Board(fen)
    found = _bad_squares(result)
    for name in result.culprit_pieces:
        if name in chess.SQUARE_NAMES and board.piece_at(chess.parse_square(name)) is None:
            found.append(Violation(ViolationKind.EMPTY_CULPRIT, f"{name}에 기물이 없음"))

    unverified = 0
    then = board
    if result.explained_ply > 0:
        if result.explained_line:
            reached = _follow(board, result.explained_line, result.explained_ply)
            if isinstance(reached, Violation):
                return Verification((*found, reached), _missing(result), 0)
            then = reached
        else:
            unverified = sum(_claims_fire(item) for item in result.evidence_items)
    if not unverified:
        for item in result.evidence_items:
            found += _evidence_violations(then, item)
    return Verification(tuple(found), _missing(result), unverified)


def _missing(result: AnalysisResult) -> str | None:
    """causal_explained라면 타깃, 범인, 결과를 모두 대야 한다."""
    if result.explanation_mode != "causal_explained":
        return None
    needed = {
        "consequence_summary": result.consequence_summary,
        "primary_targets": result.primary_targets,
        "culprit_pieces": result.culprit_pieces,
    }
    empty = [name for name, value in needed.items() if not value]
    return f"비어 있음: {', '.join(empty)}" if empty else None


def _bad_squares(result: AnalysisResult) -> list[Violation]:
    places: list[tuple[str, Iterable[str]]] = [
        ("primary_targets", result.primary_targets),
        ("culprit_pieces", result.culprit_pieces),
    ]
    places += [("involved_squares", c.involved_squares) for c in result.consequence_summary]
    for item in result.evidence_items:
        target = [] if item.target_square is None else [item.target_square]
        places += [("target_square", target), *_fire(item)]
    return [
        Violation(ViolationKind.INVALID_SQUARE, f"{field}의 {name!r}은(는) 없는 칸")
        for field, squares in places
        for name in squares
        if name not in chess.SQUARE_NAMES
    ]


def _fire(item: EvidenceItem) -> list[tuple[str, list[str]]]:
    return [
        ("attackers", item.attackers),
        ("defenders", item.defenders),
        ("xray_attackers", item.xray_attackers),
        ("potential_attackers", item.potential_attackers),
    ]


def _claims_fire(item: EvidenceItem) -> bool:
    return any(squares for _, squares in _fire(item))


def _follow(board: chess.Board, line: list[str], ply: int) -> chess.Board | Violation:
    view = board.copy(stack=False)
    if len(line) < ply:
        return Violation(ViolationKind.BROKEN_LINE, f"수순이 {len(line)}수뿐이라 t*={ply}에 닿지 않음")
    for uci in line[:ply]:
        try:
            view.push(view.parse_uci(uci))
        except ValueError:
            return Violation(ViolationKind.BROKEN_LINE, f"둘 수 없는 수 {uci}")
    return view


def _evidence_violations(board: chess.Board, item: EvidenceItem) -> list[Violation]:
    if not _claims_fire(item):
        return []
    if any(s not in chess.SQUARE_NAMES for _, squares in _fire(item) for s in squares):
        return []  # 없는 칸은 이미 적발했다
    if item.target_square is None:
        why = f"{item.concept_id}: 타깃 없이 공격이나 수비 기물을 적음"
        return [Violation(ViolationKind.WRONG_ATTACKERS, why)]
    if item.target_square not in chess.SQUARE_NAMES:
        return []
    target = chess.parse_square(item.target_square)
    side = _attacking_side(board, target, item)
    if side is None:
        why = f"{item.target_square}: 어느 쪽이 공격하는지 정할 수 없음"
        return [Violation(ViolationKind.WRONG_ATTACKERS, why)]

    found = []
    if item.attackers or item.defenders or item.xray_attackers:
        for kind, said, color in (
            (ViolationKind.WRONG_ATTACKERS, item.attackers, side),
            (ViolationKind.WRONG_DEFENDERS, item.defenders, not side),
        ):
            real, told = guards(board, target, color), _squares(said)
            if not real.must <= told <= real.may:
                why = f"{item.target_square}: 전략 {names(told)}, 실제 {names(real.must)}"
                found.append(Violation(kind, why))
    if wrong := _squares(item.xray_attackers) - xray(board, target, side):
        why = f"{item.target_square}: {names(wrong)}은(는) 막힌 줄 뒤에서 겨누지 않음"
        found.append(Violation(ViolationKind.WRONG_XRAY, why))
    idle = frozenset(
        s
        for s in _squares(item.potential_attackers)
        if board.color_at(s) != side or not can_join(board, s, target)
    )
    if idle:
        why = f"{item.target_square}: {names(idle)}은(는) 한 수로 공격에 가담할 수 없음"
        found.append(Violation(ViolationKind.WRONG_POTENTIAL, why))
    return found


def _attacking_side(
    board: chess.Board, target: chess.Square, item: EvidenceItem
) -> chess.Color | None:
    """타깃에 기물이 있으면 그 상대편, 빈칸이면 적어 낸 공격 기물의 색."""
    owner = board.color_at(target)
    if owner is not None:
        return not owner
    named = (*item.attackers, *item.xray_attackers, *item.potential_attackers)
    colors = {board.color_at(chess.parse_square(s)) for s in named}
    if not named:
        guard = {board.color_at(chess.parse_square(s)) for s in item.defenders}
        colors = {None if c is None else not c for c in guard}
    return colors.pop() if len(colors) == 1 else None


def _squares(found: Iterable[str]) -> frozenset[int]:
    return frozenset(map(chess.parse_square, found))
