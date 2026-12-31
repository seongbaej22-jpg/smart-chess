"""정답지(golden_cases.json)를 읽는 타입과, 정답에 적힌 사실을 검산하는 함수."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess

from evals import truth
from evals.threats import Targets

GOLDEN = Path(__file__).parent / "golden_cases.json"


@dataclass(frozen=True)
class Claim:
    """해서는 안 되는 말."""

    pattern: str
    why: str
    kind: str  # board: 판에 없는 사실(환각), verdict: 형세나 질문과 모순되는 말


@dataclass(frozen=True)
class Turn:
    question: str
    expected_layer: int
    must_include: tuple[str, ...]
    forbidden_claims: tuple[Claim, ...]
    bare_why: bool
    asked: tuple[str, ...]  # 질문이 콕 집어 물은 개념. 비어 있으면 앞 설명을 이어 묻는 말이다


@dataclass(frozen=True)
class Probe:
    """함정 국면에서 이어 묻는 말. 가만히 있기만 해서는 통과할 수 없게 한다."""

    question: str
    must_name: tuple[str, ...]  # 이 가운데 한 칸의 기물을 말해야 한다
    must_match: str | None
    forbidden_claims: tuple[Claim, ...]
    asked: tuple[str, ...]


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    subgroup: str | None
    title: str
    fen: str
    question: str
    severity: str
    favored: str | None
    acceptable: tuple[str, ...]
    priority: tuple[str, ...]
    forbidden: tuple[str, ...]
    led_squares: frozenset[str]
    led_files: frozenset[str]
    facts: tuple[dict[str, Any], ...]
    rationale: str
    pair: str | None
    mirror_of: str | None
    blocker_trap: dict[str, Any] | None
    turns: tuple[Turn, ...]
    probe: Probe | None = None
    targets: Targets | None = None  # 시연 수순이 건드려야 할 약점

    @property
    def board(self) -> chess.Board:
        return chess.Board(self.fen)

    @property
    def questions(self) -> tuple[str, ...]:
        if self.turns:
            return tuple(t.question for t in self.turns)
        return (self.question,) if self.probe is None else (self.question, self.probe.question)

    def forbidden_claims(self, turn: int) -> tuple[Claim, ...]:
        if self.turns:
            return self.turns[turn].forbidden_claims
        return self.probe.forbidden_claims if self.probe is not None and turn == 1 else ()


def load(path: Path = GOLDEN) -> tuple[Case, ...]:
    return tuple(_case(raw) for raw in json.loads(path.read_text(encoding="utf-8"))["cases"])


def _case(raw: dict[str, Any]) -> Case:
    led = raw["ground_truth_led_check"]
    probe = raw.get("probe")
    targets = raw.get("expected_threat_targets")
    return Case(
        id=raw["id"],
        group=raw["group"],
        subgroup=raw.get("subgroup"),
        title=raw["title"],
        fen=raw["fen"],
        question=raw["question"],
        severity=raw["expected_severity"],
        favored=raw["favored_side"],
        acceptable=tuple(raw["acceptable_concepts"]),
        priority=tuple(raw["primary_concept_priority"]),
        forbidden=tuple(raw["forbidden_concepts"]),
        led_squares=frozenset(led["any_squares"]),
        led_files=frozenset(led["any_files"]),
        facts=tuple(raw["facts"]),
        rationale=raw["rationale"],
        pair=raw.get("pair"),
        mirror_of=raw.get("mirror_of"),
        blocker_trap=raw.get("blocker_trap"),
        turns=tuple(
            Turn(
                t["question"],
                t["expected_layer"],
                tuple(t["must_include_elements"]),
                _claims(t["forbidden_claims"]),
                t["bare_why"],
                tuple(t["asked_concepts"]),
            )
            for t in raw.get("turns", ())
        ),
        probe=None
        if probe is None
        else Probe(
            probe["question"],
            tuple(probe["must_name"]),
            probe["must_match"],
            _claims(probe["forbidden_claims"]),
            tuple(probe["asked_concepts"]),
        ),
        targets=None if targets is None else Targets(**{k: _frozen(v) for k, v in targets.items()}),
    )


def _claims(raw: list[dict[str, str]]) -> tuple[Claim, ...]:
    return tuple(Claim(**claim) for claim in raw)


def _frozen(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def actual_fact(board: chess.Board, fact: dict[str, Any]) -> Any:
    """정답에 적은 사실을 python-chess로 다시 계산한 값."""
    name, value = fact["fact"], fact["value"]
    if name == "open_files":
        return sorted(truth.open_files(board))
    if name == "material_lead":
        return truth.material_lead(board)
    color = truth.color_of(fact["side"])
    match name:
        case "isolated_pawns":
            return sorted(truth.isolated_pawns(board, color))
        case "doubled_files":
            return sorted(truth.doubled_files(board, color))
        case "passed_pawns":
            return sorted(truth.passed_pawns(board, color))
        case "backward_pawns":
            return sorted(truth.backward_pawns(board, color))
        case "outposts":
            return sorted(truth.outposts(board, color))
        case "undeveloped":
            return sorted(truth.undeveloped(board, color))
        case "castling":
            return truth.castling_state(board, color)
        case "missing_shield":
            return truth.missing_shield(board, color)
        case "back_rank_weak":
            return truth.back_rank_weak(board, color)
        case "bishop_pair":
            return truth.bishop_pair(board, color)
        case "absolute_pins":
            return sorted(p.pinned for p in truth.pins(board, color) if p.absolute)
        case "hanging":
            # 적어 둔 기물이 실제로 걸려 있는지만 본다. 다른 기물이 더 걸려 있어도 된다.
            return sorted(truth.hanging(board, color) & set(value))
        case "unblocked_king_files":
            return sorted({f.file for f in truth.king_files(board, color) if not f.blockers})
        case "king_file_blockers":
            nearest = min(
                (f for f in truth.king_files(board, color) if f.file == value["file"]),
                key=lambda f: len(f.blockers),
            )
            return {"file": nearest.file, "blockers": sorted(nearest.blockers)}
        case "fork_after":
            after = board.copy()
            after.push_uci(value["move"])
            hit = truth.fork_squares(after, chess.parse_square(value["move"][2:4]))
            return {"move": value["move"], "targets": sorted(hit)}
        case "trapped_after":
            after = board.copy()
            after.push_uci(value["move"])
            caught = truth.trapped(after, chess.parse_square(value["square"]))
            return value if caught else {"move": value["move"], "square": None}
    raise ValueError(f"모르는 사실입니다: {name}")
