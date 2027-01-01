"""두 엔진으로 따로 잰 결과가 같은 국면만 골라 문항으로 만들고, 연습용과 봉인용으로 나눈다.

    python -m evals_cause.items --positions sf16.jsonl sf19.jsonl --tactics tactics16.jsonl tactics19.jsonl \\
        --keep evals_cause/practice.json --key /저장소/밖/열쇠

    python -m evals_cause.items --positions level16.jsonl level19.jsonl --extend --key /저장소/밖/열쇠

--extend는 아직 쓰지 않은 봉인용에 새 국면을 모두 더한다. 봉인용은 무엇이 들어갔는지 화면에도 적지 않고 개수만 적는다.

핵심 원인이 "있다"와 "없다"의 경계에 걸친 판은 정답이 흔들리므로 문항으로 쓰지 않는다.
기물 수가 다른데 똑같이 맞춰 볼 방법이 없던 판도 기물 차이의 값을 모르므로 뺀다. 크게 이긴 판은 무엇 하나를 바꿔도 여전히 이기므로, 핵심 원인이 "없다"는 정답으로도 쓰지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

import chess

from evals_cause.edits import VALUE
from evals_cause.grade import Item, heart, tested
from evals_cause.grade_tactics import TacticItem
from evals_cause.measure import Measured
from evals_cause.puzzles import Found
from evals_cause.puzzles import load as load_tactics
from evals_cause.sealed import SEALED, open_sealed
from evals_cause.score import Bundle, practice
from evals_cause.survey import Surveyed, load
from evals_cause.tactics import Kind
from evals_cause.vault import new_key, seal

WON_CP = 600
FADED = 0.5  # 조건을 없애면 핵심 원인의 값이 절반 넘게 줄어야 쌍둥이로 쓴다
HERE = Path(__file__).parent


def is_complete(gold: Measured) -> bool:
    board = chess.Board(gold.fen)
    white, black = (
        sum(VALUE[kind] * len(board.pieces(kind, side)) for kind in chess.PIECE_TYPES) for side in chess.COLORS
    )
    ahead = white - black if gold.leader == "white" else black - white
    return ahead < 1 or "material" in tested(gold.fen, gold.leader)


def agree(first: Measured, second: Measured) -> bool:
    if first.leader != second.leader:
        return False
    if first.core is None or second.core is None:
        return first.verdict is second.verdict and first.lead_cp <= WON_CP
    return first.core.id in heart(second)[0] and second.core.id in heart(first)[0]


def twin_of(gold: Measured) -> str | None:
    core = gold.core
    if core is None:
        return None
    faded = [k for k in gold.ties if k.a == core.id and k.overlap >= FADED * k.effect_a]
    return max(faded, key=lambda k: k.overlap).without_b if faded else None


def settle(first: list[Surveyed], second: list[Surveyed]) -> list[Item]:
    again = {s.id: s.measured for s in second}
    items = []
    for row in sorted(first, key=lambda s: s.id):
        gold, check = row.measured, again.get(row.id)
        if gold is not None and check is not None and is_complete(gold) and agree(gold, check):
            items.append(Item(id=row.id, source=row.source, fen=gold.fen, gold=gold, twin=twin_of(gold)))
    return items


def settle_tactics(first: list[Found], second: list[Found]) -> list[TacticItem]:
    again = {f.puzzle.id: f.tactic for f in second}
    items = []
    for found in first:
        gold, check = found.tactic, again.get(found.puzzle.id)
        if gold is None or check is None or not (gold.is_real and check.is_real):
            continue
        board = chess.Board(found.puzzle.fen)
        if gold.played:
            board.push_uci(gold.move)
        items.append(TacticItem(id=f"lichess-{found.puzzle.id}", source="lichess", fen=board.fen(), gold=gold))
    return items


def split(items: list[Item], tactics: list[TacticItem], sealed: int, seed: int) -> tuple[Bundle, Bundle]:
    """봉인용으로 국면 sealed개와, 전술을 종류마다 반씩 무작위로 떼어 둔다."""
    random = Random(seed)
    hidden = {i.id for i in random.sample(items, sealed)}
    for kind in Kind:
        same = [t.id for t in tactics if t.gold.kind is kind]
        hidden |= set(random.sample(same, len(same) // 2))
    shown, kept = (
        Bundle(
            items=tuple(i for i in items if (i.id in hidden) is is_hidden),
            tactics=tuple(t for t in tactics if (t.id in hidden) is is_hidden),
        )
        for is_hidden in (False, True)
    )
    return shown, kept


def describe(bundle: Bundle) -> str:
    core = [i.gold.core.kind for i in bundle.items if i.gold.core]
    kinds = [t.gold.kind.value for t in bundle.tactics]
    return (
        f"기물 차이 {core.count('material')}, 자리와 구조 {len(core) - core.count('material')}, "
        f"뚜렷하지 않음 {len(bundle.items) - len(core)}, 전술 {len(kinds)}"
        f"({', '.join(f'{k.value} {kinds.count(k.value)}' for k in Kind)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, nargs=2, required=True, help="두 엔진의 survey 결과")
    parser.add_argument("--tactics", type=Path, nargs=2, help="두 엔진의 puzzles 결과")
    parser.add_argument("--keep", type=Path, help="그대로 연습용에 남길 지금의 practice.json")
    parser.add_argument("--sealed", type=int, default=36, help="봉인할 국면 수")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--extend", action="store_true", help="있는 봉인용에 더하기")
    parser.add_argument("--key", type=Path, required=True, help="열쇠를 적을(더할 때는 읽을) 곳. 저장소 밖이어야 한다")
    args = parser.parse_args()
    if HERE in args.key.resolve().parents:
        raise SystemExit("열쇠는 저장소 밖에 적어 주세요.")
    first, second = (load(p) for p in args.positions)
    if args.extend:
        old, _ = open_sealed(args.key)
        taken = {i.id for i in (*old.items, *practice().items)}
        new = tuple(i for i in settle(first, second) if i.id not in taken)
        kept = Bundle(items=old.items + new, tactics=old.tactics)
        SEALED.write_text(seal(kept.model_dump_json(), args.key.read_text(encoding="utf-8")), encoding="utf-8")
        print(f"봉인용: {describe(kept)}")
        return
    if not args.tactics:
        parser.error("처음 만들 때는 --tactics도 필요합니다.")
    shown, kept = split(
        settle(first, second), settle_tactics(*(load_tactics(p) for p in args.tactics)), args.sealed, args.seed
    )
    if args.keep:
        old = Bundle.model_validate_json(args.keep.read_bytes())
        shown = Bundle(items=old.items + shown.items, tactics=old.tactics + shown.tactics)
    (HERE / "practice.json").write_text(shown.model_dump_json(indent=1), encoding="utf-8")
    key = new_key()
    args.key.write_text(key, encoding="utf-8")
    SEALED.write_text(seal(kept.model_dump_json(), key), encoding="utf-8")
    print(f"연습용: {describe(shown)}\n봉인용: {describe(kept)}")


if __name__ == "__main__":
    main()
