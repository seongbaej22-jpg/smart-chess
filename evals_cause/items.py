"""두 엔진으로 따로 잰 결과가 같은 국면만 골라 문항으로 만든다.

    python -m evals_cause.items --first sf16.jsonl --second sf19.jsonl --out evals_cause/items.json

핵심 원인이 "있다"와 "없다"의 경계에 걸친 판은 정답이 흔들리므로 문항으로 쓰지 않는다.
기물 수가 다른데 똑같이 맞춰 볼 방법이 없던 판도 기물 차이의 값을 모르므로 뺀다. 크게 이긴 판은 무엇 하나를 바꿔도 여전히 이기므로, 핵심 원인이 "없다"는 정답으로도 쓰지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import chess
from pydantic import TypeAdapter

from evals_cause.edits import VALUE
from evals_cause.grade import Item, heart, tested
from evals_cause.measure import Measured, Verdict
from evals_cause.survey import load

WON_CP = 600
FADED = 0.5  # 조건을 없애면 핵심 원인의 값이 절반 넘게 줄어야 쌍둥이로 쓴다
ITEMS = TypeAdapter(tuple[Item, ...])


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


def read(path: Path) -> tuple[Item, ...]:
    return ITEMS.validate_json(path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    again = {s.id: s.measured for s in load(args.second)}
    items = []
    for row in sorted(load(args.first), key=lambda s: s.id):
        gold, check = row.measured, again.get(row.id)
        if gold is not None and check is not None and is_complete(gold) and agree(gold, check):
            items.append(Item(id=row.id, source=row.source, fen=gold.fen, gold=gold, twin=twin_of(gold)))
    args.out.write_bytes(ITEMS.dump_json(tuple(items), indent=1))
    clear = sum(i.gold.verdict is Verdict.CORE for i in items)
    print(f"{len(items)}문항: 핵심 원인이 뚜렷한 판 {clear}, 뚜렷하지 않은 판 {len(items) - clear}")


if __name__ == "__main__":
    main()
