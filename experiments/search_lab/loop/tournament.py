"""뿌리 전략을 같은 dev 문항으로 한꺼번에 겨룬다.

python -m experiments.search_lab.loop.tournament --out reports/stage1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.search_lab.loop.bench import LAB, ROOTS, RememberingEngine, Run, run


def compete(entries: dict[str, dict[str, Any]], engine: RememberingEngine) -> list[Run]:
    found = [run(root, params, engine) for root, params in entries.items()]
    engine.save()
    return found


def row(found: Run) -> str:
    m, (low, high) = found.metrics, found.interval()
    ply = "-" if m.mean_explained_ply is None else f"{m.mean_explained_ply:.2f}"
    return (
        f"| {found.root} | {m.total_score:+.0f} ({low:+.0f}~{high:+.0f}) | {m.tactical_acc:.0%} | "
        f"{m.quiet_positional_acc:.0%} | {m.complex_pressure_acc:.0%} | {m.trap_abstention_acc:.0%} | "
        f"{m.false_positive_rate:.1%} | {m.hallucination_count} | {ply} | {m.p95_python_ms:.1f} | "
        f"{m.avg_sf_calls:.2f} | {found.engine_ms:.0f} |"
    )


HEAD = (
    "| 전략 | 총점 (95% 범위) | A 전술 | B 조용함 | C 복합 | D 기권 | 거짓 양성 | 환각 | 평균 t* | "
    "python p95 ms | SF 호출 | SF 대기 ms |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="뿌리 전략 토너먼트 (dev 전용)")
    parser.add_argument("--roots", default=",".join(ROOTS))
    parser.add_argument("--params", type=Path, help='{"R1": {...}} 꼴의 JSON 파일')
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tuned = json.loads(args.params.read_text(encoding="utf-8")) if args.params else {}
    with RememberingEngine() as engine:
        found = compete({r: tuned.get(r, {}) for r in args.roots.split(",")}, engine)
        name = engine.name
    print(HEAD)
    for one in found:
        print(row(one))
    if args.out:
        out = args.out if args.out.is_absolute() else LAB / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"engine": name, "runs": [f.dump() for f in found]}, ensure_ascii=False, indent=1)
        out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
