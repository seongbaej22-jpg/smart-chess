"""우승 전략의 부품을 하나씩 끄거나 더해 dev 점수가 어떻게 달라지는지 본다.

python -m experiments.search_lab.loop.ablation --out reports/ablation.json

한 깊이의 우연에 기대지 않도록, 고른 깊이와 그보다 하나 얕고 깊은 깊이의 평균을 함께 낸다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.search_lab.loop.bench import LAB, REPORTS, RememberingEngine, Run, run

CHANGES: dict[str, dict[str, Any]] = {
    "그대로": {},
    "깊이 합의 끄기": {"agree_step": 0},
    "합의를 두 깊이까지만": {"max_votes": 2},
    "지속성 끄기": {"persist_weight": 0.0},
    "신경망 표 반사실 더하기": {"static_cf_weight": 0.2},
    "맞물림 하한 끄기": {"min_anchor": 0.0},
    "형세 하한 끄기": {"min_eval": 0},
    "Stockfish 섭동 더하기": {"confirm_k": 2},
}


def _wrong(found: Run) -> int:
    return sum(s.points < -1 for s in found.scores)


def main() -> int:
    parser = argparse.ArgumentParser(description="우승 전략의 부품 비교 (dev 전용)")
    parser.add_argument("--root", default="R6")
    parser.add_argument("--profile", default="budget_rpi5")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    tuned = json.loads((REPORTS / f"tuned_{args.root}.json").read_text(encoding="utf-8"))
    base = tuned["profiles"][args.profile]["params"]
    rows = []
    with RememberingEngine() as engine:
        for name, change in CHANGES.items():
            params = {**base, **change}
            around = [run(args.root, {**params, "depth": params["depth"] + d}, engine) for d in (-1, 0, 1)]
            metrics = around[1].metrics
            rows.append(
                {
                    "part": name,
                    "change": change,
                    "score": metrics.total_score,
                    "score_three_depths": round(sum(r.metrics.total_score for r in around) / 3, 1),
                    "wrong": _wrong(around[1]),
                    "wrong_three_depths": sum(_wrong(r) for r in around),
                    "avg_sf_calls": metrics.avg_sf_calls,
                    "p95_python_ms": metrics.p95_python_ms,
                }
            )
            print(rows[-1])
        engine.save()
    if args.out:
        out = args.out if args.out.is_absolute() else LAB / args.out
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
