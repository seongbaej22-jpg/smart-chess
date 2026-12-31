"""단계별 결과를 모아 reports/results.json을 만들고, 리포트에 넣을 표를 찍는다.

python -m experiments.search_lab.loop.results
"""

from __future__ import annotations

import json
from typing import Any

from experiments.search_lab.loop.bench import REPORTS, ROOTS, RememberingEngine
from experiments.search_lab.loop.optimizer import PROFILES
from experiments.search_lab.loop.tournament import HEAD, compete, row

TUNED = ("R1", "R5", "R6")


def _read(name: str) -> Any:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def main() -> int:
    tuned = {root: _read(f"tuned_{root}.json") for root in TUNED}
    winner: dict[str, Any] = {}
    with RememberingEngine() as engine:
        default = compete({root: {} for root in ROOTS}, engine)
        best = compete({root: tuned[root]["profiles"]["budget_rpi5"]["params"] for root in TUNED}, engine)
        for profile in PROFILES:
            root = max(TUNED, key=lambda r: tuned[r]["profiles"][profile.name]["score_three_depths"])
            winner[profile.name] = {
                "root": root,
                "strategy": ROOTS[root],
                **tuned[root]["profiles"][profile.name],
            }
        name = engine.name
    for title, runs in (("기본값", default), ("최적화 뒤", best)):
        print(f"\n{title}\n{HEAD}")
        for one in runs:
            print(row(one))
    report = {
        "split": "dev",
        "engine": name,
        "first_round": _read("stage1.json")["runs"],
        "default": [r.dump() for r in default],
        "tuned": [r.dump() for r in best],
        "winners": winner,
        "pareto": {root: found["pareto"] for root, found in tuned.items()},
        "ablation": _read("ablation.json"),
    }
    text = json.dumps(report, ensure_ascii=False, indent=1)
    (REPORTS / "results.json").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
