"""원인의 종류마다 연습 문항에서 실제로 까닭이었던 횟수를 센다. 결과는 strategies/trust.json이고 R7이 읽는다.

모의고사와 최종 시험은 쓰지 않는다. 문항마다 정답을 외우는 것이 아니라 종류별 비율만 남는다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from dataclasses import replace

from experiments.search_lab.harness import scorer
from experiments.search_lab.harness.dataset import Case
from experiments.search_lab.harness.schema import EngineLine
from experiments.search_lab.loop.bench import V2, RememberingEngine, questions
from experiments.search_lab.strategies import r7_evolved as r7
from experiments.search_lab.strategies.common import Scene, build, follow
from experiments.search_lab.strategies.r1_forward_trajectory import payoff_claim

STAYS = 0.6  # 이보다 덜 남는 원인은 어차피 말하지 않으므로 세지 않는다
NO_COST = scorer.Usage(0.0, 0, 0)


class _Free:
    """비용을 재지 않는 자원."""

    def __init__(self, engine: RememberingEngine) -> None:
        self._engine = engine

    def analyse(self, fen: str, *, depth: int = 12, multipv: int = 1) -> list[EngineLine]:
        return self._engine.lines(fen, depth=depth, multipv=multipv)

    def count_lut(self, calls: int = 1) -> None: ...


def tally(cases: Iterable[Case], engine: RememberingEngine, params: dict[str, float]) -> dict[str, list[int]]:
    counts: dict[str, list[int]] = {}
    for case in cases:
        scene = Scene(case.fen, _Free(engine), params)
        scene.ask(scene.knobs.depth)
        if scene.edge < scene.knobs.min_eval:
            continue
        walk = follow(scene.board, scene.lines[0].pv, scene.leader, scene.knobs)
        if payoff_claim(scene, walk):
            continue
        for one, kind, stays in r7.standing_causes(scene, walk):
            if stays < STAYS:
                continue
            said = build(scene, replace(one.claim(1.0), anchor=1.0))
            right = scorer.score_case(case, said, NO_COST).outcome is scorer.Outcome.CORRECT
            seen = counts.setdefault(kind, [0, 0])
            seen[0] += right
            seen[1] += 1
    return dict(sorted(counts.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description="원인의 종류마다 맞은 비율을 다시 센다")
    parser.add_argument("--params-json", default="{}")
    parser.add_argument("--skip", nargs="*", default=[], help="이 글자로 시작하는 id는 세지 않는다. 확인용으로 남겨 둘 때 쓴다")
    args = parser.parse_args()
    cases = [c for c in questions(V2) if not c.id.startswith(tuple(args.skip))]
    with RememberingEngine() as engine:
        counts = tally(cases, engine, json.loads(args.params_json))
        engine.save()
    r7.TRUST.write_text(json.dumps(counts, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for kind, (hits, seen) in counts.items():
        print(f"{kind:28} {hits:3}/{seen:<3} {(hits + r7.PRIOR_HITS) / (seen + r7.PRIOR):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
