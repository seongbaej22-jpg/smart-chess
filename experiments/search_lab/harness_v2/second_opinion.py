"""다른 버전의 Stockfish로도 정답이 그대로인 문항만 남긴다.

정답은 Stockfish 16의 수순으로 만든다. 그런데 전략은 다른 버전으로 돌 수도 있고, 버전이 다르면 수순도 달라진다.
그래서 다른 버전의 수순으로 정답을 처음부터 다시 만들고, 그 답을 지금 정답지로 채점했을 때 맞는지 본다.
"""

from __future__ import annotations

from experiments.search_lab.harness import validate_dataset as rules
from experiments.search_lab.harness.dataset import Category, EngineRecord
from experiments.search_lab.harness.proofs import Proofs, ranked
from experiments.search_lab.harness.scorer import on_target

SECOND_DEPTH = 18
# 다른 버전이 보아도 남아 있어야 하는 우세(cp). 1판의 재검증 기준과 같다
FLOOR = {Category.TACTICAL: 200, Category.QUIET: 100, Category.PRESSURE: 80, Category.TRAP: 50}


def disagreements(category: Category, fen: str, stored: EngineRecord, other: EngineRecord) -> list[str]:
    side = stored.eval_cp > 0
    ahead = other.eval_cp if side else -other.eval_cp
    if ahead < FLOOR[category]:
        return [f"유리한 쪽의 우세가 {ahead}cp뿐임"]
    if stored.mate_in is not None and other.mate_in is None:
        return ["강제 메이트가 아님"]
    if category is Category.TRAP:
        return _still_a_trap(fen, other, side)
    mine, theirs = _answers(rules.labels(fen, stored)), _answers(rules.labels(fen, other))
    return [
        f"{title}이(가) 다름: {mine[title]} / {theirs[title]}"
        for title in mine
        if not on_target(theirs[title], mine[title])
    ]


def _answers(proof: Proofs) -> dict[str, list[str]]:
    return {
        "타깃": ranked(proof.targets, rules.MAX_LABELS),
        "범인 기물": ranked(proof.culprits, rules.MAX_LABELS),
        "결과": list(proof.consequences),
    }


def _still_a_trap(fen: str, other: EngineRecord, side: bool) -> list[str]:
    """우세의 크기와 얕은 평가는 버전마다 눈금이 다르므로 FLOOR로만 보고, 설명할 수 없다는 점은 그대로 확인한다."""
    sign = 1 if side else -1
    level = {"eval_cp": sign * max(abs(other.eval_cp), rules.TRAP_EDGE), "shallow_cp": 0}
    wrong = rules.gate(Category.TRAP, fen, other.model_copy(update=level))
    # 얕은 재확인에서는 엔진이 수순을 짧게 끊어 적기도 한다. 8수를 다 보는 일은 저장된 수순으로 이미 했다
    return [why for why in wrong if not why.startswith("수순이")]
