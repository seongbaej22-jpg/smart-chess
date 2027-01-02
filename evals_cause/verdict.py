"""두 결과의 차이가 진짜인지, 합격선을 정말 넘었는지 가린다. 점수만 보고 "올랐다"고 하지 않기 위해서다.

    python -m evals_cause.verdict compare 앞.json 뒤.json --tried 6    같은 문항을 푼 두 결과. tried는 이 문항으로 겨룬 방법의 수
    python -m evals_cause.verdict line 결과.json --line 0.6            통과 비율이 합격선을 넘었나

결과는 worth(outer)와 positional의 run이 --out으로 쓴 파일이다. 문항마다 통과했는지만 본다.
- 한쪽에서만 통과한 문항을 세어 부호 검정으로 견준다. 둘 다 통과하거나 둘 다 떨어진 문항은 차이를 말해 주지 않는다.
- 여러 방법을 겨뤄 가장 좋은 것을 골랐으면 우연히 좋아 보일 기회도 그만큼 많다. 그래서 확률에 겨룬 수를 곱한다.
- 방법을 고를 때 쓴 문항의 결과는 "나아짐"이 나와도 후보일 뿐이다. 처음 보는 문항에서 한 번 더 나와야 한다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from enum import StrEnum
from math import exp, fsum, lgamma, log
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

CHANCE = 0.05  # 우연으로 이만한 차이가 날 확률이 이보다 작아야 차이라고 한다
POWER = 0.8  # 정말 차이가 있을 때 알아볼 확률
MANY = 2000  # 이만큼 모아도 모자라면 더 세지 않는다


class Verdict(StrEnum):
    BETTER = "나아짐"
    SAME = "가릴 수 없음"
    WORSE = "나빠짐"


class Compared(BaseModel):
    model_config = ConfigDict(frozen=True)
    items: int
    before: int
    after: int
    up: int  # 뒤에서만 통과
    down: int  # 앞에서만 통과
    chance: float  # 둘이 똑같이 잘하는데도 이만큼 벌어질 확률. 겨룬 수를 곱한 값
    verdict: Verdict
    needed: int | None  # 지금 비율이 진짜라면, 그것을 확인하는 데 드는 문항 수


class Lined(BaseModel):
    model_config = ConfigDict(frozen=True)
    passed: int
    items: int
    low: float  # 다른 문항을 뽑았어도 나올 만한 통과 비율의 범위(95%)
    high: float
    verdict: str


def tail(hits: int, tries: int, rate: float) -> float:
    """rate로 tries번 해서 hits번 이상 맞을 확률."""
    if rate <= 0 or rate >= 1:
        return float(hits <= (tries if rate >= 1 else 0))
    # 문항이 천 개를 넘으면 조합의 수가 float에 담기지 않아 로그로 더한다
    ways = lgamma(tries + 1)
    return fsum(
        exp(ways - lgamma(k + 1) - lgamma(tries - k + 1) + k * log(rate) + (tries - k) * log(1 - rate)) for k in range(hits, tries + 1)
    )


def sign_test(up: int, down: int) -> float:
    return min(1.0, 2 * tail(max(up, down), up + down, 0.5)) if up + down else 1.0


def compare(before: Mapping[str, bool], after: Mapping[str, bool], tried: int = 1) -> Compared:
    if before.keys() != after.keys():
        raise ValueError("두 결과의 문항이 다릅니다. 같은 문항으로 잰 것끼리만 견줍니다.")
    if tried < 1:
        raise ValueError("겨룬 수는 1 이상입니다.")
    up = sum(after[i] and not before[i] for i in before)
    down = sum(before[i] and not after[i] for i in before)
    chance = min(1.0, sign_test(up, down) * tried)
    verdict = Verdict.SAME if chance >= CHANCE else Verdict.BETTER if up > down else Verdict.WORSE
    return Compared(
        items=len(before),
        before=sum(before.values()),
        after=sum(after.values()),
        up=up,
        down=down,
        chance=round(chance, 3),
        verdict=verdict,
        needed=needed(up, down, len(before)),
    )


def needed(up: int, down: int, items: int) -> int | None:
    """이 비율로 갈리는 것이 진짜일 때, 한 번 재서 알아볼 확률이 POWER가 되는 문항 수."""
    if up == down:
        return None
    share, split = max(up, down) / (up + down), (up + down) / items
    least = 0  # 이만큼 한쪽으로 갈려야 차이라고 한다. 문항이 늘면 늘 뿐 줄지 않아 이어서 센다
    for tries in range(5, MANY):
        while 2 * tail(least, tries, 0.5) >= CHANCE:
            least += 1
        if tail(least, tries, share) >= POWER:
            return round(tries / split)
    return None


def against(passed: int, items: int, line: float) -> Lined:
    """통과 비율의 범위가 합격선 위에 다 있어야 합격이다. 걸치면 문항이 모자라 모르는 것이다."""
    low, high = _range(passed, items)
    verdict = "합격" if low >= line else "불합격" if high < line else "합격선에 걸쳐 가릴 수 없음"
    return Lined(passed=passed, items=items, low=round(low, 3), high=round(high, 3), verdict=verdict)


def _range(passed: int, items: int) -> tuple[float, float]:
    def solve(ok: Any) -> float:
        a, b = 0.0, 1.0
        for _ in range(40):
            middle = (a + b) / 2
            a, b = (middle, b) if ok(middle) else (a, middle)
        return a

    half = CHANCE / 2
    low = 0.0 if passed == 0 else solve(lambda r: tail(passed, items, r) < half)
    high = 1.0 if passed == items else solve(lambda r: 1 - tail(passed + 1, items, r) >= half)
    return low, high


def passes(path: Path) -> dict[str, bool]:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return {row.get("id") or row["fen"]: bool(row["passes"]) for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    two = kinds.add_parser("compare")
    two.add_argument("before", type=Path)
    two.add_argument("after", type=Path)
    two.add_argument("--tried", type=int, required=True, help="이 문항으로 겨룬 방법의 수. 버린 것까지 센다")
    one = kinds.add_parser("line")
    one.add_argument("result", type=Path)
    one.add_argument("--line", type=float, required=True)
    args = parser.parse_args()
    if args.kind == "compare":
        got = compare(passes(args.before), passes(args.after), args.tried)
        print(f"{got.verdict}: {got.items}문항 중 {got.before} → {got.after} (뒤에서만 {got.up}, 앞에서만 {got.down}), 우연일 확률 {got.chance}")
        if got.verdict is Verdict.SAME and got.needed:
            print(f"이 비율이 진짜인지 확인하려면 문항이 {got.needed}개쯤 필요합니다.")
        elif got.verdict is Verdict.SAME and got.up != got.down:
            print(f"차이가 너무 작아, 갈린 문항을 {MANY}개 모아도 확인하기 어렵습니다.")
    else:
        found = list(passes(args.result).values())
        line = against(sum(found), len(found), args.line)
        print(f"{line.verdict}: {line.items}문항 중 {line.passed} ({line.passed / line.items:.0%}), 범위 {line.low:.0%}~{line.high:.0%}, 합격선 {args.line:.0%}")


if __name__ == "__main__":
    main()
