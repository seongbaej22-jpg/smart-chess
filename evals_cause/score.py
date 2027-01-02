"""한 벌의 문항(자리와 구조, 전술)을 모두 채점해 종합 점수를 낸다.

- 뚜렷한 판: 기물 차이, 자리와 구조, 전술이 까닭인 판의 평균을 같은 무게로 평균 낸다. 문항 수가 달라도 견줄 수 있다.
- 종합: 뚜렷한 판과 뚜렷하지 않은 판 가운데 낮은 쪽. 늘 기권하거나 늘 단정하는 코치가 한쪽 점수로 다른 쪽을
  가리지 못하게 한다.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from evals_cause.coach import Answer
from evals_cause.grade import Item, Report, report
from evals_cause.grade_tactics import TacticItem, TacticReport, report_tactics
from evals_cause.measure import Record


class Bundle(Record):
    items: tuple[Item, ...]
    tactics: tuple[TacticItem, ...]

    def questions(self) -> dict[str, str]:
        """물을 국면. 이름 뒤에 ~가 붙은 것은 조건이나 전술만 없앤 쌍둥이다."""
        fens = {i.id: i.fen for i in self.items} | {i.id: i.fen for i in self.tactics}
        fens |= {f"{i.id}~": i.twin for i in self.items if i.twin}
        return fens | {f"{i.id}~": i.gold.without for i in self.tactics if i.gold.without}


class Result(Record):
    total: float
    clear: float
    unclear: float
    material: float
    placement: float
    tactic: float
    positions: Report
    tactics: TacticReport


def score(bundle: Bundle, answers: Mapping[str, Answer]) -> Result:
    twins = {key[:-1]: answer for key, answer in answers.items() if key.endswith("~")}
    positions = report(bundle.items, answers, twins)
    tactics = report_tactics(bundle.tactics, answers, twins)
    clear = round((positions.material + positions.placement + tactics.score) / 3, 1)
    return Result(
        total=min(clear, positions.unclear),
        clear=clear,
        unclear=positions.unclear,
        material=positions.material,
        placement=positions.placement,
        tactic=tactics.score,
        positions=positions,
        tactics=tactics,
    )


def practice(folder: Path = Path(__file__).parent) -> Bundle:
    return Bundle.model_validate_json((folder / "practice.json").read_bytes())
