"""후보를 문항으로 만들어 dev, validation, holdout으로 나누고 봉인한다. 전략은 이 파일을 보지 않는다.

한 라운드의 순서
1. mine.py로 후보를 찾는다.
2. `build check --pool P --engine <다른 버전의 Stockfish> --carry C...` : 다른 버전으로도 정답이 같은지 본다.
3. `build deal --pool P --keys K --sizes 30 15 15 --carry C...` : 통과한 문항만 무작위로 나눈다.
4. `build verify --keys K` : 세 묶음을 처음부터 다시 검증하고, 오류가 없으면 manifest.json을 적는다.

라운드 도중에 연습 문항만 더 필요하면 `build extend --pool P --keys K --prefix r1b --add 40 40 40 10`으로 dev만 늘린다.
아직 한 번도 실행하지 않은 봉인된 묶음도 `--split holdout`을 붙여 같은 열쇠로 늘릴 수 있다.
C는 dev로 넘길 지난 dev와 이미 쓴 holdout이다. 봉인된 묶음은 `build open`으로 꺼낸다.
열쇠와 후보는 저장소 밖의 폴더에만 둔다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import SystemRandom
from typing import get_args

import chess

from experiments.search_lab.harness import proofs
from experiments.search_lab.harness import validate_dataset as rules
from experiments.search_lab.harness.dataset import Case, Category, EngineRecord
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness.schema import ConsequenceKind, Contract
from experiments.search_lab.harness_v2 import dataset, ledger, vault
from experiments.search_lab.harness_v2.dataset import Split
from experiments.search_lab.harness_v2.mine import Found, outside_repository, read_pool
from experiments.search_lab.harness_v2.second_opinion import SECOND_DEPTH, disagreements

SPLITS: tuple[Split, ...] = get_args(Split)
LETTERS = dict(zip(Category, "ABCD", strict=True))
MANDATED = "사용자 지정"  # 이 출처의 문항은 늘 dev에 남긴다
SAME_PLACE = 4  # 기물이 놓인 칸이 이만큼만 다르면 같은 국면으로 본다
MATE_SHARE = 0.5  # 유형 A에서 메이트 문항이 차지할 수 있는 몫
RANDOM = SystemRandom()


# --- 다른 버전으로 확인 ----------------------------------------------------------------


class Checked(Contract):
    fen: str
    category: Category
    engine: str
    problems: list[str]


def check(pool: Path, carried: Sequence[Case], engine: str, workers: int) -> None:
    done = {(c.fen, c.category) for c in read_checked(pool)}
    old = [Found(category=c.category, fen=c.fen, game=c.source, record=c.engine) for c in carried]
    todo = [f for f in [*old, *read_pool(pool)] if (f.fen, f.category) not in done]
    with (
        ProcessPoolExecutor(workers, initializer=_use_engine, initargs=(engine,)) as jobs,
        (pool / "checked.txt").open("a", encoding="utf-8") as out,
    ):
        for result in jobs.map(_check, todo):
            out.write(result.model_dump_json() + "\n")
            out.flush()
    every = read_checked(pool)
    for kind in Category:
        mine = [c for c in every if c.category is kind]
        print(f"{kind.value}: {len(mine)}개 가운데 {sum(not c.problems for c in mine)}개가 다른 버전에서도 성립")


def read_checked(pool: Path) -> list[Checked]:
    path = pool / "checked.txt"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [Checked.model_validate_json(line) for line in lines]


def _use_engine(path: str) -> None:
    os.environ["STOCKFISH_PATH"] = path


def _check(found: Found) -> Checked:
    with Engine(hash_mb=64) as engine:
        other = rules.measure(engine, found.fen, depth=SECOND_DEPTH)
        name = engine.name
    problems = disagreements(found.category, found.fen, found.record, other)
    return Checked(fen=found.fen, category=found.category, engine=name, problems=problems)


# --- 문항 만들기 -----------------------------------------------------------------------


def make_case(case_id: str, found: Found) -> Case:
    record, trap = found.record, found.category is Category.TRAP
    white = record.eval_cp > 0
    proof = rules.labels(found.fen, record)
    kinds: tuple[ConsequenceKind, ...] = get_args(ConsequenceKind)
    return Case(
        id=case_id,
        category=found.category,
        fen=found.fen,
        title=_title(found, proof),
        source=f"selfplay:{found.game}",
        expected_mode="dynamic_line_only" if trap else "causal_explained",
        favored_side="white" if white else "black",
        valid_target_squares=[] if trap else proofs.ranked(proof.targets, rules.MAX_LABELS),
        valid_culprit_pieces=[] if trap else proofs.ranked(proof.culprits, rules.MAX_LABELS),
        expected_consequence_types=[] if trap else [k for k in kinds if k in proof.consequences],
        engine=record,
        rationale=_rationale(found, proof),
    )


def _title(found: Found, proof: proofs.Proofs) -> str:
    record = found.record
    side, pawns = "백" if record.eval_cp > 0 else "흑", f"{abs(record.eval_cp) / 100:.1f}"
    match found.category:
        case Category.TACTICAL:
            if record.mate_in is not None:
                return f"{side}의 {abs(record.mate_in)}수 메이트"
            return f"{side}이 {((proof.payoff_ply or 0) + 1) // 2}수째에 기물을 버는 전술"
        case Category.QUIET:
            return f"{side}이 {pawns}폰 앞선 조용한 우세"
        case Category.PRESSURE:
            return f"{side}의 복합 압박({', '.join(sorted(set(proof.motifs)))})"
        case Category.TRAP:
            return f"{side}이 깊게 봐야만 {pawns}폰 앞섬"


def _rationale(found: Found, proof: proofs.Proofs) -> str:
    record = found.record
    if found.category is Category.TRAP:
        shallow = record.shallow_cp if record.eval_cp > 0 else -record.shallow_cp
        return (
            f"깊이 {rules.SHALLOW_DEPTH}에서는 {shallow:+d}cp, 깊이 {record.depth}에서는 {abs(record.eval_cp):+d}cp. "
            "기물이 같고 8수 안에 기물 이득이 없으며, 정적 근거와 증명되는 결과가 없음"
        )

    def listed(marks: dict[int, list[str]]) -> str:
        names = proofs.ranked(marks, rules.MAX_LABELS)
        return "; ".join(f"{n}({', '.join(dict.fromkeys(marks[chess.parse_square(n)]))})" for n in names)

    results = "; ".join(proof.consequences.values())
    return f"타깃 {listed(proof.targets)}. 범인 {listed(proof.culprits)}. 결과 {results}"


# --- 나누기 ----------------------------------------------------------------------------


def choose(
    ready: Sequence[Found], existing: Sequence[Case], need: Mapping[Category, int]
) -> dict[Category, list[Found]]:
    """유형마다 need개를 무작위로 고른다. 모자라면 모자란 대로 돌려준다.

    이미 있는 문항(existing)과 같은 대국에서 나왔거나, 이미 있는 문항이나 서로와 거의 같은 국면은 버린다.
    """
    taken = [_places(case.fen) for case in existing]
    games = {case.source.removeprefix("selfplay:") for case in existing}
    chosen: dict[Category, list[Found]] = {kind: [] for kind in Category}
    mates = 0
    for found in RANDOM.sample(ready, len(ready)):
        mine, places = chosen[found.category], _places(found.fen)
        mate = found.category is Category.TACTICAL and found.record.mate_in is not None
        room = need[found.category]
        if len(mine) >= room or found.game in games or (mate and mates >= room * MATE_SHARE):
            continue
        if any(_differences(places, other) <= SAME_PLACE for other in taken):
            continue
        mine.append(found)
        taken.append(places)
        games.add(found.game)
        mates += mate
    return chosen


def _places(fen: str) -> dict[int, chess.Piece]:
    return chess.Board(fen).piece_map()


def _differences(one: dict[int, chess.Piece], other: dict[int, chess.Piece]) -> int:
    return sum(one.get(s) != other.get(s) for s in one.keys() | other.keys())


def deal(
    chosen: dict[Category, list[Found]], carried: Sequence[Case], sizes: Sequence[int], prefix: str
) -> dict[Split, list[Case]]:
    """세 묶음에 든 새 문항의 난도가 같도록, 고른 순서와 상관없이 다시 섞어 나눈다."""
    banks: dict[Split, list[Case]] = {"dev": list(carried), "validation": [], "holdout": []}
    held = Counter(case.category for case in carried)
    for kind, items in chosen.items():
        mixed = iter(RANDOM.sample(items, len(items)))
        for split, size in zip(SPLITS, sizes, strict=True):
            new = size - held[kind] if split == "dev" else size
            for number, found in enumerate((next(mixed) for _ in range(new)), 1):
                banks[split].append(make_case(f"{prefix}-{LETTERS[kind]}{number:02d}", found))
    return banks


def write(banks: dict[Split, list[Case]], keys: Path) -> None:
    dataset.DATASETS.mkdir(exist_ok=True)
    for split, cases in banks.items():
        key = None if split == "dev" else _fresh_key(split, keys)
        dataset.path_of(split).write_text(dataset.encode(split, cases, key), encoding="utf-8", newline="\n")


def _fresh_key(split: Split, keys: Path) -> str:
    keys.mkdir(parents=True, exist_ok=True)
    path, key = _key_path(split, keys), vault.new_key()
    if path.exists():
        raise FileExistsError(f"{path}에 이미 열쇠가 있습니다. 지난 라운드의 열쇠는 다른 폴더에 두세요.")
    path.write_text(key + "\n", encoding="utf-8")
    path.chmod(0o600)
    return key


def _key_path(split: Split, keys: Path) -> Path:
    return keys / f"{split}.key"


def unlocked(split: Split, keys: Path) -> tuple[Case, ...]:
    key = None if split == "dev" else _key_path(split, keys).read_text(encoding="utf-8").strip()
    return dataset.decode(split, dataset.path_of(split).read_text(encoding="utf-8"), key)


# --- 검증 ------------------------------------------------------------------------------


def bank_errors(banks: dict[Split, Sequence[Case]]) -> list[str]:
    everything = [case for cases in banks.values() for case in cases]
    errors = [f"{split}에 겹치는 id" for split, cases in banks.items() if len({c.id for c in cases}) < len(cases)]
    places = Counter(" ".join(c.fen.split()[:4]) for c in everything)
    errors += [f"겹치는 국면 {n}번" for n in places.values() if n > 1]
    homes: dict[str, set[Split]] = {}
    for split, cases in banks.items():
        for case in cases:
            if case.source.startswith("selfplay"):
                homes.setdefault(case.source, set()).add(split)
        counts = Counter(c.category for c in cases)
        if len({counts[k] for k in Category}) > 1 and split != "dev":
            errors.append(f"{split}의 유형이 고르지 않음: {dict(counts)}")
    return errors + ["한 대국이 여러 묶음에 나뉨" for where in homes.values() if len(where) > 1]


def verify(keys: Path, workers: int) -> list[str]:
    banks: dict[Split, Sequence[Case]] = {split: unlocked(split, keys) for split in SPLITS}
    errors = bank_errors(banks)
    flat = [(split, case) for split, cases in banks.items() for case in cases]
    with ProcessPoolExecutor(workers) as jobs:
        for (split, _), (case_id, found) in zip(flat, jobs.map(rules._check, [c for _, c in flat]), strict=True):
            errors += [f"{split} {case_id}: {e}" for e in found]
    if not errors:
        lock(banks)
    return errors


def lock(banks: dict[Split, Sequence[Case]]) -> None:
    content = {
        "sha256": {split: dataset.content_digest(cases) for split, cases in banks.items()},
        "counts": {
            split: {kind.value: sum(c.category is kind for c in cases) for kind in Category}
            for split, cases in banks.items()
        },
        "engines": sorted({c.engine.engine for cases in banks.values() for c in cases}),
    }
    text = json.dumps(content, ensure_ascii=False, indent=1) + "\n"
    dataset.MANIFEST.write_text(text, encoding="utf-8", newline="\n")


# --- 명령 ------------------------------------------------------------------------------


def ready(pool: Path) -> list[Found]:
    every = read_checked(pool)
    good = {(c.fen, c.category) for c in every} - {(c.fen, c.category) for c in every if c.problems}
    return [f for f in read_pool(pool) if (f.fen, f.category) in good]


def reject(pool: Path, fen: str, why: str) -> int:
    """사람이 보고 문항으로 맞지 않다고 판단한 후보를 뺀다."""
    kinds = {f.category for f in read_pool(pool) if f.fen == fen}
    with (pool / "checked.txt").open("a", encoding="utf-8") as out:
        for kind in kinds:
            out.write(Checked(fen=fen, category=kind, engine="사람", problems=[why]).model_dump_json() + "\n")
    return len(kinds)


def _carried(paths: Iterable[Path]) -> list[Case]:
    return [
        Case.model_validate(item)
        for path in paths
        for item in json.loads(path.read_text(encoding="utf-8"))["cases"]
    ]


def _check_all(args: argparse.Namespace) -> int:
    check(args.pool, _carried(args.carry), args.engine, args.workers)
    return 0


def _deal(args: argparse.Namespace) -> int:
    failed = {(c.fen, c.category) for c in read_checked(args.pool) if c.problems}
    every = _carried(args.carry)
    carried = [c for c in every if c.source == MANDATED or (c.fen, c.category) not in failed]
    held = Counter(c.category for c in carried)
    need = {kind: sum(args.sizes) - held[kind] for kind in Category}
    chosen = choose(ready(args.pool), carried, need)
    short = {k.value: gap for k in Category if (gap := need[k] - len(chosen[k])) > 0}
    if short:
        print(f"유형마다 {sum(args.sizes)}개가 되려면 더 필요합니다: {short}", file=sys.stderr)
        return 1
    write(deal(chosen, carried, args.sizes, args.prefix), args.keys)
    print(f"지난 문항 {len(every)}개 가운데 {len(carried)}개를 dev로 넘겼습니다.")
    return 0


def _extend(args: argparse.Namespace) -> int:
    """묶음 하나에만 새 문항을 더하고 나머지는 그대로 둔다. 다른 묶음과 겹치지 않는지 보려고 열쇠를 쓴다."""
    split: Split = args.split
    if split != "dev" and ledger.runs(split, dataset.digest(split)):
        print(f"{split}은(는) 이미 실행한 적이 있어 늘릴 수 없습니다. 새 라운드가 필요합니다.", file=sys.stderr)
        return 2
    existing = [case for each in SPLITS for case in unlocked(each, args.keys)]
    chosen = choose(ready(args.pool), existing, dict(zip(Category, args.add, strict=True)))
    old = unlocked(split, args.keys)
    new = []
    for kind, items in chosen.items():
        name = f"{args.prefix}-{LETTERS[kind]}"
        used = sum(case.id.startswith(name) for case in old)  # 같은 이름으로 여러 번 나누어 더할 수 있다
        new += [make_case(f"{name}{number:02d}", found) for number, found in enumerate(items, used + 1)]
    key = None if split == "dev" else _key_path(split, args.keys).read_text(encoding="utf-8").strip()
    text = dataset.encode(split, [*old, *new], key)
    dataset.path_of(split).write_text(text, encoding="utf-8", newline="\n")
    counts = ", ".join(f"{kind.value} {len(items)}개" for kind, items in chosen.items())
    print(f"{split}에 더함: {counts}. verify를 실행해야 쓸 수 있습니다.")
    return 0


def _verify(args: argparse.Namespace) -> int:
    errors = verify(args.keys, args.workers)
    for error in errors:
        print(f"오류 {error}", file=sys.stderr)
    print(f"오류 {len(errors)}건 (깊이 {rules.DEPTH})")
    return 1 if errors else 0


def _reject(args: argparse.Namespace) -> int:
    count = reject(args.pool, args.fen, args.why)
    print(f"후보 {count}개를 뺐습니다.")
    return 0 if count else 1


def _open(args: argparse.Namespace) -> int:
    text = dataset.encode("dev", unlocked(args.split, args.keys))
    args.out.write_text(text, encoding="utf-8", newline="\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    def outside(text: str) -> Path:
        return outside_repository(Path(text))

    parser = argparse.ArgumentParser(description="문제은행 만들기")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("check", help="다른 버전의 Stockfish로 확인")
    one.add_argument("--pool", type=outside, required=True)
    one.add_argument("--engine", required=True, help="다른 버전의 Stockfish 실행 파일")
    one.add_argument("--carry", type=Path, nargs="*", default=[], help="dev로 넘길 지난 문항")
    one.add_argument("--workers", type=int, default=2)
    two = commands.add_parser("deal", help="세 묶음으로 나누고 봉인")
    two.add_argument("--pool", type=outside, required=True)
    two.add_argument("--keys", type=outside, required=True)
    two.add_argument("--carry", type=Path, nargs="*", default=[], help="dev로 넘길 지난 문항")
    two.add_argument("--sizes", type=int, nargs=3, metavar=("DEV", "VALIDATION", "HOLDOUT"), required=True)
    two.add_argument("--prefix", default="r1", help="새 문항의 id 앞에 붙일 라운드 이름")
    six = commands.add_parser("extend", help="묶음 하나에만 새 문항을 더함")
    six.add_argument("--split", choices=SPLITS, default="dev")
    six.add_argument("--pool", type=outside, required=True)
    six.add_argument("--keys", type=outside, required=True)
    six.add_argument("--add", type=int, nargs=4, metavar=("A", "B", "C", "D"), required=True)
    six.add_argument("--prefix", required=True, help="새 문항의 id 앞에 붙일 이름")
    three = commands.add_parser("verify", help="세 묶음을 다시 검증하고 manifest.json을 적음")
    three.add_argument("--keys", type=outside, required=True)
    three.add_argument("--workers", type=int, default=4)
    four = commands.add_parser("open", help="다 쓴 묶음을 꺼냄")
    four.add_argument("--split", choices=("validation", "holdout"), required=True)
    four.add_argument("--keys", type=outside, required=True)
    four.add_argument("--out", type=outside, required=True)
    five = commands.add_parser("reject", help="사람이 보고 맞지 않는 후보를 뺌")
    five.add_argument("--pool", type=outside, required=True)
    five.add_argument("--fen", required=True)
    five.add_argument("--why", required=True)
    args = parser.parse_args(argv)
    handlers = {
        "check": _check_all,
        "reject": _reject,
        "deal": _deal,
        "extend": _extend,
        "verify": _verify,
        "open": _open,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
