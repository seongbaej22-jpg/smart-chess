"""외부 문항을 고르고, Stockfish로 확인하고, 연습용과 봉인용으로 나눈다.

    B="python -m experiments.search_lab.external.build"
    $B fetch                                   # STS를 받아 cache/에 둔다
    $B draw --puzzles lichess_db_puzzle.csv.zst --pool P
    $B check --pool P --workers 4
    $B deal --pool P --key-file K
    $B verify --key-file K --workers 4

난수의 씨앗은 남기지 않는다. 씨앗이 있으면 봉인한 문항을 다시 골라낼 수 있기 때문이다.
"""

from __future__ import annotations

import argparse
import io
import json
import secrets
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import get_args

import chess

from experiments.search_lab.external import bank, sources
from experiments.search_lab.external.bank import Question, Source, Split
from experiments.search_lab.external.sources import Found
from experiments.search_lab.harness.resources import Engine
from experiments.search_lab.harness_v2 import vault

PER_THEME: dict[Source, int] = {"sts": 10, "lichess": 8}  # 묶음마다 주제 하나에 담는 문항 수
SPARE = 2  # 확인에서 떨어질 것을 생각해 이 배수만큼 고른다
DEPTH = 18
STS_LOSS_CP = 30  # STS: 정답 수가 최선보다 이만큼 넘게 나쁘면 뺀다
STS_DECIDED_CP = 600  # STS: 이미 승부가 난 국면은 뺀다
PUZZLE_GAP_CP = 100  # 퍼즐: 정답 수가 둘째 수보다 이만큼은 좋아야 한다


def draw(puzzles: Path, pool: Path) -> None:
    rng, chosen = secrets.SystemRandom(), list[Found]()
    kinds: dict[Source, dict[str, list[Found]]] = {"sts": defaultdict(list), "lichess": defaultdict(list)}
    for found in sources.sts().values():
        kinds["sts"][found.theme].append(found)
    for found in _puzzles(puzzles):
        kinds["lichess"][found.theme].append(found)
    for source, themes in kinds.items():
        for theme, items in sorted(themes.items()):
            wanted = PER_THEME[source] * len(get_args(Split)) * SPARE
            print(f"{theme}: {len(items)}개에서 {min(wanted, len(items))}개")
            chosen += rng.sample(items, min(wanted, len(items)))
    pool.mkdir(parents=True, exist_ok=True)
    (pool / "drawn.json").write_text(json.dumps(chosen, ensure_ascii=False), encoding="utf-8")


def _puzzles(path: Path) -> list[Found]:
    import zstandard  # 문항을 새로 고를 때만 필요하다

    with path.open("rb") as packed, zstandard.ZstdDecompressor().stream_reader(packed) as plain:
        return list(sources.lichess(io.TextIOWrapper(plain, encoding="utf-8")))


def check(pool: Path, workers: int) -> None:
    drawn = [Found(*item) for item in json.loads((pool / "drawn.json").read_text(encoding="utf-8"))]
    problems = _all_problems(drawn, workers)
    good = [found for found, why in zip(drawn, problems, strict=True) if why is None]
    (pool / "good.json").write_text(json.dumps(good, ensure_ascii=False), encoding="utf-8")
    print(f"{len(drawn)}개 가운데 {len(good)}개 통과")


def _all_problems(found: Sequence[Found], workers: int) -> list[str | None]:
    with ProcessPoolExecutor(workers) as executor:
        parts = list(executor.map(_problems, [found[i::workers] for i in range(workers)]))
    return [parts[i % workers][i // workers] for i in range(len(found))]


def _problems(found: Sequence[Found]) -> list[str | None]:
    with Engine() as engine:
        return [problem(engine, item) for item in found]


def problem(engine: Engine, found: Found) -> str | None:
    """문항으로 쓸 수 없는 까닭. 없으면 None."""
    board = chess.Board(found.fen)
    if not board.is_valid() or chess.Move.from_uci(found.move) not in board.legal_moves:
        return "국면이나 정답 수가 규칙에 맞지 않음"
    if board.legal_moves.count() < 2:
        return "둘 수 있는 수가 하나뿐"
    side = 1 if board.turn else -1
    lines = engine.lines(found.fen, depth=DEPTH, multipv=2)
    best, second = side * lines[0].cp, side * lines[1].cp
    if found.theme.startswith("sts"):
        after = chess.Board(found.fen)
        after.push_uci(found.move)
        reply = engine.lines(after.fen(), depth=DEPTH - 1)
        answer = best if lines[0].pv[0] == found.move else side * reply[0].cp if reply else 0
        if abs(best) > STS_DECIDED_CP:
            return "이미 승부가 남"
        return "정답 수가 최선과 멂" if best - answer > STS_LOSS_CP else None
    if lines[0].pv[0] != found.move:
        return "정답 수가 최선이 아님"
    return "정답 수가 뚜렷하지 않음" if best - second < PUZZLE_GAP_CP else None


def deal(pool: Path, key: str) -> None:
    if any(bank.path_of(split).exists() for split in get_args(Split)):
        raise SystemExit("이미 나눈 문항이 있습니다. 새 판을 만들려면 datasets/를 먼저 비워 주세요.")
    rng, hands = secrets.SystemRandom(), {split: list[Question]() for split in get_args(Split)}
    themes: dict[str, list[Found]] = defaultdict(list)
    for item in _distinct(json.loads((pool / "good.json").read_text(encoding="utf-8"))):
        themes[item.theme].append(item)
    for theme, items in sorted(themes.items()):
        source: Source = "sts" if theme.startswith("sts") else "lichess"
        rng.shuffle(items)
        each = min(PER_THEME[source], len(items) // len(hands))
        for n, (split, hand) in enumerate(hands.items()):
            for i, found in enumerate(items[n * each : (n + 1) * each], start=1):
                name = f"{'p' if split == 'practice' else 'h'}-{theme}-{i:02d}"
                hand.append(Question(id=name, source=source, **found._asdict()))
        if each < PER_THEME[source]:
            print(f"{theme}: {each}개씩만 담음")
    bank.DATASETS.mkdir(exist_ok=True)
    for split, hand in hands.items():
        bank.path_of(split).write_text(bank.encode(split, hand, key), encoding="utf-8")
    manifest = {
        "sha256": {split: bank.digest(hand) for split, hand in hands.items()},
        "counts": {
            split: {source: sum(q.source == source for q in hand) for source in get_args(Source)}
            for split, hand in hands.items()
        },
    }
    bank.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"]))


def _distinct(items: Sequence[Sequence[str]]) -> list[Found]:
    """같은 국면이 두 주제에 있으면 둘 다 뺀다. 주제가 하나로 정해지지 않기 때문이다."""
    found = [Found(*item) for item in items]
    times = Counter(chess.Board(f.fen).epd() for f in found)
    return [f for f in found if times[chess.Board(f.fen).epd()] == 1]


def verify(key: str, workers: int) -> int:
    """저장한 파일을 다시 읽어 처음부터 확인한다."""
    hands = {split: bank.load(split, key) for split in get_args(Split)}
    every = [q for hand in hands.values() for q in hand]
    errors = [f"겹침: {n}개" for n in [len(every) - len({chess.Board(q.fen).epd() for q in every})] if n]
    found = _all_problems([Found(q.theme, q.origin, q.fen, q.move) for q in every], workers)
    errors += [f"{q.id if q.id.startswith('p') else '봉인 문항'}: {why}" for q, why in zip(every, found, strict=True) if why]
    print("\n".join(errors))
    print(f"{len(every)}문항, 오류 {len(errors)}건 (깊이 {DEPTH})")
    return len(errors)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="외부 문항 만들기")
    parser.add_argument("command", choices=("fetch", "draw", "check", "deal", "verify"))
    parser.add_argument("--puzzles", type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--key-file", type=Path, help="없으면 새 열쇠를 만들어 적는다")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        sources.fetch_sts()
    elif args.command == "draw":
        draw(args.puzzles, args.pool)
    elif args.command == "check":
        check(args.pool, args.workers)
    else:
        if not args.key_file.exists():
            args.key_file.write_text(vault.new_key(), encoding="utf-8")
        key = args.key_file.read_text(encoding="utf-8").strip()
        if args.command == "verify":
            return 1 if verify(key, args.workers) else 0
        deal(args.pool, key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
