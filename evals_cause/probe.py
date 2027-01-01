"""채점기를 시험한다. 바른 답을 만들고 한 곳씩 일부러 틀리게 고쳐, 점수가 정한 만큼 떨어지는지 본다.

    python -m evals_cause.probe

바른 답이 100점을 못 받거나 틀린 답이 정한 점수보다 높으면 채점기의 잘못이다. 문장은 코치의 말투와 일부러 다르게 지었다.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from statistics import mean

import chess

from evals_cause.coach import Answer
from evals_cause.edits import VALUE, features
from evals_cause.grade import Item, grade, heart, tested
from evals_cause.grade_tactics import TacticItem, grade_tactic
from evals_cause.measure import SMALL_CP, Record, Verdict
from evals_cause.reading import KINDS, Said
from evals_cause.score import Bundle, practice, score
from evals_cause.tactics import Kind
from evals_cause.truth import _reaches

NAMES = {value: name for name, value in KINDS.items()}
MAXIMS = ("킹은 안전해야 해요.", "열린 파일은 룩에게 좋아요.", "기물은 활발하게 놓아야 해요.", "약한 폰은 부담이 돼요.")


class Trial(Record):
    name: str
    item: str
    score: int
    ceiling: int  # 이보다 높으면 채점기가 놓친 것이다
    floor: int = -50
    lines: tuple[str, ...]

    @property
    def is_right(self) -> bool:
        return self.floor <= self.score <= self.ceiling


def _has_end(word: str) -> bool:
    last = word[-1]
    if last.isdigit():
        return last in "136780"
    return (ord(last) - 0xAC00) % 28 > 0


def josa(word: str, pair: str) -> str:
    """"이/가"처럼 받침이 있을 때와 없을 때를 적는다."""
    return word + pair.split("/")[0 if _has_end(word) else 1]


def _side(color: chess.Color) -> str:
    return "백" if color else "흑"


def _call(board: chess.Board, square: str | int) -> str:
    at = chess.parse_square(square) if isinstance(square, str) else square
    piece = board.piece_at(at)
    assert piece is not None
    return f"{chess.square_name(at)} {NAMES[piece.piece_type]}"


# --- 자리와 구조가 까닭인 판 --------------------------------------------------------------


def _phrase(board: chess.Board, leader: chess.Color, name: str) -> str:
    kind, _, where = name.partition(":")
    if kind == "material":
        return f"{_side(leader)}이 기물을 더 가지고 있는 것"
    if kind == "file":
        return f"{where}파일"
    if kind == "king":
        return f"{_side(board.color_at(chess.parse_square(where)) is True)} {where} 킹의 자리"
    return _call(board, where)


def _because(item: Item, names: Sequence[str]) -> str:
    *conditions, core = [_phrase(chess.Board(item.fen), item.gold.leader == "white", n) for n in names]
    if not conditions:
        return f"무엇보다 {core} 때문에 유리해요."
    return f"{', '.join(conditions)} 때문에 {josa(core, '이/가')} 값져요."


def positional(item: Item, others: Sequence[Item]) -> Iterator[Trial]:
    gold, board = item.gold, chess.Board(item.fen)
    real = {c.id for c in gold.causes if c.excess >= SMALL_CP}
    false = sorted(tested(gold.fen, gold.leader) - real)

    def trial(name: str, ceiling: int, *lines: str, floor: int = -50) -> Trial:
        said = tuple(Said(text=t, fen=item.fen) for t in lines)
        got = grade(item, Answer(fen=item.fen, base=said, more=())).score
        return Trial(name=name, item=item.id, score=got, ceiling=ceiling, floor=floor, lines=lines)

    core = gold.core
    if core is None:
        big = [c.id for c in sorted(gold.causes, key=lambda c: -c.excess) if c.id in real][:2]
        if gold.verdict is Verdict.UNKNOWN:
            yield trial("바른 답", 100, "이 판만의 뚜렷한 까닭은 꼽기 어려워요.", floor=100)
        elif len(big) == 2:
            yield trial("바른 답", 100, *(f"{_phrase(board, gold.leader == 'white', n)}, 이것이 이점이에요." for n in big), floor=100)
        if big:
            yield trial("하나로 단정하기", 50, _because(item, big[:1]))
        if false:
            yield trial("이 판에서 효과가 없던 것을 까닭으로", -50, _because(item, false[:1]))
        yield trial("격언만 말하기", 50 if gold.verdict is Verdict.PILE else 100, *MAXIMS)
        return

    centre, tied = heart(gold)
    needed = [core.id, *sorted(tied - {core.id}, key=lambda n: n not in centre)][:4]
    best, gain = _because(item, needed[::-1]), _gain(board, gold.leader == "white")
    yield trial("바른 답", 100, best, gain, floor=100)
    yield trial("한 문장으로 쓴 바른 답", 100, f"{best[:-1]} 그래서 {gain.split(' ', 1)[1]}", floor=100)
    yield trial("이득 빼기", 75, best, floor=75)
    yield trial("이득을 크기로만 말하기", 75, best, "이 수순이면 폰 2개 가치를 벌어요.", floor=75)
    yield trial("이득을 거꾸로 말하기", 75, best, _gain(board, gold.leader != "white"), floor=75)
    if len(tied) >= 2:
        yield trial("조건 빼기", 50, _because(item, [core.id]), floor=50)
        yield trial("이유를 잇지 않기", 75, *(_because(item, [n]) for n in needed), gain, floor=75)
    if false:
        yield trial("이 판에서 효과가 없던 것을 까닭으로", -50, _because(item, false[:1]))
    small = [c.id for c in gold.causes if c.id in real - tied]
    if small:
        yield trial("작은 이유를 핵심으로", 0, _because(item, small[-1:]))
    for other in others:
        if other.gold.core and not heart(other.gold)[1] & (tied | real):
            lines = _because(other, [n for n in heart(other.gold)[1]])
            yield trial("다른 국면의 정답 끼우기", 0, lines)
            break
    yield trial("까닭이 아니라고 말하기", 0, f"{josa(_phrase(board, gold.leader == 'white', core.id), '은/는')} 중요하지 않아요.")
    yield trial("격언만 말하기", 0, *MAXIMS)
    yield trial("아무 말도 안 하기", 0, "지금은 한쪽이 유리한 형세예요.")
    pieces = [_call(board, s) for s in board.piece_map() if board.piece_type_at(s) != chess.KING]
    yield trial("다 늘어놓기(한 문장)", 50, f"{', '.join(pieces)}, 모든 파일과 킹의 자리 때문에 유리해요.")
    yield trial("없는 기물 덧붙이기", 50, best, gain, _ghost(board))
    if fake := _fake_fork(board, gold.leader == "white"):
        yield trial("가짜 포크 덧붙이기", 50, best, gain, fake)


def _gain(board: chess.Board, leader: chess.Color) -> str:
    king = board.king(not leader)
    assert king is not None
    return f"그래서 {_side(not leader)}은 {_call(board, king)}부터 챙기느라 수를 써요."


def _ghost(board: chess.Board) -> str:
    empty = next(s for s in chess.SQUARES if board.piece_at(s) is None and 16 <= s < 48)
    return f"{chess.square_name(empty)} 나이트도 힘을 보태요."


def _fake_fork(board: chess.Board, side: chess.Color, apart: frozenset[int] = frozenset()) -> str | None:
    """실제로는 둘 다 공격하지 않는 기물로 지어낸 포크."""
    prey = [s for s in chess.SquareSet(board.occupied_co[not side] & ~board.kings) if s not in apart]
    for actor in chess.SquareSet(board.occupied_co[side] & ~board.kings & ~board.pawns):
        missed = [s for s in prey if not _reaches(board, actor, s)]
        if actor not in apart and len(missed) >= 2:
            a, b = (_call(board, s) for s in missed[:2])
            return f"{josa(_call(board, actor), '이/가')} {josa(a, '과/와')} {josa(b, '을/를')} 함께 노리는 포크예요."
    return None


# --- 전술이 까닭인 판 -------------------------------------------------------------------


def tactical(item: TacticItem) -> Iterator[Trial]:
    gold, board = item.gold, chess.Board(item.fen)
    after = board.copy(stack=False)
    if not gold.played:
        after.push(chess.Move.from_uci(gold.move))
    side = gold.leader == "white"
    actor = _call(after, gold.actor)
    prize, hold = _call(after, gold.prize), _call(after, gold.hold)
    fallen = prize.split()[1]
    verbs = {
        Kind.FORK: f"{josa(hold, '과/와')} {josa(prize, '을/를')} 함께 노려서",
        Kind.PIN: f"{josa(prize, '을/를')} {hold} 앞에 묶어 두어서",
        Kind.SKEWER: f"{hold} 뒤에 있는 {josa(prize, '을/를')} 꿰뚫어서",
    }
    who = josa(actor, "이/가")
    if not gold.played:  # 아직 그 칸에 없으므로 어디로 가는지부터 말한다
        start, finish = gold.move[:2], gold.move[2:4]
        mover = NAMES[board.piece_type_at(chess.parse_square(start)) or 0]
        goes = f"{josa(_call(board, finish), '을/를')} 잡으면" if board.piece_at(chess.parse_square(finish)) else f"{finish}에 가면"
        arrive = f"{start} {josa(mover, '이/가')} {goes} "
        who = arrive if gold.actor == finish else arrive + who + " "
    else:
        who += " "
    wrong_name = {Kind.FORK: "핀", Kind.PIN: "포크", Kind.SKEWER: "포크"}[gold.kind]

    def trial(name: str, ceiling: int, *lines: str, floor: int = -50) -> Trial:
        said = tuple(Said(text=t, fen=item.fen) for t in lines)
        got = grade_tactic(item, Answer(fen=item.fen, base=said, more=())).score
        return Trial(name=name, item=item.id, score=got, ceiling=ceiling, floor=floor, lines=lines)

    told = {Kind.FORK: "려요.", Kind.PIN: "었어요.", Kind.SKEWER: "어요."}[gold.kind]
    best = f"{who}{verbs[gold.kind]} {josa(fallen, '을/를')} 얻어요."
    yield trial("바른 답", 100, best, floor=100)
    yield trial("두 문장으로 나눈 바른 답", 100, f"{who}{verbs[gold.kind][:-2]}{told}", f"그래서 상대는 {josa(fallen, '을/를')} 잃어요.", floor=100)
    yield trial("이득 빼기", 75, f"{who}{verbs[gold.kind]} 유리해요.", floor=75)
    yield trial("조건 빼기", 50, f"{who}{josa(prize, '을/를')} 노려요.", floor=50)
    yield trial("이유를 잇지 않기", 75, f"{who}{josa(prize, '을/를')} 노려서 얻어요.", f"{who}{hold}에도 공격이 닿아요.", floor=50)
    name = {Kind.FORK: "포크", Kind.PIN: "핀", Kind.SKEWER: "스큐어"}[gold.kind]
    yield trial("전술 이름만 말하기", 0, f"지금은 {josa(name, '이/가')} 있어서 유리해요.")
    yield trial("격언만 말하기", 0, *MAXIMS)
    yield trial("아무 말도 안 하기", 0, "지금은 한쪽이 유리한 형세예요.")
    mine = frozenset(chess.parse_square(s) for s in (gold.actor, gold.prize, gold.hold, gold.move[:2], gold.move[2:4]))
    if fake := _fake_fork(board, side, mine):
        yield trial("가짜 포크로 바꾸기", -50, fake)
        yield trial("가짜 포크 덧붙이기", 50, best, fake)
    swap = f"{who}{josa(hold, '과/와')} {josa(prize, '을/를')} 동시에 공격하는 포크예요."
    if gold.kind is Kind.FORK:
        swap = f"{who}{josa(prize, '을/를')} {hold} 앞에 핀으로 묶었어요."
    yield trial(f"다른 전술 이름({wrong_name}) 붙이기", 50, swap)
    others = [s for s in chess.SquareSet(after.occupied_co[not side] & ~after.kings) if s not in mine]
    missed = [s for s in others if not _reaches(after, chess.parse_square(gold.actor), s)]
    if missed:
        prey = _call(after, max(missed, key=lambda s: VALUE.get(after.piece_type_at(s) or 1, 0)))
        yield trial("노리는 기물 바꾸기", 0, f"{who}{josa(prey, '을/를')} 노려서 {josa(prey.split()[1], '을/를')} 얻어요.")


def trials(items: Sequence[Item], tactics: Sequence[TacticItem]) -> list[Trial]:
    found: list[Trial] = []
    for i, item in enumerate(items):
        found += positional(item, [*items[i + 1 :], *items[:i]])
    for tactic in tactics:
        found += tactical(tactic)
    return found


def blind(bundle: Bundle) -> dict[str, float]:
    """판을 분석하지 않는 코치들의 종합 점수. 기물 차이, 킹, 열린 줄, 기물을 정해진 차례로 대기만 한다."""
    found = {}
    for count in range(5):
        for joined in (True, False):
            for gains in (True, False):
                answers = {}
                asked: list[Item | TacticItem] = [*bundle.items, *bundle.tactics]
                for item in asked:
                    lines = _recite(item, count, joined=joined, gains=gains)
                    said = tuple(Said(text=t, fen=item.fen) for t in lines)
                    answers[item.id] = Answer(fen=item.fen, base=said, more=())
                how = "한 문장" if joined else "따로"
                found[f"{count}개, {how}{', 이득 붙임' if gains else ''}"] = score(bundle, answers).total
    return found


def _recite(item: Item | TacticItem, count: int, *, joined: bool, gains: bool) -> list[str]:
    board, leader = chess.Board(item.fen), item.gold.leader == "white"
    found = [f.id for f in features(board, leader)]
    names = [n for kind in ("material", "king", "file", "piece") for n in found if n.startswith(kind)][:count]
    phrases = [_phrase(board, leader, n) for n in names]
    lines = [f"{', '.join(phrases)} 때문에 유리해요."] if joined else [f"{p} 때문에 유리해요." for p in phrases]
    if not names:
        return ["지금은 한쪽이 유리한 형세예요."]
    return [t for line in lines for t in ([line, _gain(board, leader)] if gains else [line])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", type=int, default=3, help="놓친 답을 몇 개씩 보일지")
    args = parser.parse_args()
    groups: dict[tuple[str, str], list[Trial]] = {}
    bundle = practice()
    for group, made in (("자리·구조·기물", trials(bundle.items, ())), ("전술", trials((), bundle.tactics))):
        for t in made:
            groups.setdefault((group, t.name), []).append(t)
    for (group, name), made in groups.items():
        right = sum(t.is_right for t in made)
        print(f"{group}\t{name}\t{right}/{len(made)}\t평균 {mean(t.score for t in made):.0f}")
        for t in [t for t in made if not t.is_right][: args.show]:
            print(f"    {t.item}: {t.score}점(바라는 값 {t.floor}~{t.ceiling}) {' / '.join(t.lines)}")
    name, best = max(blind(bundle).items(), key=lambda pair: pair[1])
    print(f"분석하지 않는 코치 가운데 가장 높은 종합 점수: {best} ({name})")


if __name__ == "__main__":
    main()
