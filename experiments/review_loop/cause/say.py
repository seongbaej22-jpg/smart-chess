"""잰 까닭을 사람의 말로 옮긴다.

무거운 것부터, 무엇이(기물과 칸) 왜(판에서 확인되는 사실) 얼마나(바꿔 보니 사라지는 몫) 중요한지를 말한다.
용어가 맞으면 용어로, 맞는 용어가 없으면 그 기물이 하는 일이나 못 하는 일로 푼다. 잰 몫이 모자라면 남았다고 밝힌다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import chess

from app.analyzer.fact_extractor import PIECE_VALUES
from app.coach.korean import josa
from experiments.review_loop.ask.terms import TERMS, check, holds
from experiments.review_loop.cause.born import Born, plainly
from experiments.review_loop.cause.change import POINTS, put_on
from experiments.review_loop.cause.future import Later
from experiments.review_loop.cause.weigh import Cause, Weighed
from experiments.review_loop.outlook.see import chasers, exits, names, side_name
from experiments.review_loop.outlook.weak import rank_of
from experiments.review_loop.words import kind_name, piece

_COUNT = {1: "하나", 2: "둘", 3: "셋", 4: "넷", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟"}
_BAD = ("pin", "trapped", "overloaded", "bad_bishop")
_GOOD = ("outpost", "blockade", "rook_seventh", "rook_open_file", "battery", "pinner", "fianchetto")
_PASSED = ("connected_passers", "protected_passer", "passed")
_WEAK = ("backward", "isolated", "doubled")
_KING = ("king_center", "exposed_king", "back_rank")


@dataclass(frozen=True)
class Shown:
    """글 한 도막과 함께 보여 줄 판. line은 board에서 시작하는 수순이다."""

    text: str
    board: chess.Board
    line: tuple[str, ...] = ()


@dataclass(frozen=True)
class Said:
    text: str
    reasons: tuple[dict[str, object], ...]
    shows: tuple[Shown, ...] = ()


def _list(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-2] + [f"{josa(words[-2], '과/와')} {words[-1]}"])


def _end(text: str) -> str:
    return text.rstrip(".") + "."


def say(w: Weighed, later: Later | None = None, births: Sequence[Born | None] = (), plan: Born | None = None) -> Said:
    """births는 까닭마다 거기서 생기는 일, plan은 나은 쪽이 다음에 할 일."""
    good = side_name(w.good)
    shows: list[Shown] = []

    def add(text: str, board: chess.Board | None = None, line: tuple[str, ...] = ()) -> None:
        shows.append(Shown(_end(text), board or w.board, line))

    births = [*births, *[None] * len(w.causes)][: len(w.causes)]
    known = [speaks(w, c) or b is not None for c, b in zip(w.causes, births, strict=True)]
    if not w.causes:
        add(f"{good}이 좋지만, 하나씩 바꿔 봐도 뚜렷한 까닭이 나오지 않아요. 여러 가지가 조금씩 쌓인 판이에요")
    elif not any(known):
        who = [f"{side_name(c.thing.side)}의 {piece(w.board, c.thing.squares[0])}" for c in w.causes]
        add(f"{good}이 좋아요. 바꿔 보면 {josa(_list(who), '이/가')} 가장 중요하고, {'함께 ' if len(who) > 1 else ''}평범한 자리로 옮기면 {good}의 우세가 {_much(w.together)}. 왜 그런지는 아직 말로 풀지 못했어요")
    else:
        add(f"{good}이 좋아요")
        for n, (cause, birth) in enumerate(zip(w.causes, births, strict=True)):
            head = "가장 큰 까닭은 " if n == 0 and len(w.causes) > 1 else "까닭은 " if n == 0 else "그다음은 " if n == 1 else "그리고 "
            first, *rest = _cause(w, cause)
            add(head + first)
            if birth is None or _named_by_term(w, cause):  # 생기는 일이 있으면, 이름 없는 사실은 그것으로 대신한다
                for text in rest:
                    add(text)
            if birth is not None:
                add(plainly(w.board, ". ".join(birth.told)), birth.board, birth.line)
            if n == 0:
                add(_alone(cause, good, later), put_on(w.board, cause.to))
                if later is not None and cause.thing.kind != "time" and birth is None:
                    add(later.text)
        if len(w.causes) > 1:
            add(f"{'둘' if len(w.causes) == 2 else '셋'}을 함께 없애 보면 {good}의 우세가 {_much(w.together)}")
        if w.together < 0.6:
            add("나머지 우세는 여러 가지가 조금씩 쌓인 것이라, 하나로 짚지 못했어요")
    if plan is not None and not any(b is not None and b.chance for b in births) and not any(plan.told[0].split("은 ", 1)[1].split("려고")[0] in x.text for x in shows):
        add(plainly(w.board, ". ".join(plan.told)), plan.board, plan.line)
    return Said(" ".join(x.text for x in shows), tuple(_reason(c) for c in w.causes), tuple(shows))


def _named_by_term(w: Weighed, cause: Cause) -> bool:
    """용어로 부를 수 있거나, 기물과 폰이 아닌 까닭인가."""
    if cause.thing.kind not in ("piece", "pawn"):
        return True
    keys = (_PASSED if cause.thing.side == w.good else _WEAK) if cause.thing.kind == "pawn" else _GOOD if cause.thing.side == w.good else _BAD
    return cause.thing.side != w.good and cause.thing.kind == "piece" or _term(w.board, cause.thing.squares[0], cause.thing.side, keys) is not None


def _reason(cause: Cause) -> dict[str, object]:
    thing = cause.thing
    if thing.kind in ("material", "space", "develop", "time"):
        return {"kind": thing.kind, "squares": []}
    if thing.kind == "file":
        return {"kind": "file", "squares": [chess.FILE_NAMES[chess.square_file(thing.squares[0])]]}
    return {"kind": thing.kind, "squares": [chess.square_name(s) for s in thing.squares]}


def _much(share: float) -> str:
    return "거의 모두 사라져요" if share >= 0.85 else "절반 넘게 사라져요" if share >= 0.5 else "3분의 1쯤 줄어요" if share >= 0.28 else "조금 줄어요"


def _alone(cause: Cause, good: str, later: Later | None) -> str:
    """무엇으로 바꿔 보았는지와 그 결과."""
    thing, board_to = cause.thing, next((s for s, p in cause.to if p is not None), None)
    gone = f"{good}의 우세가 {_much(cause.alone)}"
    if cause.alone < 0.28 and cause.looms >= 50 and thing.kind != "time":
        gone = f"상대가 한 수 쉬어도 {good}이 얻는 것이 {cause.looms / 100:.1f}폰쯤 줄어요"
    if thing.kind == "material":
        return f"기물 수를 똑같이 맞춰 보면 {gone}"
    if thing.kind in ("piece", "king", "pawn") and board_to is not None:
        return f"이 {josa(_kind(cause), '이/가')} {chess.square_name(board_to)}에 있었다면 {gone}"
    if thing.kind == "file":
        return f"이 파일이 폰으로 닫혀 있었다면 {gone}"
    if thing.kind == "develop":
        return f"{side_name(thing.side)}이 상대만큼 전개를 마쳤다면 {gone}"
    if thing.kind == "space":
        return f"이 폰들이 뒤에 있었다면 {gone}"
    spare = later.text if later is not None else "한 수를 더 둘 수 있었다면"
    return f"{spare} {gone}"


def _kind(cause: Cause) -> str:
    return {"king": "킹", "pawn": "폰"}.get(cause.thing.kind) or next(kind_name(p.piece_type) for _, p in cause.to if p is not None)


def _term(board: chess.Board, square: chess.Square, side: chess.Color, keys: tuple[str, ...]) -> tuple[str, str] | None:
    """맞는 용어의 이름과, 그래서 무엇이 달라지는지."""
    for key in keys:
        term = TERMS[key]
        if holds(term, board, square, side):
            found = check(term, board, square, side)
            return term.name, found.so or next(iter(found.why[-1:]), "")
    return None


def _named(name: str, found: tuple[str, str]) -> list[str]:
    """이름을 한 번만 부르고 용어와 그 뜻을 잇는다."""
    term, so = found
    first = josa(name, "이에요/예요")
    return [first, f"{josa(term, '이라/라')} {so.removeprefix('그래서 ')}" if so.startswith("그래서 ") else josa(term, "이에요/예요"), *([so] if so and not so.startswith("그래서 ") else [])]


def _cause(w: Weighed, cause: Cause) -> list[str]:
    thing, board = cause.thing, w.board
    if thing.kind == "material":
        return [_count(board, w.good)]
    if thing.kind == "time":
        return _tempo(w)
    if thing.kind == "develop":
        return _asleep(w, thing.squares)
    if thing.kind == "space":
        return _room(w, thing.squares)
    if thing.kind == "file":
        return _file(w, thing.squares)
    square = thing.squares[0]
    if thing.kind == "king":
        return _king(w, square, thing.side)
    if thing.kind == "pawn":
        return _pawn(w, square, thing.side)
    return _strong(w, square) if thing.side == w.good else _poor(w, square)


def _count(board: chess.Board, good: chess.Color) -> str:
    gap = {k: len(board.pieces(k, good)) - len(board.pieces(k, not good)) for k in sorted(POINTS, key=lambda k: -POINTS[k])}
    who, minor = side_name(good), gap[chess.KNIGHT] + gap[chess.BISHOP]
    if gap[chess.ROOK] == 1 and minor == -1 and gap[chess.QUEEN] == 0:
        light = kind_name(chess.KNIGHT if gap[chess.KNIGHT] < 0 else chess.BISHOP)
        pawns = gap[chess.PAWN]
        rest = f", 폰도 {josa(_COUNT[pawns], '을/를')} 더 가졌어요" if pawns > 0 else f"(대신 폰은 {_COUNT[-pawns]} 모자라요)" if pawns < 0 else ""
        return f"기물 수예요. {who}이 {josa(light, '을/를')} 내주고 룩을 얻은 만큼 앞서" + (f"고{rest}" if pawns > 0 else f"요{rest}")
    if gap[chess.KNIGHT] * gap[chess.BISHOP] < 0:  # 나이트와 비숍의 맞바꿈은 수에서 뺀다
        gap[chess.KNIGHT], gap[chess.BISHOP] = (minor, 0) if abs(gap[chess.KNIGHT]) > abs(gap[chess.BISHOP]) else (0, minor)
    more = [f"{kind_name(k)} {_COUNT[n]}" for k, n in gap.items() if n > 0]
    less = [f"{kind_name(k)} {_COUNT[-n]}" for k, n in gap.items() if n < 0]
    if not less:
        return f"기물 수예요. {who}이 {josa(_list(more), '을/를')} 더 가졌어요"
    return f"기물 수예요. {who}은 {josa(_list(more), '이/가')} 더 많고, 상대는 {josa(_list(less), '이/가')} 더 많아요. 점수로 세면 {who}이 {sum(POINTS[k] * n for k, n in gap.items())}점 앞서요"


def _prey(board: chess.Board, square: chess.Square, side: chess.Color) -> list[chess.Square]:
    """노리는 상대 기물. 더 비싸거나, 지키는 기물이 노리는 기물보다 많지 않은 것."""
    worth = PIECE_VALUES[board.piece_type_at(square) or chess.PAWN]
    found = []
    for s in board.attacks(square) & board.occupied_co[not side] & ~board.kings:
        value = PIECE_VALUES[board.piece_type_at(s) or chess.PAWN]
        if value > worth or len(board.attackers(side, s)) >= len(board.attackers(not side, s)):
            found.append(s)
    return sorted(found, key=lambda s: -PIECE_VALUES[board.piece_type_at(s) or chess.PAWN])


def _ring(board: chess.Board, square: chess.Square, side: chess.Color) -> list[chess.Square]:
    king = board.king(not side)
    return [] if king is None else list(board.attacks(square) & chess.SquareSet(chess.BB_KING_ATTACKS[king]))


def denied(board: chess.Board, square: chess.Square, side: chess.Color) -> list[chess.Square]:
    """이 기물이나 폰이 지켜서 상대 나이트, 비숍이 편히 못 가는 빈칸."""
    found = [
        s
        for s in board.attacks(square)
        if board.piece_at(s) is None and any(board.piece_type_at(a) in (chess.KNIGHT, chess.BISHOP) for a in board.attackers(not side, s))
    ]
    return sorted(found, key=lambda s: (abs(2 * chess.square_file(s) - 7) + abs(2 * chess.square_rank(s) - 7), s))  # 가운데 가까운 칸부터


def _works(w: Weighed, square: chess.Square, side: chess.Color) -> list[str]:
    """그 기물이 하는 일. 이름 붙일 용어가 없을 때 판에서 보이는 것으로 말한다."""
    board, foe, found = w.board, side_name(not side), list[str]()
    prey = _prey(board, square, side)
    if prey:
        found.append(f"{foe}의 {josa(piece(board, prey[0]), '을/를')} 겨눠요")
    ring = _ring(board, square, side)
    if len(ring) >= 2 and board.piece_type_at(square) != chess.PAWN:
        found.append(f"{foe} 킹 옆의 {josa(names(ring[:2]), '을/를')} 눌러요")
    held = [s for s in board.attacks(square) & board.occupied_co[side] & ~board.kings if board.attackers(not side, s) and len(board.attackers(side, s)) <= len(board.attackers(not side, s))]
    if held:
        found.append(f"공격받는 {josa(piece(board, held[0]), '을/를')} 지켜요")
    shut = denied(board, square, side)
    if shut:
        found.append(f"{foe} 기물이 {josa(names(shut[:2]), '을/를')} 편히 쓰지 못하게 해요")
    return found


def _strong(w: Weighed, square: chess.Square) -> list[str]:
    board, side, name = w.board, w.good, f"{side_name(w.good)}의 {piece(w.board, square)}"
    if found := _term(board, square, side, _GOOD):
        return _named(name, found)
    works = _works(w, square, side)
    first = josa(name, "이에요/예요")
    if works:
        return [first, f"{josa(piece(board, square), '은/는')} {_join(works[:2])}"]
    return [first, f"{josa(piece(board, square), '은/는')} 갈 수 있는 안전한 칸이 {len(exits(board, square))}개로 자유롭게 움직여요"] if len(exits(board, square)) >= 6 else [first]


def _join(parts: list[str]) -> str:
    """'겨눠요', '눌러요' → '겨누고, 눌러요'."""
    if len(parts) == 1:
        return parts[0]
    change = (("겨눠요", "겨누고"), ("눌러요", "누르고"), ("지켜요", "지키고"), ("해요", "하고"))
    first = next(parts[0].removesuffix(a) + b for a, b in change if parts[0].endswith(a))
    return f"{first}, {parts[1]}"


def _poor(w: Weighed, square: chess.Square) -> list[str]:
    board, side = w.board, not w.good
    name, short = f"{side_name(side)}의 {piece(board, square)}", piece(board, square)
    first = josa(name, "이에요/예요")
    if found := _term(board, square, side, _BAD):
        return _named(name, found)
    out = sorted(exits(board, square))
    if rank_of(square, side) == 0 and board.piece_type_at(square) in (chess.KNIGHT, chess.BISHOP):
        where = "안전하게 나갈 칸이 없어요" if not out else f"나갈 칸도 {names(out)}뿐이에요" if len(out) <= 2 else "하는 일이 적어요"
        return [first, f"{josa(short, '은/는')} 아직 나오지 못했고, {where}"]
    if len(out) <= 2:
        return [first, f"{josa(short, '은/는')} {'안전하게 갈 수 있는 칸이 없어요' if not out else f'안전하게 갈 수 있는 칸이 {names(out)}뿐이에요'}"]
    if rank_of(square, side) == 0 and board.piece_type_at(square) != chess.QUEEN:
        return [first, f"{josa(short, '은/는')} 아직 첫 줄에 남아 있어서 하는 일이 적어요"]
    hit = [s for s in board.attackers(w.good, square) if PIECE_VALUES[board.piece_type_at(s) or chess.PAWN] < PIECE_VALUES[board.piece_type_at(square) or chess.PAWN]]
    if hit:
        return [first, f"{josa(short, '은/는')} {side_name(w.good)}의 {piece(board, hit[0])}에게 공격받고 있어요"]
    chase = [s for s in chasers(board, square, w.good) if _one_push(board, s, square, w.good)]
    if chase:
        return [first, f"{josa(short, '은/는')} {side_name(w.good)}이 {josa(piece(board, chase[0]), '을/를')} 밀면 쫓겨나는 자리에 있어요"]
    return [first]


def _one_push(board: chess.Board, pawn: chess.Square, prey: chess.Square, side: chess.Color) -> bool:
    """한 번만 밀면 그 기물을 공격하나."""
    view = board.copy(stack=False)
    view.turn, view.ep_square = side, None
    return any(m.from_square == pawn and not view.is_capture(m) and chess.BB_PAWN_ATTACKS[side][m.to_square] & chess.BB_SQUARES[prey] for m in view.pseudo_legal_moves)


def _pawn(w: Weighed, square: chess.Square, side: chess.Color) -> list[str]:
    board, name = w.board, f"{side_name(side)}의 {piece(w.board, square)}"
    first = josa(name, "이에요/예요")
    found = _term(board, square, side, _PASSED if side == w.good else _WEAK)
    if found:
        return _named(name, found)
    if side == w.good:
        works = _works(w, square, side)
        return [first, f"{josa(piece(board, square), '은/는')} {_join(works[:2])}"] if works else [first]
    by = [s for s in board.attackers(w.good, square)]
    return [first, f"{side_name(w.good)}의 {josa(piece(board, by[0]), '이/가')} 겨누고 있어서 {side_name(side)}은 이 폰을 계속 돌봐야 해요"] if by else [first]


def _king(w: Weighed, square: chess.Square, side: chess.Color) -> list[str]:
    board, me, foe = w.board, side_name(side), side_name(not side)
    where = chess.square_name(square)
    if side == w.good:
        prey = [s for s in board.attacks(square) & board.occupied_co[not side]]
        job = f"{foe}의 {josa(piece(board, prey[0]), '을/를')} 직접 공격해요" if prey else f"{foe} 킹이 오지 못하게 앞을 막아요" if chess.square_distance(square, board.king(not side) or 0) <= 3 else "판 가운데에서 직접 싸워요"
        return [f"{where}까지 나온 {me} 킹이에요", f"이 킹이 {job}"]
    first = f"{where}에 있는 {me} 킹이에요"
    if found := _term(board, square, side, _KING):
        return [first, found[1].removeprefix("그래서 ") if found[1] else josa(found[0], "이에요/예요")]
    ring = [s for s in chess.SquareSet(chess.BB_KING_ATTACKS[square]) if board.attackers(not side, s)]
    return [first, f"킹 둘레의 {josa(names(ring[:3]), '을/를')} {foe} 기물이 지켜서 피할 곳이 적어요"] if len(ring) >= 2 else [first]


def _file(w: Weighed, squares: tuple[chess.Square, ...]) -> list[str]:
    board, who = w.board, [piece(w.board, s) for s in squares]
    lane = f"{chess.FILE_NAMES[chess.square_file(squares[0])]}파일"
    found = check(TERMS["open_file"], board, squares[0], w.good)
    return [f"열린 {lane}이에요", f"{side_name(w.good)}의 {josa(_list(who), '이/가')} 이 줄을 잡고 있어요", *([found.so] if found.so else [])]


def _room(w: Weighed, squares: tuple[chess.Square, ...]) -> list[str]:
    board = w.board
    shut = sorted({s for p in squares for s in denied(board, p, w.good)})
    first = f"공간이에요. {side_name(w.good)}의 {names(list(squares))} 폰이 앞으로 나와 있어요"
    return [first, f"그래서 {side_name(not w.good)} 기물이 {josa(names(shut[:3]), '을/를')} 편히 쓰지 못해요"] if shut else [first]


def _asleep(w: Weighed, squares: tuple[chess.Square, ...]) -> list[str]:
    board, bad = w.board, side_name(not w.good)
    minor = [s for s in squares if board.piece_type_at(s) in (chess.KNIGHT, chess.BISHOP)]
    rooks = [s for s in squares if board.piece_type_at(s) == chess.ROOK]
    if not minor and all(board.piece_type_at(s) == chess.KING for s in squares):
        return [f"전개예요. {bad} 킹이 아직 캐슬링하지 못하고 가운데에 남아 있어요"]
    if not minor:
        return [f"전개예요. {bad}의 {josa(_list([piece(board, s) for s in rooks or squares]), '이/가')} 아직 첫 줄에서 일을 못 하고 있어요"]
    lines = [f"전개예요. {bad}의 {josa(_list([piece(board, s) for s in minor]), '이/가')} 아직 나오지 못했어요"]
    shut = [s for s in rooks if all(board.piece_type_at(t) in (chess.KNIGHT, chess.BISHOP, chess.QUEEN, chess.KING) for t in board.attacks(s) if chess.square_rank(t) == chess.square_rank(s) and board.piece_at(t))]
    return [*lines, f"그 뒤의 {josa(_list([piece(board, s) for s in shut]), '도/도')} 함께 놀고 있어요"] if shut else lines


def _tempo(w: Weighed) -> list[str]:
    return [f"시간이에요. {side_name(not w.good)}은 급한 일을 처리할 한 수가 모자라요"]


def speaks(w: Weighed, cause: Cause) -> bool:
    """판에서 보이는 사실로 풀어 말할 것이 있는 까닭인가."""
    return cause.thing.kind not in ("piece", "pawn", "king") or len(_cause(w, cause)) > 1
