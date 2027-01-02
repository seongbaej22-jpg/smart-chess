"""체스를 잘하는 사람들이 쓰는 용어를, 판에서 확인되는 사실(facts.py)의 조합으로 풀어 둔 목록.

용어를 더할 때는 여기 한 줄만 적는다. 판을 말로 풀 때도, 사람이나 모델이 쓴 용어를 확인할 때도 같은 풀이를 쓴다.
목록에 없는 말은 모델이 사실의 조합으로 풀어 custom으로 넘기고, 확인하는 방법은 같다.

이름은 Lichess와 Chess.com의 한국어판, 그리고 한국어 용어집에서 쓰는 것을 따랐다.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from statistics import median

import chess

from app.analyzer.fact_extractor import best_exchange
from app.coach.korean import josa
from experiments.review_loop.ask.facts import FACTS, View, _aim, _bare, _chain, _files, _hits_foe, _pin, _charges, _blocker
from experiments.review_loop.evidence import skip
from experiments.review_loop.outlook.measure import tidy
from experiments.review_loop.outlook.see import names, side_name
from experiments.review_loop.outlook.weak import Kind, Weakness, repaired

_BE = {
    "outpost": "전초기지에 있어요",
    "blockade": "블로케이드를 하고 있어요",
    "bishop_pair": "비숍 페어를 가졌어요",
    "opposite_bishops": "반대색 비숍을 가졌어요",
    "battery": "배터리를 이뤄요",
    "pin": "핀에 걸려 있어요",
    "pinner": "핀을 걸고 있어요",
    "trapped": "갇혀 있어요",
    "king_center": "아직 가운데 남아 있어요",
    "back_rank": "백랭크가 약해요",
    "rook_open_file": "열린 파일을 차지하고 있어요",
    "rook_seventh": "7랭크에 들어가 있어요",
    "overloaded": "과부하에 걸려 있어요",
    "exposed_king": "노출돼 있어요",
    "loose": "지켜 주는 기물이 없어요",
    "doubled": "겹친 폰이에요",
}
ALMOST = 2  # 이름은 맞지 않아도 이만큼까지 어긋난 점을 말한다


@dataclass(frozen=True)
class Term:
    """용어 하나. parts가 모두 참이면 그 이름이 맞다."""

    key: str
    name: str
    parts: tuple[str, ...]
    good: bool | None = None  # 그것을 가진 쪽에 좋은가. None이면 판에 따라 다르다
    also: tuple[str, ...] = ()  # 같은 뜻으로 쓰는 다른 이름
    so: Callable[[View], str] = field(default=lambda v: "", compare=False, repr=False)  # 그래서 무엇이 달라지나
    where: str = "piece"  # 주인공: piece 기물, cell 칸, king 편 전체(킹으로 나타낸다)
    told: bool = True  # 묻지 않아도 먼저 말할 만한가

    @property
    def be(self) -> str:
        """'c5 나이트는' 뒤에 오는 말."""
        return _BE.get(self.key) or f"{josa(self.name, '이에요/예요')}"

    def called(self, view: View) -> str:
        """'c5 나이트는 전초기지에 있어요'의 앞부분."""
        if self.where == "king" and view.kind == chess.KING and "king" not in self.parts:
            return side_name(view.side)
        if self.where == "cell" or view.kind is None:
            return called_at(self, view.square)
        return f"{side_name(view.side)}의 {view.name(view.square)}"


@dataclass(frozen=True)
class Mark:
    """판에서 참으로 확인된 용어 하나."""

    term: Term
    square: chess.Square
    side: chess.Color


@dataclass(frozen=True)
class Checked:
    """용어가 이 판에 맞는지 본 것."""

    mark: Mark
    holds: bool
    why: tuple[str, ...]  # 맞으면 맞는 까닭, 틀리면 어긋나는 점
    so: str = ""
    matters: int | None = None  # 그 기물 하나만 옮겨 이름이 틀리게 만들면 형세가 얼마나 달라지나. 가진 쪽에서 본 값이다


def _go_on(v: View) -> str:
    """거기 서서 무엇을 하나."""
    foe, prey = side_name(not v.side), [s for s in _hits_foe(v) if v.board.piece_type_at(s) != chess.KING]
    if prey:
        kept = "지켜야 해요" if v.board.attackers(not v.side, prey[0]) else "잃지 않게 돌봐야 해요"
        return f"그래서 오래 머물며 {foe}의 {josa(v.name(prey[0]), '을/를')} 겨누고, {foe}은 그것을 계속 {kept}"
    users = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    shut = [s for s in v.board.attacks(v.square) if v.board.piece_at(s) is None and any(v.board.piece_type_at(a) in users for a in v.board.attackers(not v.side, s))]
    return f"그래서 오래 머물며 {foe} 기물이 {josa(names(shut[:2]), '을/를')} 편히 못 쓰게 해요" if shut else "그래서 바꿔 주지 않는 한 오래 머물 수 있어요"


def _burden(v: View) -> str:
    """지켜 줄 폰이 없는 폰 때문에 묶이는 것."""
    foe, me = side_name(not v.side), side_name(v.side)
    hunters = [s for s in v.board.attackers(not v.side, v.square) if v.board.piece_type_at(s) not in (chess.PAWN, chess.KING)]
    guards = [s for s in v.board.attackers(v.side, v.square) if v.board.piece_type_at(s) not in (chess.PAWN, chess.KING)]
    if hunters and guards and len(hunters) >= len(guards):
        return f"그래서 {foe}이 {josa(v.name(hunters[0]), '으로/로')} 겨누는 동안 {me}의 {josa(v.name(guards[0]), '이/가')} 지키느라 묶여요"
    if hunters:
        return f"그래서 {foe}이 {josa(v.name(hunters[0]), '으로/로')} 겨누고, {me}은 기물을 써서 지켜야 해요"
    return f"그래서 {foe}이 룩이나 퀸으로 겨누면 {me}은 기물을 써서 지켜야 해요" if v.theirs(chess.ROOK, chess.QUEEN) else f"그래서 {foe}이 겨누면 {me}은 기물을 써서 지켜야 해요"


def _race(v: View) -> str:
    left, foe = 7 - v.rank, side_name(not v.side)
    wall = _blocker(v)
    if wall is not None:
        return f"승격까지 {left}칸 남았고, {foe}의 {josa(v.name(wall), '이/가')} 앞을 막느라 다른 일을 못 해요"
    return f"승격까지 {left}칸 남아서, {foe}은 기물을 써서 막아야 해요"


def _enter(v: View) -> str:
    """그 줄로 어디까지 들어가나."""
    heavy = [s for s in v.mine(chess.ROOK, chess.QUEEN) & v.file]
    if v.kind in (chess.ROOK, chess.QUEEN):
        heavy = [v.square]
    if not heavy:
        return f"그래서 룩이나 퀸을 이 파일에 놓으면 {side_name(not v.side)} 진영까지 길이 이어져요"
    head = heavy[0]
    reach = [s for s in v.board.attacks(head) & v.file if (chess.square_rank(s) > chess.square_rank(head)) == v.side]
    prey = [s for s in reach if v.board.color_at(s) == (not v.side)]
    if prey:
        return f"그래서 {josa(v.name(head), '이/가')} {side_name(not v.side)}의 {josa(v.name(prey[0]), '을/를')} 곧장 겨눠요"
    deep = [s for s in reach if v.board.piece_at(s) is None and (chess.square_rank(s) >= 5) == v.side and not v.board.attackers(not v.side, s)]
    if deep:
        return f"그래서 {josa(v.name(head), '이/가')} {chess.square_name(deep[-1] if v.side else deep[0])}까지 들어갈 수 있어요"
    rival = v.theirs(chess.ROOK, chess.QUEEN) & v.file
    return f"그런데 {side_name(not v.side)}의 {josa(v.name(next(iter(rival))), '도/도')} 이 줄에 맞서 있어요" if rival else f"{side_name(not v.side)}에는 아직 이 줄에 맞서 선 룩이 없어서, {side_name(v.side)}이 먼저 차지했어요"


def _line_end(v: View) -> str:
    aim = _aim(v)
    if not aim:
        return ""
    spot, foe = aim[0], side_name(not v.side)
    return f"그래서 {foe}의 {josa(v.name(spot), '을/를')} 함께 겨눠요" if v.board.piece_at(spot) else f"그래서 {foe} 킹 옆의 {josa(chess.square_name(spot), '을/를')} 함께 겨눠요"


def _seventh(v: View) -> str:
    row = chess.SquareSet(chess.BB_RANKS[chess.square_rank(v.square)])
    prey = [s for s in v.board.attacks(v.square) & v.theirs(chess.PAWN) & row]
    king = v.board.king(not v.side)
    told = [f"{side_name(not v.side)}의 {josa(names(prey[:2]) + ' 폰', '을/를')} 옆에서 겨눠요"] if prey else []
    if king is not None and abs(chess.square_rank(king) - chess.square_rank(v.square)) == 1:
        told.append(f"{side_name(not v.side)} 킹이 첫 줄에서 나오지 못하게 해요")
    return f"그래서 {told[0].removesuffix('요') + '고, ' + told[1] if len(told) > 1 else told[0]}".replace("겨눠고", "겨누고") if told else ""


def _held(v: View) -> str:
    pin = _pin(v, True)
    if pin is None:
        return ""
    jobs = [s for s in v.board.attacks(v.square) & v.mine() if v.board.piece_type_at(s) != chess.KING and v.board.attackers(not v.side, s)]
    if jobs and v.board.is_pinned(v.side, v.square):
        return f"그래서 {josa(v.name(jobs[0]), '을/를')} 지키는 것처럼 보여도 실제로는 되잡지 못할 수 있어요"
    return f"그래서 비키면 {josa(v.name(pin[1]), '을/를')} 잃어요" if v.board.piece_type_at(pin[1]) != chess.KING else "그래서 그 줄을 벗어나지 못해요"


def _holding(v: View) -> str:
    pin = _pin(v, False)
    return "" if pin is None else f"그래서 {side_name(not v.side)}의 {josa(v.name(pin[0]), '은/는')} 마음대로 비키지 못해요"


def _tied_down(v: View) -> str:
    jobs = _charges(v)
    return f"그래서 하나를 지키러 가면 다른 하나를 잃어요. {josa(v.name(jobs[0]), '이/가')} 먼저 흔들리는지 볼 곳이에요" if len(jobs) > 1 else ""


def _between(board: chess.Board, rook: chess.Square, king: chess.Square) -> bool:
    """그 기물과 킹이 선 줄 사이에 막는 기물이 있나."""
    end = chess.square(chess.square_file(rook), chess.square_rank(king))
    return bool((chess.SquareSet(chess.between(rook, end)) | chess.SquareSet([end])) & chess.SquareSet(board.occupied) - chess.SquareSet([rook, king]))


def _king_open(v: View) -> str:
    bare, heavy = _bare(v), v.theirs(chess.ROOK, chess.QUEEN)
    foe, home = side_name(not v.side), chess.square_file(v.square)
    on = [s for s in heavy if chess.square_file(s) in bare and not _between(v.board, s, v.square)]
    on.sort(key=lambda s: chess.square_file(s) != home)
    if on and chess.square_file(on[0]) == home:
        return f"그래서 {foe}의 {josa(v.name(on[0]), '이/가')} {v.lane}에서 킹을 마주 봐요"
    if on:
        return f"그래서 {foe}의 {josa(v.name(on[0]), '이/가')} 킹 바로 옆 {_files([chess.square_file(on[0])])}로 들어올 수 있어요"
    return f"그래서 {foe}이 룩이나 퀸을 {josa(_files(bare[:1]), '으로/로')} 옮기면 킹 쪽으로 길이 열려요" if bare and heavy else f"그래서 {foe} 기물이 킹 옆으로 들어오기 쉬워요"


def _chain_hit(v: View) -> str:
    up = _chain(v)
    return f"그래서 이 폰이 무너지면 {josa(v.name(up[0]), '도/도')} 받쳐 줄 폰을 잃어요" if up else ""


TERMS: dict[str, Term] = {t.key: t for t in (
    # 칸과 기물의 자리
    Term("outpost", "전초기지", ("minor", "foe_half", "pawn_backed", "unchased"), True, ("아웃포스트",), _go_on),
    Term("weak_square", "약한 칸", ("foe_half", "unchased"), True, ("구멍",), lambda v: f"그래서 {side_name(v.side)} 기물이 여기 서면 폰에 쫓기지 않아요", "cell", False),
    Term("blockade", "블로케이드", ("minor", "blocks_passer"), True, ("봉쇄", "길막"), lambda v: f"그래서 {josa(v.name(v.front or 0), '은/는')} 더 나아가지 못해요"),
    Term("bad_bishop", "나쁜 비숍", ("bishop", "own_pawns_same_shade", "walled_in"), False, ("배드 비숍",), lambda v: "그래서 이 비숍은 공격에도 수비에도 힘을 보태기 어려워요"),
    Term("fianchetto", "피앙케토 비숍", ("bishop", "long_diagonal", "diagonal_clear"), True, ("피안케토",), lambda v: f"그래서 {names([s for s in v.board.attacks(v.square) if s in (chess.D4, chess.E4, chess.D5, chess.E5)][:2])}까지 멀리서 눌러요" if any(s in (chess.D4, chess.E4, chess.D5, chess.E5) for s in v.board.attacks(v.square)) else ""),
    Term("bishop_pair", "비숍 페어", ("two_bishops", "foe_lacks_pair"), True, ("비숍 쌍", "투 비숍"), lambda v: "그래서 밝은 칸과 어두운 칸을 모두 비숍으로 다룰 수 있어요", "king"),
    Term("opposite_bishops", "반대색 비숍", ("opposite_bishops",), None, ("이색 비숍",), lambda v: "그래서 한쪽 비숍이 노리는 칸을 상대 비숍은 지켜 주지 못해요", "king", False),
    # 폰 구조
    Term("backward", "뒤처진 폰", ("pawn", "pawns_beside_ahead", "front_held_by_pawn", "not_doubled"), False, ("백워드 폰",), _burden),
    Term("isolated", "고립된 폰", ("pawn", "no_pawn_beside"), False, ("고립 폰", "아이솔레이티드 폰"), _burden),
    Term("iqp", "고립된 퀸 폰", ("pawn", "no_pawn_beside", "d_file"), None, ("IQP", "아이솔라니"), _burden, told=False),
    Term("doubled", "겹친 폰", ("pawn", "doubled"), False, ("더블 폰", "이중 폰"), lambda v: "그래서 두 폰이 서로 지켜 주지 못해요"),
    Term("passed", "통과한 폰", ("pawn", "passed"), True, ("통과 폰", "패스트 폰"), _race),
    Term("protected_passer", "보호받는 통과한 폰", ("pawn", "passed", "pawn_backed"), True, (), lambda v: f"{_race(v)}. 폰이 받쳐 줘서 기물로 잡기도 어려워요"),
    Term("connected_passers", "연결된 통과한 폰", ("pawn", "passed", "passed_beside"), True, ("연결 통과 폰",), _race),
    Term("hanging_pawns", "행잉 폰", ("pawn", "hanging_pair", "file_half_open_foe"), None, (), lambda v: "그래서 가운데 칸을 함께 지키지만, 공격받으면 기물로 지켜야 해요"),
    Term("chain_base", "폰 사슬의 밑동", ("pawn", "chain_base"), None, ("폰 체인의 밑동", "폰 체인 베이스"), _chain_hit, told=False),
    # 줄
    Term("open_file", "열린 파일", ("file_open",), None, ("오픈 파일",), _enter, "cell", False),
    Term("half_open_file", "반열린 파일", ("file_half_open",), True, ("하프 오픈 파일", "세미 오픈 파일"), _enter, "cell", False),
    Term("rook_open_file", "열린 파일의 룩", ("rook", "file_open"), True, (), _enter),
    Term("rook_seventh", "7랭크 룩", ("rook", "seventh", "seventh_prey"), True, ("일곱째 줄의 룩",), _seventh),
    Term("battery", "배터리", ("lined_up", "line_aims"), True, (), _line_end),
    Term("pin", "핀", ("piece", "pinned"), False, ("핀에 걸린 기물",), _held),
    Term("pinner", "핀을 건 기물", ("piece", "pins"), True, (), _holding, told=False),
    # 수비와 킹
    Term("trapped", "갇힌 기물", ("piece", "attacked", "no_exits"), False, (), lambda v: f"그래서 {side_name(not v.side)}이 잡으러 오면 달아나지 못해요", told=False),
    Term("passive", "활동성이 떨어지는 기물", ("piece", "few_exits"), False, ("패시브한 기물", "소극적인 기물"), lambda v: "그래서 다른 곳을 도우러 가기 어려워요", told=False),
    Term("loose", "보호받지 않는 기물", ("piece", "undefended"), False, ("무방비 기물", "루스 피스"), lambda v: "그래서 다른 것과 함께 공격받으면 포크에 걸리기 쉬워요", told=False),
    Term("hanging", "공짜로 잡히는 기물", ("piece", "loses_exchange"), False, ("행잉 피스",), lambda v: "그래서 지키거나 피해야 해요", told=False),
    Term("overloaded", "과부하된 기물", ("piece", "overloaded"), False, ("과부하",), _tied_down),
    Term("king_center", "가운데 남은 킹", ("king", "in_center", "foe_queen"), False, ("센터에 남은 킹",), _king_open, "king"),
    Term("exposed_king", "노출된 킹", ("king", "foe_queen", "shield_broken", "king_file_bare"), False, ("폰 방패가 무너진 킹", "열린 킹"), _king_open, "king"),
    Term("back_rank", "백랭크 약점", ("king", "no_air", "back_rank_thin", "foe_heavy"), False, ("백 랭크", "숨구멍 없는 킹", "루프트 없음"), lambda v: f"그래서 {side_name(not v.side)}의 룩이나 퀸이 첫 줄로 들어오면 메이트가 될 수 있어요", "king"),
)}  # fmt: skip


def called_at(term: Term, square: chess.Square) -> str:
    """'d파일', 'd5'."""
    return f"{chess.FILE_NAMES[chess.square_file(square)]}파일" if set(term.parts) & {"file_open", "file_half_open"} and term.where == "cell" else chess.square_name(square)


def custom(name: str, parts: Iterable[str]) -> Term:
    """목록에 없는 말을 모델이 사실로 풀어 적은 것."""
    told = tuple(dict.fromkeys(parts))
    if not told or any(p not in FACTS for p in told):
        raise ValueError(f"모르는 사실: {', '.join(p for p in told if p not in FACTS) or '비어 있음'}")
    return Term(f"custom:{name}", name, told, told=False)


def holds(term: Term, board: chess.Board, square: chess.Square, side: chess.Color) -> bool:
    view = View(board, square, side)
    return all(FACTS[p].holds(view) for p in term.parts)


def subject(term: Term, board: chess.Board, square: chess.Square | None, side: chess.Color | None) -> tuple[chess.Square, chess.Color] | None:
    """말한 칸과 편에서 주인공을 정한다. 기물이 있는 칸이면 그 기물의 편이다."""
    if term.where == "king":
        side = side if side is not None else board.color_at(square) if square is not None else None
        home = None if side is None else board.king(side)
        return None if home is None or side is None else (home, side)
    if square is None:
        return None
    there = board.color_at(square)
    if term.where == "cell":
        return (square, side if side is not None else there if there is not None else board.turn)
    return None if there is None else (square, there)


def check(term: Term, board: chess.Board, square: chess.Square, side: chess.Color) -> Checked:
    """맞으면 사실마다의 까닭을, 틀리면 어긋난 사실을 말한다."""
    view, mark = View(board, square, side), Mark(term, square, side)
    off = [FACTS[p] for p in term.parts if not FACTS[p].holds(view)]
    if off:
        return Checked(mark, False, tuple(f.no(view) for f in off[:ALMOST]))
    return Checked(mark, True, tuple(t for p in term.parts if (t := FACTS[p].yes(view))), term.so(view))


def marks(board: chess.Board, terms: Iterable[Term] | None = None) -> list[Mark]:
    """이 판에서 참인 용어. 칸을 부르는 말은 너무 많아서 기물과 편을 부르는 것만 든다."""
    found = []
    for term in TERMS.values() if terms is None else terms:
        for side in (chess.WHITE, chess.BLACK):
            spots = [board.king(side)] if term.where == "king" else list(chess.SquareSet(board.occupied_co[side]))
            if term.where != "cell":
                found += [Mark(term, s, side) for s in spots if s is not None and holds(term, board, s, side)]
    return found


def undone(mark: Mark, board: chess.Board, most: int = 5) -> list[chess.Board]:
    """주인공 기물 하나만 옮겨 그 이름이 틀리게 만든 판들. 옮긴 자리에서 당장 잡거나 잡히는 판은 뺀다."""
    term, side, kind = mark.term, mark.side, board.piece_type_at(mark.square)
    if term.where == "cell" or kind is None or kind == chess.KING and "king" not in term.parts:
        return []
    if term.key in ("backward", "isolated", "iqp"):  # 폰은 그대로 두고 옆에서 지켜 줄 폰을 놓는다
        found = repaired(board, Weakness(Kind.BACKWARD if term.key == "backward" else Kind.ISOLATED, side, mark.square))
        return [b for b in found if not holds(term, b, mark.square, side) and not _stirred(board, b)][:most]
    found = []
    for spot in sorted(chess.SquareSet(~board.occupied & chess.BB_ALL), key=lambda s: chess.square_distance(s, mark.square)):
        rank = chess.square_rank(spot) if side else 7 - chess.square_rank(spot)
        if (kind == chess.PAWN and not 1 <= rank <= 3) or (kind == chess.KING and (rank > 0 or chess.square_file(spot) in (3, 4))) or (kind not in (chess.PAWN, chess.KING) and rank > 3):
            continue
        then = board.copy(stack=False)
        then.set_piece_at(spot, then.remove_piece_at(mark.square))
        if (ready := tidy(then)) is None or holds(term, ready, spot, side) or _stirred(board, ready):
            continue
        found.append(ready)
        if len(found) == most:
            break
    return found


def _stirred(was: chess.Board, now: chess.Board) -> bool:
    """고치면서 없던 위협이 생겼나. 그러면 이름이 아니라 그 위협의 값을 재게 된다."""
    if now.is_check() != was.is_check():
        return True
    for color in (chess.WHITE, chess.BLACK):
        if _at_risk(now, color) - _at_risk(was, color) > 0:
            return True
    return False


def _at_risk(board: chess.Board, side: chess.Color) -> int:
    """side의 기물 가운데 상대 차례라면 그냥 잡히는 것의 수."""
    free = board if board.turn != side else skip(board)
    return 0 if free is None else sum(best_exchange(free, s) >= 80 for s in chess.SquareSet(board.occupied_co[side] & ~board.kings))


def weight(scores: list[int], now: int) -> int | None:
    """고친 판들과 견준 차이. 고친 자리마다 말이 다르면 모른다고 한다."""
    if len(scores) < 2:
        return None
    gaps = [now - s for s in scores]
    middle = int(median(gaps))
    same = sum((g > 0) == (middle > 0) for g in gaps)
    return middle if same >= 0.75 * len(gaps) else 0


__all__ = ["TERMS", "Checked", "Mark", "Term", "called_at", "check", "custom", "holds", "marks", "subject", "undone", "weight"]
