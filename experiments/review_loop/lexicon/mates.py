"""메이트의 모양. 메이트가 된 마지막 판을 보고, 누가 체크하고 누가 달아날 칸을 막는지로 이름을 정한다."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property

import chess

from experiments.review_loop.lexicon.line import Line
from experiments.review_loop.lexicon.shape import (
    BISHOP,
    KING,
    KNIGHT,
    PAWN,
    QUEEN,
    ROOK,
    officers,
    own,
)
from experiments.review_loop.lexicon.word import (
    MATES,
    Hit,
    eul,
    eun,
    iga,
    line_word,
    mate_word,
    me,
    names,
    piece,
    wa,
)
from experiments.review_loop.outlook.weak import rank_of

CORNERS = (chess.A1, chess.H1, chess.A8, chess.H8)


@dataclass(frozen=True)
class Mate:
    """메이트된 판을 나눠 본 것."""

    b: chess.Board

    @property
    def lost(self) -> chess.Color:
        return self.b.turn

    @property
    def won(self) -> chess.Color:
        return not self.b.turn

    @cached_property
    def king(self) -> chess.Square:
        found = self.b.king(self.lost)
        assert found is not None
        return found

    @cached_property
    def by(self) -> list[chess.Square]:
        return list(self.b.checkers())

    @property
    def one(self) -> chess.Square:
        """체크하는 기물. 둘이면 처음 것."""
        return self.by[0]

    def kind(self, square: chess.Square) -> chess.PieceType | None:
        return self.b.piece_type_at(square)

    @cached_property
    def around(self) -> chess.SquareSet:
        return chess.SquareSet(chess.BB_KING_ATTACKS[self.king])

    @cached_property
    def walls(self) -> chess.SquareSet:
        """제 기물에 막힌 칸."""
        return self.around & self.b.occupied_co[self.lost]

    def guards(self, square: chess.Square, *kinds: chess.PieceType) -> list[chess.Square]:
        """이긴 쪽에서 그 칸을 겨누는 기물. 킹이 비킨 뒤까지 보려고 킹은 없는 셈 친다."""
        bare = self.b.copy(stack=False)
        bare.remove_piece_at(self.king)
        return [s for s in bare.attackers(self.won, square) if not kinds or self.kind(s) in kinds]

    def near(self, square: chess.Square) -> bool:
        return chess.square_distance(square, self.king) == 1

    def straight(self, square: chess.Square) -> bool:
        return chess.square_file(square) == chess.square_file(self.king) or chess.square_rank(square) == chess.square_rank(self.king)

    @cached_property
    def edges(self) -> list[chess.SquareSet]:
        """킹이 선 가장자리 줄."""
        rows = (chess.BB_RANK_1, chess.BB_RANK_8, chess.BB_FILE_A, chess.BB_FILE_H)
        return [chess.SquareSet(r) for r in rows if r >> self.king & 1]

    def inner(self, edge: chess.SquareSet) -> list[chess.Square]:
        """가장자리에 갇힌 킹이 판 안쪽으로 나갈 칸."""
        return [s for s in self.around if s not in edge]

    def say(self, square: chess.Square) -> str:
        return piece(self.b, square)


Seen = Iterable[tuple[Iterable[chess.Square], str]]


def _mate(key: str, name: str, en: str, means: str, *also: str, note: str = "") -> Callable[[Callable[[Mate], Seen]], Callable[[Mate], Seen]]:
    def keep(look: Callable[[Mate], Seen]) -> Callable[[Mate], Seen]:
        def seen(b: chess.Board) -> Iterable[Hit]:
            if b.is_checkmate():
                m = Mate(b)
                for squares, why in look(m):
                    yield (*squares, m.king), m.won, why
                    return

        mate_word(key, name, en, means, *also, note=note)(seen)
        return look

    return keep


# --- 가장자리에 갇힌 킹 --------------------------------------------------------------------


@_mate("back_rank_mate", "백랭크 메이트", "Back-Rank Mate", "첫 줄의 킹이 제 폰에 막혀 위로 나가지 못할 때, 룩이나 퀸이 그 줄에서 하는 메이트.", "백랭크", "뒷줄 메이트")
def _back(m: Mate) -> Seen:
    home = chess.SquareSet(chess.BB_RANK_1 if m.lost else chess.BB_RANK_8)
    if m.king in home and m.one in home and m.kind(m.one) in (ROOK, QUEEN):
        up = m.inner(home)
        held = [s for s in up if s in m.walls]
        if len(held) >= len(up) - 1 and any(m.kind(s) == PAWN for s in held):
            yield m.by, f"{iga(names(held))} 제 기물에 막혀서, 첫 줄의 킹이 {m.say(m.one)}의 체크를 피할 수 없어요"


@_mate("ladder_mate", "래더 메이트", "Ladder Mate", "룩 둘이나 퀸과 룩이 줄을 하나씩 번갈아 막으며 킹을 가장자리로 몰아 하는 메이트.", "사다리 메이트", "롤러 메이트")
def _ladder(m: Mate) -> Seen:
    for edge in m.edges:
        if m.one in edge and m.kind(m.one) in (ROOK, QUEEN) and not m.walls:
            up = m.inner(edge)
            row = [s for s in own(m.b, m.won, ROOK, QUEEN) if s != m.one and all(s in m.guards(u) or s == u for u in up)]
            if row:
                yield (m.one, row[0]), f"{iga(m.say(row[0]))} 옆줄을 막고 {iga(m.say(m.one))} 가장자리 줄에서 체크해요"


@_mate("greco_mate", "그레코 메이트", "Greco's Mate", "비숍이 대각선으로 달아날 칸을 막고, 룩이나 퀸이 가장자리 줄에서 하는 메이트.")
def _greco(m: Mate) -> Seen:
    for edge in m.edges:
        side = edge in (chess.SquareSet(chess.BB_FILE_A), chess.SquareSet(chess.BB_FILE_H))
        if side and m.king in CORNERS and m.one in edge and m.kind(m.one) in (ROOK, QUEEN):
            next_door = [s for s in m.inner(edge) if chess.square_rank(s) == chess.square_rank(m.king)]
            held = [s for s in m.inner(edge) if s in m.walls]
            if next_door and (by := m.guards(next_door[0], BISHOP)) and held:
                yield (m.one, by[0]), f"{iga(m.say(by[0]))} {eul(chess.square_name(next_door[0]))} 막고 {iga(m.say(m.one))} 가장자리 줄에서 체크해요"


@_mate("anastasias_mate", "아나스타시아 메이트", "Anastasia's Mate", "가장자리의 킹이 제 기물과 나이트에 막혀 나오지 못할 때, 룩이나 퀸이 그 가장자리 줄에서 하는 메이트.")
def _anastasia(m: Mate) -> Seen:
    for edge in m.edges:
        if m.king in CORNERS or m.one not in edge or m.kind(m.one) not in (ROOK, QUEEN):
            continue
        up = m.inner(edge)
        knights = {n for s in up for n in m.guards(s, KNIGHT)}
        if any(s in m.walls for s in up) and any(sum(n in m.guards(s, KNIGHT) for s in up) >= 2 for n in knights):
            n = next(iter(knights))
            yield (m.one, n), f"{iga(m.say(n))} 달아날 칸을 막고, 제 기물에도 막힌 킹을 {iga(m.say(m.one))} 가장자리에서 체크해요"


@_mate("opera_mate", "오페라 메이트", "Opera Mate", "룩이 첫 줄에서 킹 바로 옆까지 들어가 메이트하고, 멀리서 비숍이 그 룩을 지키는 모양. 모피의 오페라 대국에서 이름이 왔다.", note="Lichess의 이름표는 비숍이 지키는 룩의 메이트를 모두 부르지만, 여기서는 첫 줄의 모양만 부른다.")
def _opera(m: Mate) -> Seen:
    home = chess.SquareSet(chess.BB_RANK_1 if m.lost else chess.BB_RANK_8)
    if m.king in home and m.one in home and m.near(m.one) and m.kind(m.one) == ROOK and m.walls and (by := [s for s in m.b.attackers(m.won, m.one) if m.kind(s) == BISHOP]):
        yield (m.one, by[0]), f"{iga(m.say(by[0]))} 지키는 {iga(m.say(m.one))} 첫 줄에서 킹 바로 옆까지 들어가 체크해요"


@_mate("pillsbury_mate", "필스버리 메이트", "Pillsbury's Mate", "룩이 열린 파일에서 체크하고, 비숍이 구석으로 달아날 칸을 막는 메이트.", note="Lichess의 이름표는 비숍이 거드는 룩의 메이트를 폭넓게 부르지만, 여기서는 원래의 모양만 부른다.")
def _pillsbury(m: Mate) -> Seen:
    home = chess.SquareSet(chess.BB_RANK_1 if m.lost else chess.BB_RANK_8)
    f = chess.square_file(m.king)
    if m.king in home and f in (1, 6) and m.kind(m.one) == ROOK and chess.square_file(m.one) == f:
        corner = m.king + (1 if f == 6 else -1)
        if by := m.guards(corner, BISHOP):
            yield (m.one, by[0]), f"{iga(m.say(m.one))} 열린 파일에서 체크하고, {iga(m.say(by[0]))} {eul(chess.square_name(corner))} 막아요"


@_mate("morphy_mate", "모피 메이트", "Morphy's Mate", "룩이 옆 파일을 막아 가장자리에 갇힌 킹을 비숍이 대각선으로 메이트하는 것.")
def _morphy(m: Mate) -> Seen:
    if chess.square_file(m.king) in (0, 7) and m.kind(m.one) == BISHOP and m.walls:
        out = [s for s in m.around if s not in m.walls and chess.square_rank(s) == chess.square_rank(m.king)]
        if out and (by := m.guards(out[0], ROOK)):
            yield (m.one, by[0]), f"{iga(m.say(by[0]))} 옆 파일을 막고 {iga(m.say(m.one))} 가장자리의 킹을 대각선으로 체크해요"


# --- 나이트가 하는 메이트 --------------------------------------------------------------------


@_mate("smothered_mate", "스머더드 메이트", "Smothered Mate", "제 기물에 둘러싸여 움직일 수 없는 킹을 나이트가 메이트하는 것.", "질식 메이트")
def _smothered(m: Mate) -> Seen:
    if len(m.by) == 1 and m.kind(m.one) == KNIGHT and m.walls == m.around:
        yield m.by, f"킹이 {names(list(m.walls))}의 제 기물에 둘러싸여 {m.say(m.one)}의 체크를 피할 수 없어요"


@_mate("corner_mate", "코너 메이트", "Corner Mate", "다른 기물이 옆줄을 막아 구석에 갇힌 킹을 나이트가 메이트하는 것.", "구석 메이트")
def _corner(m: Mate) -> Seen:
    if m.king in CORNERS and m.kind(m.one) == KNIGHT and m.walls != m.around:
        by = sorted({g for s in m.around if s not in m.walls for g in m.guards(s) if g != m.one})
        if by:
            yield (m.one, by[0]), f"{iga(m.say(by[0]))} 달아날 칸을 막고 {iga(m.say(m.one))} 구석의 킹을 체크해요"


@_mate("arabian_mate", "아라비안 메이트", "Arabian Mate", "구석의 킹 바로 옆에 룩이 붙어 메이트하고, 나이트가 그 룩을 지키며 남은 칸도 막는 모양.")
def _arabian(m: Mate) -> Seen:
    if m.king in CORNERS and m.kind(m.one) == ROOK and m.near(m.one):
        out = [s for s in m.around if s != m.one and chess.square_file(s) != chess.square_file(m.king) and chess.square_rank(s) == chess.square_rank(m.king) or chess.square_rank(s) != chess.square_rank(m.king) and chess.square_file(s) == chess.square_file(m.king) and s != m.one]
        for n in m.b.attackers(m.won, m.one):
            if m.kind(n) == KNIGHT and all(s in m.b.attacks(n) for s in out):
                yield (m.one, n), f"{iga(m.say(n))} {eul(m.say(m.one))} 지키면서 {eul(names(out))} 막아요"


@_mate("hook_mate", "훅 메이트", "Hook Mate", "룩이 킹 옆에서 메이트하고, 그 룩은 나이트가, 나이트는 폰이 지키는 모양.", "갈고리 메이트")
def _hook(m: Mate) -> Seen:
    if m.kind(m.one) == ROOK and m.near(m.one):
        for n in m.b.attackers(m.won, m.one):
            props = [p for p in m.b.attackers(m.won, n) if m.kind(p) == PAWN]
            if m.kind(n) == KNIGHT and m.near(n) and props:
                yield (m.one, n, props[0]), f"{iga(m.say(m.one))} 체크하고, {iga(m.say(n))} 룩을, {iga(m.say(props[0]))} 나이트를 지켜요"


@_mate("vukovic_mate", "부코비치 메이트", "Vukovic Mate", "가장자리 킹 바로 앞에 룩이 붙어 메이트하고, 셋째 기물이 룩을 지키며 나이트가 남은 칸을 막는 모양.")
def _vukovic(m: Mate) -> Seen:
    if m.edges and m.kind(m.one) == ROOK and m.near(m.one) and m.one not in m.edges[0]:
        knights = [n for n in own(m.b, m.won, KNIGHT) if chess.square_distance(n, m.king) == 2 and m.straight(n)]
        props = [p for p in m.b.attackers(m.won, m.one) if p not in knights]
        if knights and props:
            yield (m.one, knights[0], props[0]), f"{iga(m.say(props[0]))} {eul(m.say(m.one))} 지키고, {iga(m.say(knights[0]))} 남은 칸을 막아요"


@_mate("legals_mate", "리걸 메이트", "Legal's Mate", "퀸을 내주고, 나이트와 비숍 같은 작은 기물들로 가운데 나온 킹을 메이트하는 것.")
def _legal(m: Mate) -> Seen:
    home = chess.E7 if not m.lost else chess.E2
    crew = [s for s in officers(m.b, m.won) if s in m.by or any(s in m.guards(t) for t in m.around)]
    if m.king == home and m.kind(m.one) == KNIGHT and {m.kind(s) for s in crew} <= {KNIGHT, BISHOP} and not m.b.pieces(QUEEN, m.won) and m.b.pieces(QUEEN, m.lost) and len(crew) >= 3:
        yield crew, f"퀸 없이 {names(crew)}의 작은 기물들이 {chess.square_name(m.king)}의 킹을 잡아요"


# --- 퀸이 하는 메이트 -----------------------------------------------------------------------


@_mate("epaulette_mate", "에폴렛 메이트", "Epaulette Mate", "킹의 양옆이 제 기물에 막혀 있고, 퀸이나 룩이 정면에서 하는 메이트. 양옆의 기물이 견장처럼 보인다.", "견장 메이트")
def _epaulette(m: Mate) -> Seen:
    if m.kind(m.one) in (QUEEN, ROOK) and m.straight(m.one):
        upright = chess.square_file(m.one) == chess.square_file(m.king)
        line = chess.BB_RANKS[chess.square_rank(m.king)] if upright else chess.BB_FILES[chess.square_file(m.king)]
        beside = [s for s in m.around if line >> s & 1]
        if len(beside) == 2 and all(s in m.walls for s in beside):
            yield (m.one, *beside), f"킹 양옆의 {iga(names(beside))} 제 기물에 막혀 있고 {iga(m.say(m.one))} 정면에서 체크해요"


def _blocked_tail(m: Mate) -> list[chess.Square]:
    """퀸이 바로 옆에서 체크할 때, 퀸이 겨누지 못하는 칸."""
    return [s for s in m.around if s != m.one and m.one not in m.guards(s)]


@_mate("dovetail_mate", "도브테일 메이트", "Dovetail Mate", "지켜지는 퀸이 킹의 대각선 바로 옆에서 체크하고, 퀸이 못 막는 두 칸은 제 기물에 막힌 메이트.", "코치오 메이트", "비둘기꼬리 메이트")
def _dovetail(m: Mate) -> Seen:
    tail = _blocked_tail(m) if m.kind(m.one) == QUEEN and m.near(m.one) and not m.straight(m.one) else []
    if len(tail) == 2 and not m.edges and all(s in m.walls for s in tail):
        yield (m.one, *tail), f"{iga(m.say(m.one))} 대각선으로 붙어 체크하고, 남은 {eun(names(tail))} 제 기물에 막혔어요"


@_mate("swallows_tail_mate", "스왈로스 테일 메이트", "Swallow's Tail Mate", "지켜지는 퀸이 킹 정면에 붙어 체크하고, 뒤쪽 대각선 두 칸은 제 기물에 막힌 메이트.", "게리동 메이트", "제비꼬리 메이트")
def _swallow(m: Mate) -> Seen:
    tail = _blocked_tail(m) if m.kind(m.one) == QUEEN and m.near(m.one) and m.straight(m.one) else []
    if len(tail) == 2 and all(s in m.walls for s in tail):
        yield (m.one, *tail), f"{iga(m.say(m.one))} 정면에 붙어 체크하고, 뒤쪽의 {eun(names(tail))} 제 기물에 막혔어요"


def _queen_with_pawn(m: Mate, front: bool) -> Seen:
    if m.kind(m.one) == QUEEN and m.near(m.one) and m.edges and (m.straight(m.one) == front):
        props = [p for p in m.b.attackers(m.won, m.one) if m.kind(p) == PAWN]
        if props and len(m.b.attackers(m.won, m.one)) == 1:
            yield (m.one, props[0]), f"{iga(m.say(props[0]))} {eul(m.say(m.one))} 지켜 줘서 킹이 잡지 못해요"


@_mate("damiano_mate", "다미아노 메이트", "Damiano's Mate", "폰이 지켜 주는 퀸이 킹의 대각선 옆 칸에 붙어 하는 메이트. 흔히 룩을 먼저 내주어 킹을 끌어낸다.", note="롤리 메이트와 모양이 아주 비슷하다. 퀸이 킹의 대각선에 붙으면 다미아노, 정면에 붙으면 롤리로 나누었다.")
def _damiano(m: Mate) -> Seen:
    return _queen_with_pawn(m, False)


@_mate("lolli_mate", "롤리 메이트", "Lolli's Mate", "여섯째 줄까지 나간 폰이 지켜 주는 퀸이 킹 정면에 붙어 하는 메이트.")
def _lolli(m: Mate) -> Seen:
    return _queen_with_pawn(m, True)


@_mate("max_lange_mate", "막스 랑게 메이트", "Max Lange's Mate", "비숍이 지켜 주는 퀸이 캐슬링한 킹 바로 옆에 붙어 하는 메이트.")
def _max(m: Mate) -> Seen:
    if m.kind(m.one) == QUEEN and m.near(m.one) and not m.straight(m.one) and rank_of(m.king, m.lost) <= 1 and chess.square_file(m.king) in (0, 1, 6, 7):
        props = list(m.b.attackers(m.won, m.one))
        if [m.kind(p) for p in props] == [BISHOP]:
            yield (m.one, props[0]), f"{iga(m.say(props[0]))} {eul(m.say(m.one))} 지켜 줘서 킹이 잡지 못해요"


@_mate("triangle_mate", "트라이앵글 메이트", "Triangle Mate", "킹 바로 옆의 퀸을 같은 줄의 룩이 두 칸 떨어져 지키는 메이트. 세 기물이 세모꼴을 이룬다.")
def _triangle(m: Mate) -> Seen:
    if m.kind(m.one) == QUEEN and m.near(m.one):
        for r in m.b.attackers(m.won, m.one):
            if m.kind(r) == ROOK and chess.square_distance(r, m.one) == 2 and chess.square_distance(r, m.king) <= 2 + m.straight(m.one):
                yield (m.one, r), f"{iga(m.say(r))} 두 칸 떨어져 {eul(m.say(m.one))} 지켜요"


@_mate("kill_box_mate", "킬박스 메이트", "Kill Box Mate", "퀸이 룩을 지키고, 둘이 가로세로 세 칸인 네모의 마주 보는 구석에서 그 안의 킹을 가두는 메이트.")
def _killbox(m: Mate) -> Seen:
    for r in own(m.b, m.won, ROOK):
        for q in m.guards(r, QUEEN):
            files, ranks = (sorted((f(r), f(q), f(m.king))) for f in (chess.square_file, chess.square_rank))
            wide = abs(chess.square_file(q) - chess.square_file(r)) == 2 == abs(chess.square_rank(q) - chess.square_rank(r))
            if wide and files[2] - files[0] == 2 == ranks[2] - ranks[0] and (r in m.by or q in m.by):
                yield (r, q), f"{iga(m.say(q))} {eul(m.say(r))} 지키면서 둘이 킹을 좁은 네모 안에 가둬요"


@_mate("balestra_mate", "발레스트라 메이트", "Balestra Mate", "비숍이 체크하고, 퀸이 대각선과 세로로 달아날 칸을 모두 막는 메이트.")
def _balestra(m: Mate) -> Seen:
    if m.kind(m.one) == BISHOP and len(m.by) == 1:
        for q in own(m.b, m.won, QUEEN):
            held = [s for s in m.around if s != m.one and s not in m.walls and m.one not in m.guards(s)]
            if held and all(q in m.guards(s) for s in held) and chess.square_distance(q, m.king) == 2 and not m.straight(q):
                yield (m.one, q), f"{iga(m.say(m.one))} 체크하고 {iga(m.say(q))} {eul(names(held))} 모두 막아요"


@_mate("scholars_mate", "스콜라 메이트", "Scholar's Mate", "게임 처음에 비숍이 지켜 주는 퀸이 f7(흑이면 f2)을 잡아 하는 메이트.", "네 수 메이트", "학자의 메이트")
def _scholar(m: Mate) -> Seen:
    spot, home = (chess.F7, chess.E8) if not m.lost else (chess.F2, chess.E1)
    if m.king == home and m.one == spot and m.kind(spot) == QUEEN and m.b.fullmove_number <= 10:
        props = [p for p in m.b.attackers(m.won, spot) if m.kind(p) == BISHOP]
        if props and m.b.has_castling_rights(m.lost):
            yield (spot, props[0]), f"{iga(m.say(props[0]))} 지켜 주는 퀸이, 킹만 지키던 {eul(chess.square_name(spot))} 잡았어요"


@_mate("fools_mate", "풀스 메이트", "Fool's Mate", "f폰과 g폰을 밀어 킹 옆 대각선을 열어 준 탓에 몇 수 만에 퀸에게 당하는 가장 빠른 메이트.", "바보 메이트")
def _fool(m: Mate) -> Seen:
    home = chess.E1 if m.lost else chess.E8
    if m.king == home and m.kind(m.one) in (QUEEN, BISHOP) and m.b.fullmove_number <= 6 and not m.straight(m.one) and chess.square_file(m.one) > 4 and not m.near(m.one):
        yield m.by, f"킹 옆의 대각선이 열려서 {iga(m.say(m.one))} 바로 체크해요"


# --- 비숍이 하는 메이트 ----------------------------------------------------------------------


def _slope(a: chess.Square, b: chess.Square) -> int:
    return 1 if (chess.square_file(a) - chess.square_file(b)) * (chess.square_rank(a) - chess.square_rank(b)) > 0 else -1


@_mate("boden_mate", "보덴 메이트", "Boden's Mate", "비숍 둘이 서로 엇갈린 대각선으로 킹을 메이트하는 것. 흔히 퀸사이드로 캐슬링한 킹이 당한다.", "크리스크로스 메이트")
def _boden(m: Mate) -> Seen:
    if m.kind(m.one) != BISHOP or len(m.by) != 1:
        return
    for other in own(m.b, m.won, BISHOP):
        held = [s for s in m.around if other in m.guards(s) and s not in m.walls]
        if other != m.one and held and m.walls and _slope(m.one, m.king) != _slope(other, held[0]):
            rest = [s for s in m.around if s not in m.walls and s not in held and m.one not in m.guards(s)]
            if not rest:
                yield (m.one, other), f"{wa(m.say(m.one))} {iga(m.say(other))} 엇갈린 두 대각선으로 킹을 가둬요"


@_mate("blackburne_mate", "블랙번 메이트", "Blackburne's Mate", "나이트가 지켜 주는 비숍이 킹 바로 옆에서 체크하고, 다른 비숍이 먼 대각선에서 달아날 칸을 막는 메이트.")
def _blackburne(m: Mate) -> Seen:
    if m.kind(m.one) == BISHOP and m.near(m.one):
        props = [p for p in m.b.attackers(m.won, m.one) if m.kind(p) == KNIGHT]
        far = [o for o in own(m.b, m.won, BISHOP) if o != m.one and any(o in m.guards(s) for s in m.around)]
        if props and far:
            yield (m.one, props[0], far[0]), f"{iga(m.say(props[0]))} {eul(m.say(m.one))} 지키고, {iga(m.say(far[0]))} 달아날 칸을 막아요"


@_mate("reti_mate", "레티 메이트", "Reti's Mate", "제 기물 여럿에 갇힌 킹을, 룩이나 퀸이 지켜 주는 비숍이 메이트하는 것. 레티의 짧은 대국에서 이름이 왔다.")
def _reti(m: Mate) -> Seen:
    if m.kind(m.one) == BISHOP and len(m.walls) >= 3:
        props = [p for p in m.b.attackers(m.won, m.one) if m.kind(p) in (ROOK, QUEEN) and chess.square_file(p) == chess.square_file(m.one)]
        if props:
            yield (m.one, props[0]), f"킹이 {names(list(m.walls))}의 제 기물에 갇혔고, {iga(m.say(props[0]))} 지켜 주는 비숍이 체크해요"


# --- 홀로 남은 킹 ------------------------------------------------------------------------

for _key, _name, _en, _crew, _means, _also in (
    ("rook_mate", "킹과 룩 메이트", "King and Rook Mate", [ROOK], "킹과 룩만으로 홀로 남은 킹을 가장자리에 몰아 하는 기본 메이트.", ("킹+룩 메이트",)),
    ("queen_mate", "킹과 퀸 메이트", "King and Queen Mate", [QUEEN], "킹과 퀸만으로 홀로 남은 킹을 잡는 기본 메이트. 스테일메이트를 조심해야 한다.", ("킹+퀸 메이트",)),
    ("bishop_knight_mate", "비숍과 나이트 메이트", "Bishop and Knight Mate", [KNIGHT, BISHOP], "킹, 비숍, 나이트로 홀로 남은 킹을 비숍이 다니는 색의 구석으로 몰아 하는 메이트.", ("비숍 나이트 메이트",)),
    ("two_bishops_mate", "두 비숍 메이트", "Two Bishops Mate", [BISHOP, BISHOP], "킹과 비숍 둘로 홀로 남은 킹을 구석으로 몰아 하는 메이트.", ("투 비숍 메이트",)),
):

    @_mate(_key, _name, _en, _means, *_also)
    def _bare(m: Mate, crew: list[chess.PieceType] = _crew, name: str = _name) -> Seen:
        if own(m.b, m.lost) == [m.king] and sorted(m.kind(s) or 0 for s in officers(m.b, m.won)) == sorted(crew) and not m.b.pieces(PAWN, m.won):
            yield officers(m.b, m.won), f"{me(m.won)}의 {name.removesuffix(' 메이트')}만으로 홀로 남은 킹을 잡았어요"


# --- 수순으로 보는 메이트의 말 ------------------------------------------------------------------


@line_word("mate_in_one", "한 수 메이트", "Mate in One", "한 수로 끝나는 메이트.", "1수 메이트")
def _one(line: Line) -> Iterable[Hit]:
    if len(line.moves) >= 1 and line.boards[1].is_checkmate():
        yield (line.moves[0].to_square,), line.side, "이 수로 바로 메이트예요"


@line_word("mate_pattern", "메이트 패턴", "Mate Pattern", "이름이 붙을 만큼 자주 나오는 메이트 모양.", "메이트 모양")
def _pattern(line: Line) -> Iterable[Hit]:
    end = line.boards[-1]
    found = [w.name for w in MATES.values() if w.look(end)]
    if found:
        yield (line.moves[-1].to_square,), not end.turn, f"{eul(found[0])} 이뤄요"


@line_word("philidors_legacy", "필리도르의 유산", "Philidor's Legacy", "퀸을 내주어 킹을 제 기물로 가두고, 나이트로 스머더드 메이트하는 수순.")
def _legacy(line: Line) -> Iterable[Hit]:
    if line.mate and len(line.moves) >= 3 and MATES["smothered_mate"].look(line.boards[-1]):
        i = len(line.moves) - 3
        if line.steps[i].kind == QUEEN and line.moves[i + 1].to_square == line.moves[i].to_square:
            yield (line.moves[i].to_square, line.moves[-1].to_square), line.side, f"{chess.square_name(line.moves[i].to_square)}에서 퀸을 내주어 킹을 가두고 나이트로 메이트해요"


__all__ = ["KING", "Mate"]
