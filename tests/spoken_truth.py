"""코치가 한 말을 판에서 다시 확인하는 도구.

코치의 계산을 빌리지 않는다. 문장에 적힌 칸과 기물을 읽어, "겨눈다", "지킨다", "묶였다" 같은 말이
python-chess의 board.attacks로 참인지 따로 본다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import chess

KINDS = {"킹": 6, "퀸": 5, "룩": 4, "비숍": 3, "나이트": 2, "폰": 1}
_KIND = "|".join(KINDS)
_REF = re.compile(
    rf"(?P<square>[a-h][1-8])(?: (?P<kind>{_KIND}))?(?P<mark>이|가|은|는|을|를|과|와|에게|에|의)?"
)
_AIMS = re.compile(r"겨누|겨눠|겨눈|노리|노려|꽂[혀히]|겹쳐요|겹쳐 있|들어갈 수")
_COUNTS = re.compile(r"공격(?:은|이)? (\d+)개.*?수비(?:는|도)? (\d+)개")
_TEAM = re.compile(r"(백|흑) 기물 (\d+)개가")
_KING = re.compile(r"(백|흑) 킹(?:을|를)")
_STACK = re.compile(rf"(?P<all>[a-h][1-8](?:·[a-h][1-8])+) (?P<kind>{_KIND})")
_STORY = r"겹쳐 (?:백|흑)이|놀고 있어|놀아서|뚫려|뚫리면|비키는 순간|이어서 닿아|비킬 수 없|잡기만 해도|지키지 못해요|수비 \d+개예요|뿐이에요\.$"
_BESIDE = re.compile(r"(백|흑) 킹(과| 바로)? (?:옆|주변|둘레)")


@dataclass(frozen=True)
class Ref:
    square: chess.Square
    mark: str


def lies(board: chess.Board, text: str, *, that: str | None = None) -> list[str]:
    """text에서 판과 어긋나는 주장. that은 '그 룩'처럼 가리키는 말이 뜻하는 칸이다."""
    if that is not None:
        text = re.sub(rf"그 ({_KIND})", rf"{that} \1", text)
    text = _STACK.sub(lambda m: " ".join(f"{s} {m['kind']}과" for s in m["all"].split("·")[:-1]) + f" {m['all'][-2:]} {m['kind']}", text)
    found = _standing(board, text) + _story(board, text)
    if not _refs(text) and not _TEAM.search(text):
        return [f"{problem}: {text} [{board.fen()}]" for problem in found]
    found += _names(board, text) + _files(board, text) + _guards(board, text) + _pins(board, text)
    found += _castling(board, text) + _walls(board, text) + _next_move(board, text)
    if re.search(_STORY, text):
        pass  # _story가 이미 확인했다
    elif counted := _COUNTS.search(text):
        found += _count(board, text, int(counted[1]), int(counted[2]))
    elif "비키면" in text:
        opener, *_ = _refs(text)
        after = board.copy(stack=False)
        after.remove_piece_at(opener.square)
        found += _aims(after, text.split("비키면")[1])
    elif fork := re.search(r"([a-h][1-8])에서 기물 (\d+)개를 함께", text):
        found += _fork(board, _refs(text)[0].square, chess.parse_square(fork[1]), int(fork[2]))
    elif forking := re.search(r"기물 (\d+)개를 함께 노리고", text):
        spot = _refs(text)[0].square
        found += _fork(board, spot, spot, int(forking[1]))
    elif not re.search(r"수순|포크|(?:가면|잡으면|쫓으면) |기물은 (?:하나도 )?없|어떻게", text):
        found += _aims(board, text)
    return [f"{problem}: {text} [{board.fen()}]" for problem in found]


def _refs(text: str) -> list[Ref]:
    """칸과 조사. 'd6 룩과 f1 비숍이'의 앞 기물은 뒤 기물의 조사를 따른다."""
    refs = [Ref(chess.parse_square(m["square"]), m["mark"] or "") for m in _REF.finditer(text)]
    for i in reversed(range(len(refs) - 1)):
        if refs[i].mark in ("과", "와"):
            refs[i] = Ref(refs[i].square, refs[i + 1].mark)
    return refs


def _names(board: chess.Board, text: str) -> list[str]:
    wrong = [
        m[0]
        for m in _REF.finditer(text)
        if m["kind"] and board.piece_type_at(chess.parse_square(m["square"])) != KINDS[m["kind"]]
    ]
    return [f"없는 기물 {name}" for name in wrong]


def _files(board: chess.Board, text: str) -> list[str]:
    found = []
    if m := re.search(r"(반?)열린 ([a-h])파일", text):
        lane = chess.BB_FILES[ord(m[2]) - 97]
        owners = sum(bool(board.pawns & board.occupied_co[c] & lane) for c in chess.COLORS)
        if owners != (1 if m[1] else 0):
            found.append("파일의 폰이 말과 다름")
    if m := re.search(r"([a-h])파일에는 (백|흑) 폰이 없", text):
        if board.pieces(chess.PAWN, m[2] == "백") & chess.BB_FILES[ord(m[1]) - 97]:
            found.append("폰이 있는 파일")
    if m := re.search(r"(백|흑) 킹 앞 ([a-h][1-8])", text):
        color, spot = m[1] == "백", chess.parse_square(m[2])
        home = board.king(color)
        assert home is not None
        if chess.square_distance(home, spot) != 1 or spot in board.pieces(chess.PAWN, color):
            found.append("비지 않은 방패 칸")
    if m := re.search(r"([a-h][1-8]) 룩이 (백|흑) ([a-h][1-8]) 킹을 맨 뒤 줄에", text):
        rook, king = chess.parse_square(m[1]), chess.parse_square(m[3])
        view = board.copy(stack=False)
        view.turn = m[2] == "백"
        steps = [mv for mv in view.legal_moves if mv.from_square == king]
        if any(chess.square_rank(mv.to_square) == chess.square_rank(rook) for mv in steps):
            found.append("킹이 나올 수 있음")
        if chess.square_rank(king) != (0 if m[2] == "백" else 7):
            found.append("맨 뒤 줄이 아님")
    if m := re.search(r"(백|흑) 폰이 못 지키는 ([a-h][1-8])", text):
        square, color = chess.parse_square(m[2]), m[1] == "백"
        rank, file = chess.square_rank(square), chess.square_file(square)
        for pawn in board.pieces(chess.PAWN, color):
            behind = (chess.square_rank(pawn) < rank) == color and chess.square_rank(pawn) != rank
            if abs(chess.square_file(pawn) - file) == 1 and behind:
                found.append("폰이 지킬 수 있는 칸")
    return found


def _aims(board: chess.Board, text: str) -> list[str]:
    found, start = [], 0
    for verb in _AIMS.finditer(text):
        clause, start = text[start : verb.start()], verb.end()
        refs = _refs(clause)
        hunters = [r.square for r in refs if r.mark in ("이", "가", "은", "는")]
        goals = [r.square for r in refs if r.mark in ("을", "를", "에")]
        if not goals:  # '그 룩은 흑 킹 옆의 g7 칸을 노려요'처럼 칸에 조사가 붙지 않은 말
            goals = [r.square for r in refs if r.square not in hunters]
        if king := _KING.search(clause):
            goals += list(board.pieces(chess.KING, king[1] == "백"))
        beside = _BESIDE.search(clause)
        zone = chess.SquareSet()
        if beside:
            home = board.king(beside[1] == "백")
            assert home is not None
            zone = chess.SquareSet(chess.BB_KING_ATTACKS[home])
            if beside[2] == "과":  # '킹과 둘레'
                zone.add(home)
            found += [f"킹 옆이 아닌 {chess.square_name(g)}" for g in goals if g not in zone]
        for hunter in hunters:
            seen = board.attacks(hunter)
            color = board.color_at(hunter)
            if "겹쳐" in text and color is not None:
                # 겹쳐 선 기물은 앞의 자기편을 통해 닿는다
                seen |= chess.SquareSet(g for g in goals if hunter in fire(board, color, g))
            missed = [g for g in goals if g not in seen]
            found += [
                f"{chess.square_name(hunter)}은 {chess.square_name(g)}을 겨누지 않음" for g in missed
            ]
            if beside and not goals and not seen & zone:
                found.append(f"{chess.square_name(hunter)}은 킹 옆을 겨누지 않음")
            friends = [g for g in goals if board.color_at(g) == board.color_at(hunter)]
            found += [f"{chess.square_name(g)}은 자기편" for g in friends]
        if team := _TEAM.search(clause):
            color, spots = team[1] == "백", goals or list(zone)
            army = board.occupied_co[color] & ~board.kings
            if "폰을 빼고" in text:
                army &= ~board.pawns
            actual = {s for g in spots for s in board.attackers(color, g) if chess.BB_SQUARES[s] & army}
            free = {s for s in actual if any(g in board.pin(color, s) for g in spots)}
            stacked = {s for g in spots for s in fire(board, color, g) if chess.BB_SQUARES[s] & army}
            if int(team[2]) not in (len(actual), len(free), len(stacked)):
                found.append(f"겨누는 기물은 {len(actual)}개")
        elif not hunters and goals and not any(
            board.attackers(color, goals[0]) and board.color_at(goals[0]) != color
            for color in chess.COLORS
        ):
            found.append(f"{chess.square_name(goals[0])}을 겨누는 기물이 없음")
    return found


def _fork(board: chess.Board, start: chess.Square, spot: chess.Square, count: int) -> list[str]:
    after = board.copy(stack=False)
    piece = after.remove_piece_at(start)
    assert piece is not None
    after.set_piece_at(spot, piece)
    hit = after.attacks(spot) & after.occupied_co[not piece.color]
    return [] if len(hit) >= count else [f"포크로 노리는 기물은 {len(hit)}개"]


def _free(board: chess.Board, color: chess.Color, goal: chess.Square) -> int:
    """핀에 묶이지 않아 goal로 정말 갈 수 있는 기물의 수."""
    return sum(goal in board.pin(color, s) for s in board.attackers(color, goal))


_STEPS = {1: chess.BISHOP, 0: chess.ROOK}  # 파일과 랭크가 함께 바뀌면 비숍 길, 하나만 바뀌면 룩 길


def fire(board: chess.Board, color: chess.Color, goal: chess.Square) -> list[chess.Square]:
    """goal로 갈 수 있는 color의 기물. 앞선 자기편 룩, 비숍, 퀸 뒤에 겹쳐 선 기물도 센다.

    제품처럼 기물을 하나씩 걷어 내며 다시 세지 않고, goal에서 여덟 방향으로 걸어 나가며 센다.
    """
    direct = [s for s in board.attackers(color, goal) if goal in board.pin(color, s)]
    found = list(direct)
    for across in (-1, 0, 1):
        for up in (-1, 0, 1):
            if not across and not up:
                continue
            kind, view = _STEPS[across * up != 0], board.copy(stack=False)
            file, rank = chess.square_file(goal) + across, chess.square_rank(goal) + up
            while 0 <= file < 8 and 0 <= rank < 8:
                square = chess.square(file, rank)
                file, rank = file + across, rank + up
                piece = board.piece_at(square)
                if piece is None:
                    continue
                slides = piece.piece_type in (kind, chess.QUEEN)
                if piece.color != color or not slides or goal not in view.pin(color, square):
                    break
                if square not in found:
                    found.append(square)
                view.remove_piece_at(square)
    return found


def _team(board: chess.Board, color: chess.Color, goal: chess.Square) -> int:
    """킹을 뺀 화력. '흑 기물 3개가 겹쳤다'고 말할 때 세는 수다."""
    return sum(board.piece_type_at(s) != chess.KING for s in fire(board, color, goal))


def _reach(board: chess.Board, color: chess.Color) -> list[chess.Square]:
    """자기 폰이 없는 파일에서 상대 진영(다섯째 줄 너머)까지 닿는 룩."""
    found = []
    for rook in board.pieces(chess.ROOK, color):
        file, step = chess.square_file(rook), 1 if color else -1
        if board.pieces(chess.PAWN, color) & chess.BB_FILES[file]:
            continue
        far = set()
        for direction in (1, -1):
            rank = chess.square_rank(rook) + direction
            while 0 <= rank < 8:
                piece = board.piece_at(chess.square(file, rank))
                heavy = piece is not None and piece.piece_type in (chess.ROOK, chess.QUEEN)
                if piece is not None and piece.color == color and not heavy:
                    break
                far.add(rank)
                if piece is not None and piece.color != color:
                    break
                rank += direction
        if any((rank if step > 0 else 7 - rank) >= 4 for rank in far):
            found.append(rook)
    return found


def _standing(board: chess.Board, text: str) -> list[str]:
    """'기물은 같은데', '기물도 많고'처럼 형세 앞에 붙인 기물 비교."""
    value = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}
    gaps = {k: len(board.pieces(k, True)) - len(board.pieces(k, False)) for k in value}
    lead, only_pawns = sum(value[k] * gaps[k] for k in value), not any(gaps[k] for k in (2, 3, 4, 5))
    found = _remains(gaps, text)
    m = re.match(r"(?:(백|흑)은 )?(기물 점수|기물|폰)(?:는|은|도) ?(?:(하나|\d+개) )?(같|많|적).*", text)
    speaker = re.search(r"(백|흑)이 (?:조금|확실히|크게)", text)
    if m is None or not (m[1] or speaker):
        return found
    side = m[1] or (speaker[1] if speaker else "")
    mine = lead if side == "백" else -lead
    if m[2] == "기물 점수":
        true = lead == 0
    elif m[4] == "같":
        true = not any(gaps.values())
    else:
        true = mine > 0 if m[4] == "많" else mine < 0
    if m[2] == "폰":
        true = true and only_pawns and (1 if m[3] == "하나" else int((m[3] or "0개")[:-1])) == abs(lead)
    return found if true else [*found, "기물 비교가 다름"]


def _remains(gaps: dict[chess.PieceType, int], text: str) -> list[str]:
    """'똑같이 바꾸고 나면 백은 룩, 흑은 나이트가 남아요', '룩은 백이 2개, 흑이 1개 남아 있어요'."""

    def listed(words: str) -> dict[int, int]:
        return {KINDS[k]: int(n or 1) for k, n in re.findall(rf"({_KIND})(?:[이가과와]|\b)(?: (\d+)개)?", words)}

    extra = {
        "백": {k: n for k, n in gaps.items() if n > 0},
        "흑": {k: -n for k, n in gaps.items() if n < 0},
    }
    if m := re.search(r"나머지를 다 바꾸면 (백|흑)에게 (.+) 남아요", text):
        rival = "흑" if m[1] == "백" else "백"
        return [] if listed(m[2]) == extra[m[1]] and not extra[rival] else ["남는 기물이 다름"]
    if m := re.search(r"똑같이 바꾸고 나면 (백|흑)은 (.+), (백|흑)은 (.+) 남아요", text):
        same = listed(m[2]) == extra[m[1]] and listed(m[4]) == extra[m[3]]
        return [] if same else ["남는 기물이 다름"]
    return []


def _pushed(board: chess.Board, color: chess.Color, start: chess.Square, landing: chess.Square) -> chess.Board | None:
    after = board.copy(stack=False)
    if after.turn != color:
        after.turn, after.ep_square = color, None
    move = next((m for m in after.legal_moves if (m.from_square, m.to_square) == (start, landing)), None)
    if move is None:
        return None
    after.push(move)
    after.turn, after.ep_square = color, None
    return after


def _hit_from(before: chess.Board, after: chess.Board, color: chess.Color, goal: chess.Square) -> set[chess.Square]:
    """goal에서 맞바꾼 뒤 거기 남을 수 있는 color의 기물이 새로 공격하는 칸."""
    found: set[chess.Square] = set()
    for hunter in fire(after, color, goal):
        view = after.copy(stack=False)
        for gone in fire(after, color, goal):
            if chess.square_distance(gone, goal) < chess.square_distance(hunter, goal):
                view.remove_piece_at(gone)
        piece = view.remove_piece_at(hunter)
        view.set_piece_at(goal, piece)
        found |= {s for s in view.attacks(goal) if view.color_at(s) == (not color)}
    # 되잡은 수비 기물이 사라지면서 열리는 길도 있으므로, 맞바꿈을 실제로 끝까지 두어 본다
    first = after.copy(stack=False)
    first.turn, first.ep_square = color, None
    queue, known = [first], {first.board_fen()}
    while queue and len(known) < 300:
        now = queue.pop()
        for move in [m for m in now.legal_moves if m.to_square == goal and now.color_at(goal) == (not now.turn)]:
            view = now.copy(stack=False)
            view.push(move)
            if view.color_at(goal) == color:
                found |= {s for s in view.attacks(goal) if view.color_at(s) == (not color)}
            if view.board_fen() not in known:
                known.add(view.board_fen())
                queue.append(view)
    return {s for s in found if not before.is_attacked_by(color, s)}


def _story(board: chess.Board, text: str) -> list[str]:
    """원인 → 제약 → 돌파 → 도피 차단을 잇는 문장."""
    found, refs = [], [r.square for r in _refs(text)]
    if m := re.search(r"(?:고립된|겹친|뒤처진|킹 옆|킹 앞)? ?([a-h][1-8])(?: (?:" + _KIND + r"))?에 겹쳐 (?:백|흑)이", text):
        goal = chess.parse_square(m[1])
        team, hunters = _TEAM.search(text), refs[: refs.index(goal)]
        color = team[1] == "백" if team else board.color_at(hunters[0])
        assert color is not None
        if board.color_at(goal) == color:
            found.append("자기편에 겹침")
        if team and int(team[2]) != _team(board, color, goal):
            found.append(f"겹친 기물은 {_team(board, color, goal)}개")
        if set(hunters) - set(fire(board, color, goal)):
            found.append("닿지 않는 기물")
    if m := re.search(r"([a-h][1-8]) 폰 양옆 세로줄에는 (?:백|흑) 폰이 하나도 없", text):
        found += _weak_pawn(board, chess.parse_square(m[1]), "고립된")
    if m := re.search(r"(고립된|겹친) ([a-h][1-8])", text):
        found += _weak_pawn(board, chess.parse_square(m[2]), m[1])
    if m := re.search(r"킹 (?:옆|앞) ([a-h][1-8])", text):
        goal = chess.parse_square(m[1])
        homes = [board.king(c) for c in chess.COLORS]
        if min(chess.square_distance(goal, h) for h in homes if h is not None) != 1:
            found.append("킹 옆이 아님")
    if m := re.search(r"(백|흑) .*(?:놀고 있어|놀아서) (백|흑)이 룩 (하나|\d+개)", text):
        idle, side = m[1] == "백", m[2] == "백"
        gap = len(_reach(board, side)) - len(_reach(board, idle))
        if gap != (1 if m[3] == "하나" else int(m[3][:-1])):
            found.append(f"룩 차이는 {gap}개")
        if any(s in _reach(board, idle) or board.color_at(s) != idle for s in refs):
            found.append("노는 룩이 아님")
        if any(board.pieces(chess.ROOK, idle) & board.attacks(s) for s in refs):
            found.append("이어진 룩")
    if m := re.search(r"(백|흑)이 싸움에 기물 (\d)개를 더", text):
        minors = {
            chess.WHITE: {chess.B1: 2, chess.G1: 2, chess.C1: 3, chess.F1: 3},
            chess.BLACK: {chess.B8: 2, chess.G8: 2, chess.C8: 3, chess.F8: 3},
        }
        late = {
            c: sum(board.piece_at(s) == chess.Piece(k, c) for s, k in minors[c].items())
            for c in chess.COLORS
        }
        ours = m[1] == "백"
        if late[not ours] - late[ours] != int(m[2]):
            found.append("전개 차이가 다름")
    if m := re.search(r"(백|흑)은 캐슬링할 권리를 잃어", text):
        if board.has_castling_rights(m[1] == "백"):
            found.append("캐슬링 권리가 있음")
    if m := re.search(r"닿는 룩은 (백|흑) (\d)개, (?:백|흑) (\d)개", text):
        side = m[1] == "백"
        if [int(m[2]), int(m[3])] != [len(_reach(board, side)), len(_reach(board, not side))]:
            found.append("적진까지 닿는 룩 수가 다름")
    if m := re.search(r"([a-h])파일에 선 룩과 퀸은 백 (\d)개, 흑 (\d)개", text):
        lane = chess.BB_FILES[ord(m[1]) - 97] & (board.rooks | board.queens)
        if [int(m[2]), int(m[3])] != [chess.popcount(lane & board.occupied_co[c]) for c in (True, False)]:
            found.append("줄에 선 룩과 퀸 수가 다름")
    return found + _breaks(board, text, refs) + _hides(board, text, refs)


def _weak_pawn(board: chess.Board, square: chess.Square, word: str) -> list[str]:
    color = board.color_at(square)
    if color is None or board.piece_type_at(square) != chess.PAWN:
        return ["폰이 아님"]
    file, mates = chess.square_file(square), board.pieces(chess.PAWN, color)
    if word == "겹친":
        return [] if len(mates & chess.BB_FILES[file]) > 1 else ["겹폰이 아님"]
    beside = [f for f in (file - 1, file + 1) if 0 <= f < 8 and mates & chess.BB_FILES[f]]
    return ["고립 폰이 아님"] if beside else []


def _breaks(board: chess.Board, text: str, refs: list[chess.Square]) -> list[str]:
    """한 수 뒤에 어디가 몇 대 몇으로 뚫리고 무엇이 드러나는지."""
    if m := re.search(r"([a-h][1-8])(?:으로|로) (가면|하나 더 오면) ([a-h][1-8])(?:이|가) (\d+)대(\d+)로 뚫려(?: (" + _KIND + r")도 노출)?", text):
        landing, goal = chess.parse_square(m[1]), chess.parse_square(m[3])
        color = not board.color_at(goal)
        starts = [refs[0]] if m[2] == "가면" else [s for s in chess.SQUARES if board.color_at(s) == color]
        for start in starts:
            after = _pushed(board, color, start, landing)
            if after is None:
                continue
            counts = [len(fire(after, c, goal)) for c in (color, not color)]
            bare = {after.piece_type_at(s) for s in _hit_from(board, after, color, goal)}
            if counts == [int(m[4]), int(m[5])] and _wins(after, goal) > 0 and (not m[6] or KINDS[m[6]] in bare):
                return []
        return ["그 수를 두어도 그렇게 뚫리지 않음"]
    if m := re.search(r"([a-h][1-8])(?:으로|로) 가면 ([a-h][1-8])(?:은|는) 공격 (\d+)개, 수비 (\d+)개예요", text):
        mine = board.color_at(refs[0])
        assert mine is not None
        later, goal = _pushed(board, mine, refs[0], chess.parse_square(m[1])), chess.parse_square(m[2])
        counts = [len(fire(later, c, goal)) for c in (mine, not mine)] if later is not None else []
        return [] if counts == [int(m[3]), int(m[4])] else ["그 수 뒤의 공격과 수비 수가 다름"]
    if "뚫리면" in text and "공격받아요" in text:
        goal, color = refs[0], not board.color_at(refs[1])
        ways = [board, *(b for m in _moves_of(board, color) if (b := _pushed(board, color, *m)) is not None)]
        guards = [_without(board, s) for s in fire(board, not color, goal)]
        if any(set(refs[1:]) <= _hit_from(board, after, color, goal) for after in (*ways, *guards)):
            return []
        return ["뚫려도 공격받지 않음"]
    if "비키는 순간" in text:
        guard, goal = refs[0], refs[-1]
        after = _without(board, guard)
        after.turn, after.ep_square = not board.color_at(goal), None
        return [] if _wins(after, goal) > 0 else ["비켜도 잃지 않음"]
    if "잡기만 해도 이득" in text:
        taker, goal = refs[0], refs[-1]
        after = board.copy(stack=False)
        after.turn, after.ep_square = not board.color_at(goal), None
        direct = any(m.from_square == taker for m in after.generate_legal_captures(to_mask=chess.BB_SQUARES[goal]))
        return [] if direct and _wins(after, goal) > 0 else ["잡아도 이득이 아님"]
    if m := re.search(r"킹 옆 ([a-h][1-8])에 (\d+)개가 겨누는데 (?:수비는 (\d+)개뿐|지키는 건 킹뿐)", text):
        goal = chess.parse_square(m[1])
        sides = [(len(fire(board, c, goal)), _team(board, not c, goal)) for c in chess.COLORS]
        return [] if (int(m[2]), int(m[3] or 0)) in sides else ["킹 옆 칸의 공격과 수비 수가 다름"]
    if "묶여 비킬 수 없어요" in text:
        pinned = refs[0]
        view = board.copy(stack=False)
        view.turn, view.ep_square = bool(board.color_at(pinned)), None
        moves = any(m.from_square == pinned for m in view.legal_moves)
        return ["움직일 수 있는 기물"] if moves or refs[1] != view.king(view.turn) else []
    if "이어서 닿아요" in text:
        front, rear = refs[:2]
        owner = board.color_at(front)
        after = _without(board, front)
        beyond = after.attacks(rear) & board.attacks(front) & ~board.attacks(rear)
        real = owner is not None and board.color_at(rear) == owner and front in board.attacks(rear)
        return [] if real and any(board.color_at(s) != owner for s in beyond) else ["겹쳐 선 기물이 아님"]
    return []


def _hides(board: chess.Board, text: str, refs: list[chess.Square]) -> list[str]:
    """'킹사이드로 숨어도 …': 캐슬링을 실제로 두고 방패가 뚫리는지 본다."""
    m = re.match(r"(킹|퀸)사이드로 (숨어도|캐슬링해도)", text)
    if m is None:
        return []
    shield = refs[-1]
    color = board.color_at(shield)
    assert color is not None
    view = board.copy(stack=False)
    view.turn, view.ep_square = color, None
    castles = [mv for mv in view.generate_castling_moves() if (mv.to_square > mv.from_square) == (m[1] == "킹")]
    if not castles:
        return ["둘 수 없는 캐슬링"]
    view.push(castles[0])
    home = view.king(color)
    assert home is not None
    if chess.square_distance(home, shield) != 1:
        return ["방패 폰이 아님"]
    if m[2] == "숨어도":
        guard = refs[-2]
        takers = [refs[0]] if len(refs) == 3 else list(view.attackers(not color, guard))
        options = [b for s in takers if (b := _pushed(view, not color, s, guard)) is not None]
    else:
        options = [view]
    for after in options:
        after.turn = not color
        if len(fire(after, not color, shield)) > _team(after, color, shield):
            return []
    return ["캐슬링 뒤에도 방패가 버팀"]


def _moves_of(board: chess.Board, color: chess.Color) -> list[tuple[chess.Square, chess.Square]]:
    view = board.copy(stack=False)
    view.turn, view.ep_square = color, None
    return [(m.from_square, m.to_square) for m in view.legal_moves]


def _without(board: chess.Board, square: chess.Square) -> chess.Board:
    view = board.copy(stack=False)
    view.remove_piece_at(square)
    return view


def _wins(board: chess.Board, goal: chess.Square) -> int:
    """둘 차례인 쪽이 goal에서 모든 순서로 교환해 보았을 때 가장 큰 이득(폰 단위)."""
    value = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
    prey, best = board.piece_type_at(goal), 0
    for move in list(board.generate_legal_captures(to_mask=chess.BB_SQUARES[goal])):
        after = board.copy(stack=False)
        after.push(move)
        grown = value[move.promotion] - 1 if move.promotion else 0
        best = max(best, value[prey or 1] + grown - _wins(after, goal))
    return best


def _next_move(board: chess.Board, text: str) -> list[str]:
    """'a가 b로 가면(c를 잡으면) d가 버티지 못해요.' 그 수를 실제로 두어 보고 확인한다."""
    if taken := re.search(rf"([a-h][1-8]) (?:{_KIND})(?:이|가) (?:백|흑) ([a-h][1-8]) .*바로 잡으면 이득", text):
        goal = chess.parse_square(taken[2])
        view = board.copy(stack=False)
        if view.turn == board.color_at(goal):
            view.turn, view.ep_square = not view.turn, None
        direct = [m for m in view.generate_legal_captures(to_mask=chess.BB_SQUARES[goal])]
        real = any(m.from_square == chess.parse_square(taken[1]) for m in direct)
        return [] if real and _wins(view, goal) > 0 else ["잡아도 이득이 아님"]
    if not re.search(r"(?:가면|잡으면|쫓으면) .*(?:버티지 못|못 지켜|많아져)", text):
        return []
    refs = [r.square for r in _refs(text)]
    goal, landing = refs[-1], refs[-3] if "쫓으면" in text else refs[-2]
    guard = refs[-2] if "쫓으면" in text else None
    # 빈칸을 노리는 수라면 두는 쪽이 곧 노리는 쪽이다
    color = not board.color_at(goal) if board.piece_at(goal) else bool(board.color_at(refs[0]))
    view = board.copy(stack=False)
    if view.turn != color:
        view.turn, view.ep_square = color, None
    movers = [m for m in view.legal_moves if m.to_square == landing]
    if "쫓으면" not in text or len(refs) == 4:
        movers = [m for m in movers if m.from_square == refs[0]]
    for move in movers:
        after = view.copy(stack=False)
        after.push(move)
        if guard is not None:
            if guard not in after.attacks(landing):
                continue
            after.remove_piece_at(guard)
        after.turn, after.ep_square = color, None
        if "많아져" in text and len(fire(after, color, goal)) > len(fire(after, not color, goal)):
            return []
        if "많아져" not in text and _wins(after, goal) > 0:
            return []
    return ["그 수를 두어도 무너지지 않음"]


def _count(board: chess.Board, text: str, hits: int, guards: int) -> list[str]:
    goal = _refs(text)[0].square
    owner = board.color_at(goal)
    pairs = [(c, not c) for c in chess.COLORS if owner in (None, not c)]
    counts = [(len(fire(board, by, goal)), len(fire(board, holder, goal))) for by, holder in pairs]
    return [] if (hits, guards) in counts else [f"{chess.square_name(goal)}의 공격과 수비 수가 다름"]


def _guards(board: chess.Board, text: str) -> list[str]:
    found = []
    if "지키느라 묶" in text:
        keeper, goal = (r.square for r in _refs(text)[:2])
        color = board.color_at(keeper)
        assert color is not None
        if goal not in board.attacks(keeper):
            found.append("지키지 않는 기물")
        if not board.is_attacked_by(not color, goal):
            found.append("공격받지 않는 칸")
    if re.search(r"지키는 기물(?:은|이 하나도) 없", text):
        goal = _refs(text)[0].square
        owner = board.color_at(goal)
        if all(board.attackers(c, goal) for c in chess.COLORS if owner in (None, c)):
            found.append("지키는 기물이 있음")
    if m := re.search(r"([a-h][1-8])(?:을|를) 지키는 ([a-h][1-8]) .*핀에 묶여", text):
        goal, keeper = chess.parse_square(m[1]), chess.parse_square(m[2])
        color = board.color_at(keeper)
        assert color is not None
        if goal not in board.attacks(keeper) or goal in board.pin(color, keeper):
            found.append("핀에 묶인 수비가 아님")
    if m := re.search(rf"한 칸 나가면 ([a-h][1-8]) (?:{_KIND})에게 잡혀", text):
        pawn = _refs(text)[0].square
        front = pawn + (8 if board.color_at(pawn) else -8)
        if front not in board.attacks(chess.parse_square(m[1])):
            found.append("나가도 잡히지 않음")
    if m := re.search(r"([a-h][1-8])을 겨누는 (백|흑) 기물은 하나도 없", text):
        goal, color = chess.parse_square(m[1]), m[2] == "백"
        if any(goal in board.pin(color, s) for s in board.attackers(color, goal)):
            found.append("겨누는 기물이 있음")
    if m := re.search(r"([a-h][1-8])(?:으로|로) 나오면 ([a-h][1-8])", text):
        runner, goal, keeper = _refs(text)[0].square, chess.parse_square(m[1]), chess.parse_square(m[2])
        after = board.copy(stack=False)
        piece = after.remove_piece_at(runner)
        after.set_piece_at(goal, piece)
        if goal not in board.attacks(runner) or goal not in after.attacks(keeper):
            found.append("나와도 잡히지 않음")
    return found


def _castling(board: chess.Board, text: str) -> list[str]:
    m = re.search(r"([a-h][1-8])(?:을|를) 겨눠서 (백|흑)은 (긴|짧은) 캐슬링을 못", text)
    if m is None:
        return []
    square, color, long = chess.parse_square(m[1]), m[2] == "백", m[3] == "긴"
    king = board.king(color)
    rights = board.has_queenside_castling_rights if long else board.has_kingside_castling_rights
    if king is None or not rights(color):
        return ["캐슬링 권리가 없음"]
    path = (king - 1, king - 2) if long else (king + 1, king + 2)
    return [] if square in path and board.is_attacked_by(not color, square) else ["막지 않는 캐슬링"]


def _walls(board: chess.Board, text: str) -> list[str]:
    m = re.search(rf"([a-h][1-8]) (?:{_KIND})(?:이|가) ([a-h][1-8]) (?:{_KIND})(?:을|를) 막고 있", text)
    if m is None:
        return []
    wall, runner = chess.parse_square(m[1]), chess.parse_square(m[2])
    after = board.copy(stack=False)
    after.remove_piece_at(wall)
    if board.piece_type_at(runner) == chess.PAWN:
        same = chess.square_file(wall) == chess.square_file(runner)
        ahead = (wall > runner) == board.color_at(runner)
        return [] if same and ahead else ["폰의 앞을 막지 않음"]
    return [] if after.attacks(runner) & ~board.attacks(runner) else ["길을 막지 않음"]


def _pins(board: chess.Board, text: str) -> list[str]:
    m = re.search(
        rf"([a-h][1-8]) (?:{_KIND})(?:이|가|은|는) ([a-h][1-8]) (?:{_KIND})(?:을|를) "
        rf"(?:([a-h][1-8]) )?({_KIND}) 앞에 묶",
        text,
    )
    if m is None:
        return []
    pinner, pinned = chess.parse_square(m[1]), chess.parse_square(m[2])
    after = board.copy(stack=False)
    after.remove_piece_at(pinned)
    behind = [
        s
        for s in after.attacks(pinner) & ~board.attacks(pinner)
        if after.piece_type_at(s) == KINDS[m[4]] and m[3] in (None, chess.square_name(s))
    ]
    return [] if pinned in board.attacks(pinner) and behind else ["묶이지 않은 기물"]
