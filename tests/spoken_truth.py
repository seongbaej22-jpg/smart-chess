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
_AIMS = re.compile(r"겨누|겨눠|겨눈|노리|노려|꽂[혀히]|겹쳐요|들어갈 수")
_COUNTS = re.compile(r"공격(?:은|이)? (\d+)개.*?수비(?:는|도)? (\d+)개")
_TEAM = re.compile(r"(백|흑) 기물 (\d+)개가")
_KING = re.compile(r"(백|흑) 킹(?:을|를)")
_BESIDE = re.compile(r"(백|흑) 킹(과| 바로)? (?:옆|주변|둘레)")


@dataclass(frozen=True)
class Ref:
    square: chess.Square
    mark: str


def lies(board: chess.Board, text: str, *, that: str | None = None) -> list[str]:
    """text에서 판과 어긋나는 주장. that은 '그 룩'처럼 가리키는 말이 뜻하는 칸이다."""
    if that is not None:
        text = re.sub(rf"그 ({_KIND})", rf"{that} \1", text)
    if not _refs(text) and not _TEAM.search(text):
        return []  # 판의 칸을 말하지 않는 원리 설명
    found = _names(board, text) + _files(board, text) + _guards(board, text) + _pins(board, text)
    found += _castling(board, text) + _walls(board, text)
    if counted := _COUNTS.search(text):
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
    elif not re.search(r"수순|포크|기물은 (?:하나도 )?없|어떻게", text):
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
    if (m := re.search(r"열린 ([a-h])파일", text)) and board.pawns & chess.BB_FILES[ord(m[1]) - 97]:
        found.append("폰이 있는 파일")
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
            if int(team[2]) not in (len(actual), len(free)):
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


def _count(board: chess.Board, text: str, hits: int, guards: int) -> list[str]:
    goal = _refs(text)[0].square
    owner = board.color_at(goal)
    pairs = [(c, not c) for c in chess.COLORS if owner in (None, not c)]
    counts = [(len(board.attackers(by, goal)), len(board.attackers(holder, goal))) for by, holder in pairs]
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
