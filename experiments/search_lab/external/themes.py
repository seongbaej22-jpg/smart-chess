"""주제와 까닭의 대응표. 설명을 만드는 쪽은 이 파일을 열어 보지 않는다.

어떤 설명도 채점해 보기 전에 정했다. 점수를 보고 고치면 시험의 뜻이 없어지므로, 고칠 때는 새 판을 만든다.
- named: 주제를 그대로 말하는 까닭
- result: 주제의 이름은 아니지만 그 수가 가져오는 결과로 볼 수 있는 까닭
named가 비어 있는 주제는 지금의 FactorKind로는 이름을 말할 수 없는 개념이다. 점수에서 빼고 따로 센다.
"""

from __future__ import annotations

from typing import NamedTuple


class Theme(NamedTuple):
    title: str
    named: frozenset[str]
    result: frozenset[str]


def _theme(title: str, named: str, result: str) -> Theme:
    return Theme(title, frozenset(named.split()), frozenset(result.split()))


WEAK_PAWNS = "isolated_pawn backward_pawn doubled_pawn"
KING = "king_attack pawn_shield king_file king_center"

THEMES: dict[str, Theme] = {
    # STS. 이름은 원래 모음의 제목을 옮긴 것이다
    "sts01": _theme("폰 사슬 허물기", f"{WEAK_PAWNS} pressure_point weak_square", "center_space passed_pawn pawn_shield"),
    "sts02": _theme("열린 파일과 대각선", "rook_file king_file rook_seventh", "cross_fire mobility pressure_point"),
    "sts03": _theme("나이트의 전초기지와 중앙 배치", "outpost", "weak_square center_space passive_piece mobility"),
    "sts04": _theme("칸 비워 주기", "", "outpost weak_square mobility passive_piece"),
    "sts05": _theme("비숍과 나이트의 우열", "bad_bishop bishop_pair outpost", "mobility passive_piece weak_square"),
    "sts06": _theme("어느 쪽으로 되잡을까", "", f"{WEAK_PAWNS} center_space rook_file king_file passed_pawn bishop_pair"),
    "sts07": _theme("맞교환 제안", "", "passed_pawn material strong_piece weak_piece"),
    "sts08": _theme("킹 쪽 폰 전진(f, g, h)", "king_attack pawn_shield king_file weak_square", "passed_pawn center_space mobility"),
    "sts09": _theme("퀸 쪽 폰 전진(a, b, c)", "passed_pawn weak_square backward_pawn isolated_pawn", "center_space mobility rook_file"),
    "sts10": _theme("단순하게 만들기", "", "passed_pawn material"),
    "sts11": _theme("킹의 활동", "", f"{WEAK_PAWNS} passed_pawn pressure_point material"),
    "sts12": _theme("중앙 장악", "center_space", "weak_square outpost mobility"),
    "sts13": _theme("중앙의 폰 움직임", "center_space passed_pawn isolated_pawn backward_pawn", "weak_square mobility"),
    "sts14": _theme("7번째 줄 침투", "rook_seventh", "back_rank king_attack pressure_point rook_file"),
    "sts15": _theme("쓸데없는 맞교환 피하기", "", "mobility strong_piece bishop_pair king_attack"),
    # Lichess 퍼즐. 태그 여러 개를 묶은 것은 sources.py의 LICHESS에 있다
    "fork": _theme("포크", "fork", "material pressure_point cross_fire hanging_piece"),
    "pin": _theme("핀", "pin", "material pressure_point hanging_piece"),
    "skewer": _theme("스큐어", "skewer", "material hanging_piece"),
    "discovered": _theme("디스커버드 공격", "discovered_attack", "material king_attack hanging_piece"),
    "hanging": _theme("지켜지지 않은 기물", "hanging_piece pressure_point", "material"),
    "trapped": _theme("갇힌 기물", "trapped_piece", "material passive_piece"),
    "back_rank": _theme("첫 줄 약점", "back_rank checkmate", "material king_attack"),
    "king_hunt": _theme("드러난 킹 공격", KING, "checkmate back_rank"),
    "advanced_pawn": _theme("멀리 나간 폰", "passed_pawn", "material"),
    "deflection": _theme("수비 기물 끌어내기", "", "material king_attack pressure_point"),
    "attraction": _theme("상대 기물 끌어들이기", "", "material king_attack"),
    "remove_defender": _theme("수비 기물 없애기", "", "material hanging_piece pressure_point"),
    "interference": _theme("수비 사이 끼어들기", "", "material hanging_piece pressure_point"),
    "clearance": _theme("길 비우기", "", "material king_attack"),
    "intermezzo": _theme("사이수", "", "material"),
    "zugzwang": _theme("추크츠방", "", "material passed_pawn"),
    "x_ray": _theme("기물 너머로 겨누기", "", "material"),
}
