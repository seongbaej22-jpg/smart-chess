"""오프닝의 이름. 수순이 아니라 판으로 찾아서, 순서가 달라도 같은 판에 이르면 같은 이름을 댄다.

이름과 수순은 누구나 쓸 수 있게 공개된(CC0) https://github.com/lichess-org/chess-openings 에서 가져와
openings.tsv에 두었다. 한국어 이름은 여기 표로 옮겼다. 이 표는 이름이 붙은 수순만 담고 있어서, 여기 없다고 해서
이론에 없는 수라고는 말할 수 없다.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

import chess

from app.coach.korean import josa
from experiments.review_loop.lexicon.word import (
    Hit,
    eul,
    eun,
    iga,
    me,
    opening_word,
    ro,
)

TABLE = Path(__file__).with_name("openings.tsv")


@dataclass(frozen=True)
class Named:
    eco: str
    name: str
    moves: tuple[str, ...]  # 표에 실린 차례

    @property
    def family(self) -> str:
        return self.name.split(":")[0].split(",")[0]

    @property
    def korean(self) -> str:
        return korean(self.name)


@dataclass(frozen=True)
class Book:
    named: dict[str, Named]  # 판 → 이름
    nexts: dict[str, Counter[str]]  # 판 → 이름 붙은 변화로 이어지는 수와, 그 변화의 수

    def name(self, board: chess.Board) -> Named | None:
        return self.named.get(board.epd())

    def knows(self, board: chess.Board) -> bool:
        """이름 붙은 변화가 지나가는 판인가."""
        return board.epd() in self.nexts or board.epd() in self.named

    def moves(self, board: chess.Board) -> list[tuple[str, int]]:
        return self.nexts.get(board.epd(), Counter()).most_common()


@cache
def book() -> Book:
    named: dict[str, Named] = {}
    nexts: dict[str, Counter[str]] = {}
    for row in TABLE.read_text(encoding="utf-8").splitlines():
        eco, name, line = row.split("\t")
        moves, board = tuple(line.split()), chess.Board()
        for uci in moves:
            nexts.setdefault(board.epd(), Counter())[uci] += 1
            board.push_uci(uci)
        named[board.epd()] = Named(eco, name, moves)
    return Book(named, nexts)


@dataclass(frozen=True)
class Game:
    """처음부터 둔 수순."""

    moves: tuple[chess.Move, ...]

    @classmethod
    def of(cls, sans: str) -> Game:
        board = chess.Board()
        return cls(tuple(board.push_san(s) for s in sans.split() if not s[0].isdigit()))

    @cached_property
    def boards(self) -> list[chess.Board]:
        now, found = chess.Board(), [chess.Board()]
        for m in self.moves:
            now.push(m)
            found.append(now.copy(stack=False))
        return found

    @cached_property
    def names(self) -> list[tuple[int, Named]]:
        """지나온 이름들. (몇 수째 판인지, 이름)."""
        return [(i, n) for i, b in enumerate(self.boards) if (n := book().name(b))]

    @property
    def name(self) -> Named | None:
        """지금까지 이른 가장 깊은 이름."""
        return self.names[-1][1] if self.names else None

    @cached_property
    def left(self) -> int | None:
        """이름 붙은 변화를 처음 벗어난 수의 차례. 벗어나지 않았으면 None."""
        last = max((i for i, b in enumerate(self.boards) if book().knows(b)), default=0)
        return last if last < len(self.moves) else None

    def ucis(self, stop: int) -> tuple[str, ...]:
        return tuple(m.uci() for m in self.moves[:stop])


# --- 한국어 이름 ----------------------------------------------------------------------------

_KOREAN = {
    "Sicilian Defense": "시실리안 디펜스", "Ruy Lopez": "루이 로페즈", "French Defense": "프렌치 디펜스", "Queen's Gambit Declined": "퀸스 갬빗 거절", "Queen's Gambit Accepted": "퀸스 갬빗 수락", "Queen's Gambit": "퀸스 갬빗",
    "Italian Game": "이탈리안 게임", "English Opening": "잉글리시 오프닝", "King's Gambit Accepted": "킹스 갬빗 수락", "King's Gambit Declined": "킹스 갬빗 거절", "King's Gambit": "킹스 갬빗", "King's Indian Defense": "킹스 인디언 디펜스",
    "Caro-Kann Defense": "카로칸 디펜스", "Nimzo-Indian Defense": "님조인디언 디펜스", "Queen's Pawn Game": "퀸스 폰 게임", "Semi-Slav Defense": "세미 슬라브 디펜스", "Dutch Defense": "더치 디펜스", "Benoni Defense": "베노니 디펜스",
    "Grünfeld Defense": "그륀펠트 디펜스", "Neo-Grünfeld Defense": "네오 그륀펠트 디펜스", "Queen's Indian Defense": "퀸스 인디언 디펜스", "Alekhine Defense": "알레힌 디펜스", "Scotch Game": "스카치 게임", "Indian Defense": "인디언 디펜스",
    "Slav Defense": "슬라브 디펜스", "Petrov's Defense": "페트로프 디펜스", "Four Knights Game": "포 나이츠 게임", "Three Knights Opening": "스리 나이츠 오프닝", "Zukertort Opening": "주커토르트 오프닝", "Scandinavian Defense": "스칸디나비안 디펜스",
    "Philidor Defense": "필리도르 디펜스", "Réti Opening": "레티 오프닝", "Nimzowitsch Defense": "님조비치 디펜스", "Vienna Game": "비엔나 게임", "Bishop's Opening": "비숍스 오프닝", "Modern Defense": "모던 디펜스", "King's Pawn Game": "킹스 폰 게임",
    "Catalan Opening": "카탈란 오프닝", "Pirc Defense": "피르츠 디펜스", "Bird Opening": "버드 오프닝", "Tarrasch Defense": "타라시 디펜스", "Polish Opening": "폴리시 오프닝", "Bogo-Indian Defense": "보고인디언 디펜스", "King's Indian Attack": "킹스 인디언 어택",
    "Hungarian Opening": "헝가리안 오프닝", "Grob Opening": "그롭 오프닝", "Nimzo-Larsen Attack": "님조 라르센 어택", "Center Game": "센터 게임", "Blackmar-Diemer Gambit": "블랙마 디머 갬빗", "Latvian Gambit": "라트비안 갬빗", "Ponziani Opening": "폰치아니 오프닝",
    "Old Indian Defense": "올드 인디언 디펜스", "Trompowsky Attack": "트롬포프스키 어택", "Benko Gambit": "벤코 갬빗", "Benko Gambit Accepted": "벤코 갬빗 수락", "Benko Gambit Declined": "벤코 갬빗 거절", "Englund Gambit": "잉글룬드 갬빗", "Owen Defense": "오언 디펜스",
    "Torre Attack": "토레 어택", "Danish Gambit": "데니시 갬빗", "Danish Gambit Accepted": "데니시 갬빗 수락", "London System": "런던 시스템", "King's Pawn Opening": "킹스 폰 오프닝", "King's Knight Opening": "킹스 나이트 오프닝", "Colle System": "콜레 시스템",
    "Blumenfeld Countergambit": "블루멘펠트 카운터갬빗", "Bongcloud Attack": "봉클라우드", "Elephant Gambit": "엘리펀트 갬빗", "Richter-Veresov Attack": "리히터 베레소프 어택", "Rapport-Jobava System": "라포르트 조바바 시스템", "Semi-Slav Defense Accepted": "세미 슬라브 디펜스 수락",
}  # fmt: skip

_VARIATIONS = {
    "Najdorf": "나이도르프", "Dragon": "드래곤", "Accelerated Dragon": "가속 드래곤", "Scheveningen": "스헤베닝언", "Sveshnikov": "스베시니코프", "Classical": "클래시컬", "Taimanov": "타이마노프", "Kan": "칸", "Alapin": "알라핀", "Closed": "클로즈드", "Open": "오픈",
    "Winawer": "비나베르", "Tarrasch": "타라시", "Advance": "전진", "Exchange": "교환", "Steinitz": "슈타이니츠", "Rubinstein": "루빈스타인", "Berlin Defense": "베를린 디펜스", "Morphy Defense": "모피 디펜스", "Marshall Attack": "마셜 어택", "Giuoco Piano": "주오코 피아노", "Giuoco Pianissimo": "주오코 피아니시모",
    "Two Knights Defense": "투 나이츠 디펜스", "Fried Liver Attack": "프라이드 리버 어택", "Evans Gambit": "에번스 갬빗", "Orthodox Defense": "오서독스 디펜스", "Cambridge Springs": "케임브리지 스프링스", "Lasker Defense": "라스커 디펜스", "Mar del Plata": "마르 델 플라타", "Fianchetto": "피앙케토", "Sämisch": "제미슈", "Averbakh": "아베르바흐",
    "Meran": "메란", "Modern": "모던", "Main Line": "메인 라인", "Symmetrical": "대칭", "Four Knights": "포 나이츠", "Smith-Morra Gambit": "스미스 모라 갬빗", "Grand Prix Attack": "그랑프리 어택", "Old Sicilian": "올드 시실리안", "Capablanca": "카파블랑카", "Karpov": "카르포프", "Petrosian": "페트로시안", "Petrosian System": "페트로시안 시스템", "Nimzowitsch": "님조비치", "Mieses": "미제스", "Anti-Fried Liver Defense": "안티 프라이드 리버 디펜스", "Hungarian Defense": "헝가리안 디펜스", "Knight Attack": "나이트 어택", "Polerio Defense": "폴레리오 디펜스", "Queen's Knight": "퀸스 나이트", "Three Knights": "스리 나이츠",
}  # fmt: skip

_ENDINGS = {" Variation": " 변화", " Countergambit": " 카운터갬빗", " Gambit": " 갬빗", " Defense": " 디펜스", " Attack": " 어택", " System": " 시스템", " Opening": " 오프닝", " Accepted": " 수락", " Declined": " 거절", " Line": " 라인", " Game": " 게임", " Formation": " 진형", " Counterattack": " 카운터어택", " Trap": " 함정"}


def _part(text: str) -> str:
    """변화 이름 한 토막. 표에 없는 사람 이름은 잘못 읽느니 원래 글자로 둔다."""
    if text in _KOREAN or text in _VARIATIONS:
        return _KOREAN.get(text) or _VARIATIONS[text]
    for end, to in _ENDINGS.items():
        if text.endswith(end):
            return _part(text.removesuffix(end)) + to
    return text


def korean(name: str) -> str:
    family, _, rest = name.partition(": ")
    return ", ".join(_part(p) for p in (*family.split(", "), *(rest.split(", ") if rest else ())))


# --- 낱말 ------------------------------------------------------------------------------

Seen = Callable[[Game], Iterable[Hit]]


def _reached(key: str, name: str, en: str, means: str, *also: str, when: Callable[[Named], bool], side: chess.Color | None = None, note: str = "") -> None:
    """지금까지 이른 이름이 그 오프닝인가. 어떤 차례로 왔는지는 따지지 않고, 지나쳐 온 이름은 부르지 않는다."""

    def look(g: Game) -> Iterable[Hit]:
        if g.names and when(g.names[-1][1]):
            i, n = g.names[-1]
            yield (), side, f"{(i + 1) // 2}수째에 {n.korean}의 판이 됐어요"

    opening_word(key, name, en, means, *also, note=note)(look)


def _family(*starts: str) -> Callable[[Named], bool]:
    return lambda n: n.name.startswith(starts)


W, B = chess.WHITE, chess.BLACK
for _key, _name, _en, _means, _also, _starts, _side in (
    ("italian_game", "이탈리안 게임", "Italian Game", "1.e4 e5 2.Nf3 Nc6 3.Bc4. 비숍으로 흑의 약한 칸 f7을 바로 겨눈다.", ("지오코 피아노",), ("Italian Game",), W),
    ("ruy_lopez", "루이 로페즈", "Ruy Lopez", "1.e4 e5 2.Nf3 Nc6 3.Bb5. e5 폰을 지키는 나이트를 건드려 오래 압박한다.", ("스페인 오프닝", "스패니시"), ("Ruy Lopez",), W),
    ("scotch_game", "스카치 게임", "Scotch Game", "1.e4 e5 2.Nf3 Nc6 3.d4. 가운데를 일찍 연다.", ("스코치 게임",), ("Scotch Game",), W),
    ("kings_gambit", "킹스 갬빗", "King's Gambit", "1.e4 e5 2.f4. f폰을 내주고 가운데와 f파일을 얻으려 한다.", (), ("King's Gambit",), W),
    ("sicilian_defense", "시실리안 디펜스", "Sicilian Defense", "1.e4 c5. 가운데를 옆에서 노려, 양쪽의 모양이 다른 싸움을 만든다.", ("시칠리안 디펜스", "시실리안"), ("Sicilian Defense",), B),
    ("french_defense", "프렌치 디펜스", "French Defense", "1.e4 e6. 다음 수 d5로 가운데에 맞선다. 단단하지만 c8 비숍이 갇히기 쉽다.", ("프렌치",), ("French Defense",), B),
    ("caro_kann", "카로칸 디펜스", "Caro-Kann Defense", "1.e4 c6. d5를 c폰으로 받치고, c8 비숍의 길은 막지 않는다.", ("카로칸", "카로-칸"), ("Caro-Kann Defense",), B),
    ("pirc_defense", "피르츠 디펜스", "Pirc Defense", "1.e4 d6 2.d4 Nf6. 백에게 가운데를 내주고 나중에 공격한다.", ("피르크 디펜스",), ("Pirc Defense",), B),
    ("scandinavian_defense", "스칸디나비안 디펜스", "Scandinavian Defense", "1.e4 d5. 첫 수부터 e4 폰에 맞선다.", ("센터 카운터",), ("Scandinavian Defense",), B),
    ("queens_gambit", "퀸스 갬빗", "Queen's Gambit", "1.d4 d5 2.c4. c폰을 내밀어 흑의 d5 폰을 가운데에서 끌어내려 한다.", ("퀸즈 갬빗",), ("Queen's Gambit",), W),
    ("slav_defense", "슬라브 디펜스", "Slav Defense", "1.d4 d5 2.c4 c6. d5를 c폰으로 받쳐 c8 비숍의 길을 열어 둔다.", ("슬라브",), ("Slav Defense", "Semi-Slav Defense"), B),
    ("catalan_opening", "카탈란 오프닝", "Catalan Opening", "d4와 c4에 g3을 더해, g2 비숍이 긴 대각선을 누르게 한다.", ("카탈란",), ("Catalan Opening",), W),
    ("london_system", "런던 시스템", "London System", "d4와 Bf4에 e3, c3을 이어 흑의 모양과 상관없이 같은 진을 짠다.", ("런던",), ("London System", "Queen's Pawn Game: London System", "Queen's Pawn Game: Accelerated London System", "Indian Defense: London System", "King's Indian Defense: London System"), W),
    ("kings_indian", "킹스 인디언 디펜스", "King's Indian Defense", "Nf6, g6, Bg7, d6. 백에게 가운데를 주고 나중에 e5나 c5로 친다.", ("킹즈 인디언", "KID"), ("King's Indian Defense",), B),
    ("nimzo_indian", "님조인디언 디펜스", "Nimzo-Indian Defense", "1.d4 Nf6 2.c4 e6 3.Nc3 Bb4. 나이트를 묶어 백이 e4를 차지하지 못하게 한다.", ("님조 인디언",), ("Nimzo-Indian Defense",), B),
    ("grunfeld_defense", "그륀펠트 디펜스", "Grünfeld Defense", "g6에 이어 d5를 두어, 백이 크게 세운 가운데를 기물로 공격한다.", ("그룬펠트 디펜스",), ("Grünfeld Defense", "Neo-Grünfeld Defense"), B),
    ("dutch_defense", "더치 디펜스", "Dutch Defense", "1.d4 f5. f폰으로 e4를 잡고 킹사이드에서 싸운다.", ("더치",), ("Dutch Defense",), B),
    ("english_opening", "잉글리시 오프닝", "English Opening", "1.c4. 옆에서 d5를 다투며 시작한다.", ("잉글리시",), ("English Opening",), W),
    ("reti", "레티 오프닝", "Réti Opening", "1.Nf3 d5 2.c4. 폰을 늦게 내밀고 기물로 가운데를 다툰다.", ("레티",), ("Réti Opening",), W),
    ("fried_liver_attack", "프라이드 리버 어택", "Fried Liver Attack", "투 나이츠 디펜스에서 나이트를 f7에 내주어 흑의 킹을 가운데로 끌어내는 공격.", ("페가텔로 어택",), ("Italian Game: Two Knights Defense, Fried Liver Attack",), W),
    ("bongcloud", "봉클라우드", "Bongcloud", "1.e4 e5 2.Ke2. 캐슬링을 버리는 농담 같은 오프닝.", ("봉클라우드 어택",), ("Bongcloud Attack",), W),
):  # fmt: skip
    _reached(_key, _name, _en, _means, *_also, when=_family(*_starts), side=_side)

_reached("exchange_variation", "교환 변형", "Exchange Variation", "가운데의 폰이나 기물을 일찍 바꾸어 판을 단순하게 하는 변화.", "교환 변화", "익스체인지 바리에이션", when=lambda n: "Exchange" in n.name)
_reached("gambit", "갬빗", "Gambit", "오프닝에서 폰이나 기물을 내주고 전개와 가운데를 얻으려는 것.", when=lambda n: "Gambit" in n.name)
_reached("countergambit", "카운터갬빗", "Countergambit", "상대의 오프닝이나 갬빗에 맞서 흑이 먼저 폰을 내미는 것.", "역갬빗", when=lambda n: "Countergambit" in n.name, side=B)
_reached("gambit_accepted_declined", "갬빗 수락·거절", "Gambit Accepted and Declined", "갬빗으로 내민 폰을 잡는 것이 수락, 잡지 않는 것이 거절.", "갬빗 수락", "갬빗 거절", when=lambda n: "Accepted" in n.name or "Declined" in n.name)


def _first(key: str, name: str, en: str, means: str, *also: str, test: Callable[[Sequence[str]], bool], side: chess.Color | None = None, note: str = "") -> None:
    """첫 몇 수로 나누는 말."""

    def look(g: Game) -> Iterable[Hit]:
        sans = [b.san(m) for b, m in zip(g.boards, g.moves[:6])]
        if sans and test(sans):
            say = " ".join(f"{i // 2 + 1}.{x}" if i % 2 == 0 else x for i, x in enumerate(sans[:2]))
            yield (), side, f"{ro(say)} 시작했어요"

    opening_word(key, name, en, means, *also, note=note)(look)


_first("king_pawn_opening", "킹 폰 오프닝", "King's Pawn Opening", "1.e4로 시작하는 모든 오프닝.", "킹스 폰 오프닝", test=lambda m: m[0] == "e4", side=W)
_first("queens_pawn_opening", "퀸스 폰 오프닝", "Queen's Pawn Opening", "1.d4로 시작하는 모든 오프닝.", "퀸 폰 오프닝", test=lambda m: m[0] == "d4", side=W)
_first("double_king_pawn_opening", "더블 킹 폰 오프닝", "Double King's Pawn Opening", "1.e4 e5. 양쪽 모두 킹 앞의 폰을 두 칸 나간다.", test=lambda m: m[:2] == ["e4", "e5"])
_first("open_game", "오픈 게임", "Open Game", "1.e4 e5로 시작하는 오프닝. 줄이 일찍 열리는 일이 많다.", "열린 게임", test=lambda m: m[:2] == ["e4", "e5"])
_first("semi_open_game", "세미 오픈 게임", "Semi-Open Game", "1.e4에 흑이 e5가 아닌 수로 답하는 오프닝.", "반열린 게임", test=lambda m: len(m) > 1 and m[0] == "e4" and m[1] != "e5")
_first("closed_game", "클로즈드 게임", "Closed Game", "1.d4 d5로 시작하는 오프닝. 가운데가 늦게 열리는 일이 많다.", "닫힌 게임", test=lambda m: m[:2] == ["d4", "d5"])
_first("semi_closed_game", "세미 클로즈드 게임", "Semi-Closed Game", "1.d4에 흑이 d5가 아닌 수로 답하는 오프닝.", "반닫힌 게임", test=lambda m: len(m) > 1 and m[0] == "d4" and m[1] != "d5")
_first("flank_opening", "플랭크 오프닝", "Flank Opening", "첫 수로 가운데 폰 대신 옆의 폰이나 나이트를 움직이는 오프닝.", "측면 오프닝", test=lambda m: m[0] in ("c4", "Nf3", "b3", "b4", "f4", "g3", "Nc3", "g4"), side=W)
_first("indian_defense", "인디언 디펜스", "Indian Defense", "1.d4 Nf6. 폰으로 바로 맞서지 않고 나이트로 e4를 막으며 시작한다.", "인디언", test=lambda m: m[:2] == ["d4", "Nf6"], side=B)


@opening_word("anti_sicilian", "안티 시실리안", "Anti-Sicilian", "시실리안에서 백이 2.Nf3과 3.d4로 가운데를 여는 길을 피하는 모든 변화.", "안티시실리안")
def _anti(g: Game) -> Iterable[Hit]:
    sans = [b.san(m) for b, m in zip(g.boards, g.moves)]
    if sans[:2] == ["e4", "c5"] and len(sans) >= 5 and not ("Nf3" in sans[2:5:2] and "d4" in sans[2:7:2]) and (sans[2] != "Nf3" or len(sans) >= 7 or sans[4] != "d4"):
        yield (), W, f"1.e4 c5에서 백이 가운데를 바로 열지 않고 {eul(sans[2] if sans[2] != 'Nf3' else sans[4])} 두었어요"


@opening_word("opening", "오프닝", "Opening", "기물을 꺼내고 가운데를 다투는 게임의 첫 단계.")
def _opening(g: Game) -> Iterable[Hit]:
    if g.name:
        yield (), None, josa(g.name.korean, "이에요/예요")


@opening_word("book_move", "북 무브", "Book Move", "오프닝 이론에 실려 있는 수.", "이론수", "정석", note="이름 붙은 변화가 지나가는 판에 이르는 수만 안다. 여기서 모른다고 해서 이론에 없는 수는 아니다.")
def _booked(g: Game) -> Iterable[Hit]:
    if g.moves and book().knows(g.boards[-1]):
        now = g.boards[-2]
        others = [now.san(chess.Move.from_uci(u)) for u, _ in book().moves(now) if u != g.moves[-1].uci()][:3]
        yield (g.moves[-1].to_square,), now.turn, f"{eun(now.san(g.moves[-1]))} 이름 붙은 변화에 있는 수예요" + (f". 여기서는 {', '.join(others)}도 이론에 있어요" if others else "")


@opening_word("transposition", "트랜스포지션", "Transposition", "다른 차례로 두어 같은 판에 이르는 것.", "전치", "수순 전환", "순서 바꿈")
def _transposed(g: Game) -> Iterable[Hit]:
    for i, n in reversed(g.names):
        played = g.ucis(i)
        if played != n.moves and len(played) == len(n.moves):
            usual = chess.Board()
            sans = [usual.san_and_push(chess.Move.from_uci(u)) for u in n.moves]
            first = next(k for k, (a, b) in enumerate(zip(played, n.moves)) if a != b)
            was = [m.korean for k, m in g.names if k <= i and m.family != n.family]
            yield (), None, f"{first // 2 + 1}수째부터 차례가 다르지만, {(i + 1) // 2}수째에 {ro(n.korean)} 모였어요" + (f". 처음에는 {iga(was[-1])} 될 수도 있었어요" if was else "") + f" (흔한 차례: {' '.join(sans)})"
            return


@opening_word("colors_reversed", "색 반전", "Colors Reversed", "백이 흑의 오프닝을 한 수 더 둔 채로 하는 것.", "리버스드", "역색")
def _reversed(g: Game) -> Iterable[Hit]:
    sans = [b.san(m) for b, m in zip(g.boards, g.moves)]
    for skip in range(0, len(g.moves), 2):  # 백의 한 수를 빼고 색을 뒤집으면 이름 있는 판인가
        now = chess.Board()
        now.turn = chess.BLACK
        try:
            for k, m in enumerate(g.moves):
                if k == skip:
                    continue
                now.turn = k % 2 == 0
                if not now.is_pseudo_legal(m):
                    raise ValueError
                now.push(m)
        except ValueError:
            continue
        flipped = now.mirror()
        for n in _by_placement().get(flipped.board_fen(), ()):
            if len(n.moves) >= 4 and len(g.moves) >= 5:
                yield (), W, f"{eul(sans[skip])} 빼고 색을 바꾸면 {n.korean}의 모양이에요. {iga(me(W))} 한 수를 더 둔 셈이에요"
                return


@cache
def _by_placement() -> dict[str, tuple[Named, ...]]:
    found: dict[str, tuple[Named, ...]] = {}
    for epd, n in book().named.items():
        found[epd.split()[0]] = (*found.get(epd.split()[0], ()), n)
    return found


__all__ = ["Book", "Game", "Named", "book", "korean"]
