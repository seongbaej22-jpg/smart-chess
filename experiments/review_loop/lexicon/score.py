"""엔진의 평가가 있어야 맞는지 아는 말. 수의 등급, 형세의 말, 추크츠방이나 보상 같은 말.

숫자는 모두 둘 차례인 쪽에서 본다. 한 수 쉰 판과 견주는 것이 중심이다. 쉬면 나빠지는 만큼이 상대의 위협이고,
쉬는 편이 오히려 나으면 추크츠방이다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property

import chess

from app.analyzer.fact_extractor import grade_move, win_percent
from app.analyzer.stockfish_engine import StockfishEngine
from app.core.schemas import EngineLine, MoveGrade
from experiments.review_loop.lexicon.line import Line
from experiments.review_loop.lexicon.moves import menaces
from experiments.review_loop.lexicon.shape import is_endgame, material
from experiments.review_loop.lexicon.word import (
    Hit,
    Step,
    eul,
    eun,
    foe,
    iga,
    me,
    piece,
    score_word,
)

EVEN, SOME, LOTS, WINNING = 25, 70, 150, 300  # 센티폰. 거의 같음, 조금 좋음, 확실히 좋음, 이기는 판
GAP = 10.0  # 승률로 10%가 넘게 달라지면 결과가 달라질 만한 차이


@dataclass(frozen=True)
class Scores:
    """판 하나와, 있으면 거기서 둔 수를 엔진으로 잰 값."""

    board: chess.Board
    lines: tuple[EngineLine, ...]  # 가장 좋은 수부터
    played: EngineLine | None = None
    idle: EngineLine | None = None  # 둘 차례인 쪽이 한 수 쉬면 상대가 둘 수. 점수는 상대에게서 본 값
    replies: tuple[EngineLine, ...] = ()  # 둔 뒤 상대의 좋은 응수. 점수는 상대에게서 본 값
    stuck: int | None = None  # 둔 뒤 상대가 한 수 쉴 수 있다면 상대의 점수
    foiled: int | None = None  # 둔 뒤에도 상대가 idle의 수를 그대로 두면 상대의 점수
    before: int | None = None  # 상대가 바로 앞 수를 두기 전의 점수

    @property
    def side(self) -> chess.Color:
        return self.board.turn

    @property
    def best(self) -> EngineLine:
        return self.lines[0]

    @property
    def cp(self) -> int:
        return self.best.score_cp

    @property
    def rested(self) -> int | None:
        """한 수 쉬었을 때의 점수."""
        return None if self.idle is None else -self.idle.score_cp

    @property
    def threat(self) -> int:
        """한 수 쉬면 잃는 만큼. 상대가 노리는 것의 크기다."""
        return 0 if self.rested is None else self.cp - self.rested

    @cached_property
    def threatens(self) -> bool:
        """한 수 쉬면 상대가 기물을 얻거나 메이트하나. 캐슬링처럼 그저 좋은 수는 위협이 아니다."""
        if self.idle is None or self.board.is_capture(chess.Move.from_uci(self.best.move)):
            return False  # 내가 먼저 잡을 차례라면 주고받는 도중이다
        rest = self.board.copy(stack=False)
        rest.push(chess.Move.null())
        return Line.of(rest, self.idle.pv[:7]).pays

    @property
    def gap(self) -> float:
        """가장 좋은 수와 둘째 수의 승률 차이."""
        return win_percent(self.cp) - win_percent(self.lines[1].score_cp) if len(self.lines) > 1 else 0.0

    @cached_property
    def grade(self) -> MoveGrade | None:
        return None if self.played is None else grade_move(self.best, self.played)

    @property
    def drop(self) -> float:
        """둔 수가 잃은 승률."""
        return 0.0 if self.played is None else max(0.0, win_percent(self.cp) - win_percent(self.played.score_cp))

    @cached_property
    def step(self) -> Step | None:
        return None if self.played is None else Step(self.board, chess.Move.from_uci(self.played.move))

    @property
    def quiet(self) -> bool:
        return self.step is not None and not self.board.is_capture(self.step.move) and not self.board.gives_check(self.step.move)

    @property
    def fine(self) -> bool:
        return self.grade in (MoveGrade.BEST, MoveGrade.GOOD)

    def line(self, found: EngineLine) -> Line:
        return Line.of(self.board, found.pv)

    @property
    def pieces(self) -> int:
        return chess.popcount(self.board.occupied)


async def measure(engine: StockfishEngine, board: chess.Board, move: str | None = None, before: int | None = None, depth: int = 14) -> Scores:
    """용어를 확인할 값을 한꺼번에 잰다. 수를 주면 여섯 번쯤, 안 주면 두 번쯤 엔진을 부른다."""
    fen = board.fen()
    idle = await engine.analyze_null_move(fen, depth=depth)
    threat = idle.lines[0] if idle and idle.lines else None
    if move is None:
        return Scores(board, (await engine.analyze_position(fen, 3, depth=depth)).lines, idle=threat, before=before)
    found = await engine.evaluate_move(fen, move, multipv=3, depth=depth)
    after = board.copy(stack=False)
    after.push_uci(move)
    replies = (await engine.analyze_position(after.fen(), 3, depth=depth)).lines if any(after.legal_moves) else ()
    stuck = foiled = None
    if replies:
        rest = await engine.analyze_null_move(after.fen(), depth=depth)
        stuck = -rest.lines[0].score_cp if rest and rest.lines else None
        if threat and chess.Move.from_uci(threat.move) in after.legal_moves:
            foiled = (await engine.analyze_position(after.fen(), 1, depth=depth, only=[threat.move])).lines[0].score_cp
    return Scores(board, found.before.lines, found.played, threat, replies, stuck, foiled, before)


def pawns(cp: int) -> str:
    return "메이트만큼" if abs(cp) > 9000 else f"{abs(cp) / 100:.1f}폰"


def _worth(cp: int, tail: str) -> str:
    return "메이트해요" if cp > 9000 else pawns(cp) + tail


def standing(s: Scores) -> str:
    who = me(s.side) if s.cp >= 0 else foe(s.side)
    if s.best.mate_in:
        return f"{who}에게 {abs(s.best.mate_in)}수 메이트가 있어요"
    return f"엔진은 {iga(who)} {pawns(s.cp)} 좋다고 봐요" if abs(s.cp) > EVEN else f"엔진은 {pawns(s.cp)} 차이로 거의 같다고 봐요"


def _better(s: Scores) -> chess.Color:
    return s.side if s.cp >= 0 else not s.side


def _at(line: EngineLine | None) -> tuple[chess.Square, ...]:
    return () if line is None else (chess.Move.from_uci(line.move).to_square,)


# --- 형세 --------------------------------------------------------------------------------


@score_word("evaluation", "평가", "Evaluation", "어느 쪽이 얼마나 좋은지를 숫자로 나타낸 것.", "형세 판단")
def _evaluation(s: Scores) -> Iterable[Hit]:
    yield (), _better(s), standing(s)


@score_word("centipawn", "센티폰", "Centipawn", "폰 하나의 100분의 1. 엔진이 형세를 재는 단위.")
def _centipawn(s: Scores) -> Iterable[Hit]:
    if not s.best.mate_in:
        yield (), _better(s), f"{iga(me(_better(s)))} {abs(s.cp)}센티폰, 곧 {pawns(s.cp)}만큼 좋아요"


@score_word("win_probability", "승률", "Win Probability", "엔진의 점수를 이길 가능성으로 바꾼 값.", "이길 확률", note="Lichess가 사람들의 대국에서 구한 식을 쓴다.")
def _probability(s: Scores) -> Iterable[Hit]:
    yield (), s.side, f"{me(s.side)}의 승률은 {win_percent(s.cp):.0f}%쯤이에요"


@score_word("advantage", "우세", "Advantage", "한쪽의 형세가 더 좋은 것.", "유리")
def _advantage(s: Scores) -> Iterable[Hit]:
    if abs(s.cp) >= SOME:
        yield (), _better(s), standing(s)


@score_word("edge", "엣지", "Edge", "한쪽이 아주 조금 더 좋은 것. 이긴다고 할 만큼은 아니다.", "약간 우세", "미세한 우위")
def _edge(s: Scores) -> Iterable[Hit]:
    if EVEN < abs(s.cp) < SOME:
        yield (), _better(s), standing(s)


@score_word("winning_position", "위닝 포지션", "Winning Position", "잘 두면 이기는 판.", "이기는 판", "이긴 판")
def _winning(s: Scores) -> Iterable[Hit]:
    if abs(s.cp) >= WINNING:
        yield (), _better(s), standing(s)


@score_word("crush", "크러시", "Crush", "상대가 버틸 길이 없을 만큼 크게 이기는 것.", "압살")
def _crush(s: Scores) -> Iterable[Hit]:
    if abs(s.cp) >= 2 * WINNING:
        yield (), _better(s), standing(s)


@score_word("strategic_crush", "전략적 압도", "Strategic Crush", "기물을 따지 않고도 자리와 구조만으로 이기는 판을 만든 것.")
def _strategic(s: Scores) -> Iterable[Hit]:
    who = _better(s)
    if abs(s.cp) >= WINNING and not s.best.mate_in and material(s.board, who) <= 0:
        yield (), who, f"기물은 앞서지 않는데도 {standing(s)}"


@score_word("first_move_advantage", "선공 우위", "First-Move Advantage", "먼저 두는 백이 처음에 갖는 작은 우세.", "선수의 이점")
def _first(s: Scores) -> Iterable[Hit]:
    twin = s.board.mirror()
    if s.side and twin.board_fen() == s.board.board_fen() and 0 < s.cp <= SOME:
        yield (), True, f"양쪽의 모양이 똑같은데 먼저 둘 차례라서 백이 {pawns(s.cp)} 좋아요"


@score_word("drawish", "드로이시", "Drawish", "비길 가능성이 높은 판.", "무승부 냄새")
def _drawish(s: Scores) -> Iterable[Hit]:
    if abs(s.cp) <= EVEN and is_endgame(s.board) and abs(s.threat) <= 60:
        yield (), None, f"남은 기물이 적고 {pawns(s.cp)} 차이라서 비기기 쉬워요"


@score_word("dead_draw", "데드 드로", "Dead Draw", "어느 쪽도 이길 길이 없는 판.", "완전한 무승부")
def _dead(s: Scores) -> Iterable[Hit]:
    if s.board.is_insufficient_material():
        yield (), None, "남은 기물로는 어느 쪽도 메이트할 수 없어요"
    elif abs(s.cp) <= 8 and is_endgame(s.board) and s.rested is not None and abs(s.rested) <= 8:
        yield (), None, "누가 두든, 한 수를 쉬든 평가가 0이에요"


@score_word("unclear", "언클리어", "Unclear", "평가는 비슷한데 기물의 종류나 수가 서로 달라 누가 좋은지 말하기 어려운 판.", "불분명한 판", "복잡한 판")
def _unclear(s: Scores) -> Iterable[Hit]:
    if abs(s.cp) <= 50 and not is_endgame(s.board) and abs(material(s.board, s.side)) >= 100:
        yield (), None, f"기물은 {pawns(material(s.board, s.side))} 차이가 나는데 평가는 거의 같아요"


@score_word("sharp", "샤프", "Sharp", "한 수만 어긋나도 형세가 크게 바뀌는 날카로운 판.", "날카로운 판")
def _sharp(s: Scores) -> Iterable[Hit]:
    if len(s.lines) >= 3 and abs(s.cp) < WINNING and win_percent(s.cp) - win_percent(s.lines[2].score_cp) >= GAP:
        yield _at(s.best), None, f"좋은 수가 몇 개뿐이고, 셋째로 좋은 수만 두어도 {pawns(s.cp - s.lines[2].score_cp)} 나빠져요"


@score_word("dynamism", "다이너미즘", "Dynamism", "기물의 활동과 시간이 구조보다 중요해서, 한 수의 값이 큰 판.", "역동성")
def _dynamic(s: Scores) -> Iterable[Hit]:
    if abs(s.cp) < LOTS and s.threat >= LOTS and not s.board.is_capture(chess.Move.from_uci(s.best.move)):
        yield (), None, "한 수만 쉬어도 메이트를 당할 만큼 시간이 중요해요" if s.threat > 9000 else f"한 수만 쉬어도 {pawns(s.threat)} 나빠질 만큼 시간이 중요해요"


@score_word("solid", "솔리드", "Solid", "약점이 없어 쉽게 무너지지 않는 것.", "단단한 판")
def _solid(s: Scores) -> Iterable[Hit]:
    if s.rested is not None and abs(s.cp) <= 60 and s.rested >= -60 and s.threat <= 50:
        yield (), s.side, f"{eun(me(s.side))} 한 수를 쉬어도 {pawns(max(0, s.threat))}밖에 나빠지지 않아요"


@score_word("playable", "플레이어블", "Playable", "가장 좋지는 않아도 충분히 둘 만한 것.", "둘 만한 수")
def _playable(s: Scores) -> Iterable[Hit]:
    if s.played and s.grade is MoveGrade.GOOD and s.played.score_cp >= -60:
        yield _at(s.played), s.side, f"가장 좋은 수보다 {pawns(s.cp - s.played.score_cp)} 못하지만 둘 만해요"


@score_word("critical_position", "결정적 포지션", "Critical Position", "여기서 어떻게 두느냐로 결과가 갈리는 판.", "승부처")
def _critical(s: Scores) -> Iterable[Hit]:
    if s.gap >= GAP and abs(s.cp) < WINNING or s.gap >= 2 * GAP:
        yield _at(s.best), s.side, f"{eul(s.best.san)} 찾느냐에 따라 승률이 {s.gap:.0f}% 달라져요"


# --- 형세의 까닭 ---------------------------------------------------------------------------


@score_word("compensation", "보상", "Compensation", "기물에서 뒤지는 대신 활동, 공격, 구조에서 그만한 값을 얻은 것.", "대가")
def _compensation(s: Scores) -> Iterable[Hit]:
    for c in chess.COLORS:
        behind, cp = -material(s.board, c), s.cp if c == s.side else -s.cp
        if behind >= 90 and cp >= -EVEN and not s.best.mate_in and s.line(s.best).gain < 90:
            yield (), c, f"{eun(me(c))} 기물에서 {pawns(behind)} 뒤지지만 형세는 뒤지지 않아요"


@score_word("initiative", "주도권", "Initiative", "잇달아 위협해서 상대가 막기만 하게 만드는 힘.", "이니셔티브")
def _initiative(s: Scores) -> Iterable[Hit]:
    if s.idle and s.threatens and s.threat >= LOTS and s.cp <= SOME and not is_endgame(s.board):
        yield _at(s.idle), not s.side, f"{iga(me(s.side))} 막지 않으면 {eul(s.idle.san)} 두어 {_worth(s.threat, '을 얻어요')}"


@score_word("counterplay", "반격", "Counterplay", "불리한 쪽이 맞받아 만드는 위협.", "역습", "카운터플레이")
def _counter(s: Scores) -> Iterable[Hit]:
    if s.idle and s.threatens and s.cp >= SOME and s.threat >= LOTS:
        yield _at(s.idle), not s.side, f"{eun(foe(s.side))} 불리하지만, 그냥 두면 {eul(s.idle.san)} 두어 {_worth(s.threat, '만큼 따라와요')}"


@score_word("squeeze", "스퀴즈", "Squeeze", "상대가 할 일이 없게 해 놓고 서두르지 않고 조금씩 조이는 것.", "조이기")
def _squeeze(s: Scores) -> Iterable[Hit]:
    if s.rested is not None and s.cp >= SOME and s.threat <= 30 and not s.best.mate_in and material(s.board, s.side) <= 100:
        yield (), s.side, f"{eun(foe(s.side))} 한 수를 더 두어도 나아지지 않아서, {eun(me(s.side))} 서두를 까닭이 없어요"


@score_word("zugzwang", "추크츠방", "Zugzwang", "쉴 수 있다면 괜찮은데, 꼭 두어야 해서 나빠지는 것.", "쭉쯔방", "주그츠방")
def _zugzwang(s: Scores) -> Iterable[Hit]:
    if s.rested is not None and win_percent(s.rested) - win_percent(s.cp) >= GAP:
        yield (), s.side, f"{eun(me(s.side))} 쉴 수만 있으면 {pawns(s.rested - s.cp)} 나은데, 꼭 두어야 해서 나빠져요"


def _result(cp: int) -> int:
    return 0 if abs(cp) < LOTS else 1 if cp > 0 else -1


@score_word("mutual_zugzwang", "상호 추크츠방", "Mutual Zugzwang", "누구든 먼저 두는 쪽이 손해인 판.", "서로 추크츠방", "상호추크츠방")
def _mutual(s: Scores) -> Iterable[Hit]:
    if s.rested is not None and _result(s.rested) > _result(s.cp):
        say = {1: "이기", 0: "비기", -1: "지"}
        now, rested = say[_result(s.cp)], say[_result(s.rested)]
        yield (), None, f"같은 판에서 {iga(me(s.side))} 먼저 두면 {iga(me(s.side))} {now}고, {iga(foe(s.side))} 먼저 두면 {iga(me(s.side))} {rested}는 판이에요"


@score_word("fortress", "요새", "Fortress", "기물에서 크게 뒤져도 상대가 뚫고 들어올 수 없는 진.", "포트리스", note="엔진은 요새를 알아보지 못할 때가 있다. 그래서 놓칠 수는 있어도, 여기서 붙인 판은 평가가 실제로 같다.")
def _fortress(s: Scores) -> Iterable[Hit]:
    for c in chess.COLORS:
        behind, cp = -material(s.board, c), s.cp if c == s.side else -s.cp
        if behind >= 200 and abs(cp) <= EVEN and is_endgame(s.board) and s.line(s.best).gain < 200 and abs(s.threat) <= 60:
            yield (), c, f"{eun(me(c))} 기물에서 {pawns(behind)} 뒤지는데도 상대가 뚫고 들어오지 못해요"


@score_word("tablebase", "테이블베이스", "Tablebase", "기물이 몇 개 안 남은 모든 판의 결과를 미리 다 계산해 둔 표.", "정답표")
def _table(s: Scores) -> Iterable[Hit]:
    if s.pieces <= 7:
        yield (), None, f"기물이 {s.pieces}개 남아서, 잘 두었을 때의 결과가 이미 다 계산되어 있는 판이에요"


@score_word("book_win", "북 윈", "Book Win", "이기는 방법이 이론으로 알려진 엔드게임.", "이론상 이김")
def _book_win(s: Scores) -> Iterable[Hit]:
    if s.pieces <= 5 and abs(s.cp) >= 2 * WINNING:
        yield (), _better(s), f"기물이 {s.pieces}개뿐이고 {iga(me(_better(s)))} 이기는 엔드게임이에요"


@score_word("book_draw", "북 드로", "Book Draw", "비기는 방법이 이론으로 알려진 엔드게임.", "이론상 무승부")
def _book_draw(s: Scores) -> Iterable[Hit]:
    if s.pieces <= 6 and abs(s.cp) <= 8:
        yield (), None, f"기물이 {s.pieces}개뿐이고, 잘 두면 비기는 엔드게임이에요"


@score_word("forced_win", "강제 승리", "Forced Win", "상대가 무엇을 두어도 이기는 길이 있는 것.", "필승")
def _forced(s: Scores) -> Iterable[Hit]:
    if (s.best.mate_in or 0) > 0:
        yield _at(s.best), s.side, f"{s.best.san}부터 상대가 무엇을 두어도 {s.best.mate_in}수 안에 메이트예요"


@score_word("forced_mate", "강제 메이트", "Forced Mate", "상대가 무엇을 두어도 막을 수 없는 메이트.", "외통수")
def _forced_mate(s: Scores) -> Iterable[Hit]:
    yield from _forced(s)


@score_word("announced_mate", "예고 메이트", "Announced Mate", "몇 수 뒤에 메이트인지 미리 말하는 것. 옛날 대국의 관습이다.")
def _announced(s: Scores) -> Iterable[Hit]:
    if (s.best.mate_in or 0) >= 2:
        yield _at(s.best), s.side, f"{me(s.side)}의 {s.best.mate_in}수 메이트라고 미리 말할 수 있는 판이에요"


# --- 수의 등급 -----------------------------------------------------------------------------


def _graded(key: str, name: str, en: str, means: str, *also: str, test: Callable[[Scores], str | None], note: str = "") -> None:
    def look(s: Scores) -> Iterable[Hit]:
        if s.played and (why := test(s)):
            yield _at(s.played), s.side, why

    score_word(key, name, en, means, *also, note=note)(look)


def _lost(s: Scores) -> str:
    assert s.played
    if (s.played.mate_in or 0) < 0:
        return f"{s.best.san} 대신 이 수를 두어서 {-(s.played.mate_in or 0)}수 메이트를 허용했어요"
    return f"{s.best.san} 대신 이 수를 두어서 승률이 {s.drop:.0f}% 떨어졌어요"


def _gives_up(s: Scores) -> bool:
    """둔 수가 기물을 내주는 수인가. 상대의 가장 좋은 응수가 그 기물을 잡고, 두 수 뒤에도 그만큼 뒤져 있어야 한다."""
    if s.played is None or not s.replies:
        return False
    course = Line.of(s.board, (s.played.move, *s.replies[0].pv)).course
    return len(course) > 4 and course[2] <= -180 and course[4] <= -180


_graded("best_move", "최선의 수", "Best Move", "그 판에서 가장 좋은 수.", "가장 좋은 수", "베스트 무브", test=lambda s: "엔진이 고른 가장 좋은 수예요" if s.grade is MoveGrade.BEST else None)
_graded("excellent_move", "훌륭한 수", "Excellent Move", "가장 좋은 수와 거의 차이가 없는 수.", "좋은 수", test=lambda s: f"가장 좋은 수와 승률이 {s.drop:.0f}%밖에 차이 나지 않아요" if s.grade is MoveGrade.GOOD and s.drop <= 2 else None)
_graded("great_move", "아주 좋은 수", "Great Move", "다른 수로는 안 되는 판에서 찾아낸 좋은 수.", "그레이트 무브", test=lambda s: f"둘째로 좋은 수보다 승률이 {s.gap:.0f}% 높은 수를 찾았어요" if s.grade is MoveGrade.BEST and s.gap >= GAP else None)
_graded("only_move", "유일수", "Only Move", "형세를 지키는 길이 그 수 하나뿐인 것.", "온리 무브", test=lambda s: f"이 수가 아니면 승률이 {s.gap:.0f}% 떨어져요" if s.grade is MoveGrade.BEST and s.gap >= 15 else None)
_graded("brilliant_move", "탁월수", "Brilliant Move", "기물을 내주는데도 가장 좋은, 찾기 어려운 수.", "브릴리언트", "느낌표 둘", test=lambda s: "기물을 내주는데도 가장 좋은 수예요" if s.grade is MoveGrade.BEST and _gives_up(s) and s.cp >= -EVEN else None, note="사이트마다 기준이 다르다. 여기서는 기물을 내주면서도 가장 좋고, 두고 나서 나쁘지 않은 수를 부른다.")
_graded("brilliancy", "브릴리언시", "Brilliancy", "희생이 들어간 아름다운 승리나 수순.", test=lambda s: "기물을 내주고 이기는 수순이에요" if s.grade is MoveGrade.BEST and _gives_up(s) and s.cp >= WINNING else None)
_graded("sound", "사운드", "Sound", "희생이나 갬빗이 정확히 따져 봐도 말이 되는 것.", "건전한 희생", test=lambda s: "기물을 내주지만 상대가 가장 잘 받아도 나빠지지 않아요" if s.fine and _gives_up(s) else None)
_graded("inaccuracy", "부정확한 수", "Inaccuracy", "조금 손해를 보는 수.", "인애큐러시", test=lambda s: _lost(s) if s.grade is MoveGrade.INACCURACY else None)
_graded("mistake", "실수", "Mistake", "형세를 눈에 띄게 나쁘게 하는 수.", "미스테이크", test=lambda s: _lost(s) if s.grade is MoveGrade.MISTAKE else None)
_graded("blunder", "블런더", "Blunder", "형세를 크게 무너뜨리는 수.", "대실수", test=lambda s: _lost(s) if s.grade is MoveGrade.BLUNDER else None)
_graded("bad_move", "악수", "Bad Move", "두지 않는 편이 나은 나쁜 수.", "나쁜 수", test=lambda s: _lost(s) if s.grade in (MoveGrade.MISTAKE, MoveGrade.BLUNDER) else None)
_graded("losing_move", "패착", "Losing Move", "지지 않던 판을 지는 판으로 만든 수.", "지게 만든 수", test=lambda s: f"이 수 전에는 지는 판이 아니었는데 {pawns(s.played.score_cp)} 뒤지게 됐어요" if s.played and s.cp > -LOTS and s.played.score_cp <= -WINNING else None)
_graded("missed_win", "놓친 승리", "Missed Win", "이길 수 있던 판에서 이기는 길을 놓친 것.", "미스트 윈", test=lambda s: f"{s.best.san}이면 이기는 판이었어요" if s.played and s.cp >= WINNING and s.played.score_cp < LOTS else None)
_graded("miss", "미스", "Miss", "상대의 실수를 벌할 기회를 놓친 것.", "놓친 기회", test=lambda s: f"상대가 바로 앞에서 실수했는데 {eul(s.best.san)} 놓쳤어요" if s.before is not None and win_percent(s.cp) - win_percent(s.before) >= GAP and s.drop >= GAP else None)
_graded("accuracy", "정확도", "Accuracy", "둔 수들이 가장 좋은 수에 얼마나 가까웠는지를 백분율로 나타낸 것.", test=lambda s: f"이 수의 정확도는 {min(100.0, max(0.0, 103.1668 * math.exp(-0.04354 * s.drop) - 3.1669)):.0f}%예요", note="Lichess가 공개한 식을 쓴다. 다른 사이트의 값과는 다르다.")
_graded("perfect_play", "완벽한 플레이", "Perfect Play", "어떤 수도 결과를 나쁘게 하지 않는 플레이.", test=lambda s: "이 수는 아무것도 잃지 않았어요" if s.played and s.played.score_cp >= s.cp else None)
_graded("optimal_play", "최선의 플레이", "Optimal Play", "양쪽이 늘 가장 좋은 수만 두는 것.", test=lambda s: "이 수는 아무것도 잃지 않았어요" if s.played and s.played.score_cp >= s.cp else None)


def _antipositional(s: Scores) -> str | None:
    if s.played and s.drop >= 5 and s.replies and not s.replies[0].mate_in and Line.of(s.board, (s.played.move, *s.replies[0].pv)).gain > -90:
        return f"기물을 잃지는 않지만 자리가 나빠져서 승률이 {s.drop:.0f}% 떨어져요"
    return None


_graded("antipositional", "안티포지셔널", "Antipositional", "기물을 잃지는 않아도 자리나 구조를 망치는 것.", "자리를 망치는 수", test=_antipositional)


def _botez(s: Scores) -> str | None:
    if s.grade is MoveGrade.BLUNDER and s.replies and s.step:
        reply = chess.Move.from_uci(s.replies[0].move)
        if s.step.then.piece_type_at(reply.to_square) == chess.QUEEN and Line.of(s.board, (s.played.move, *s.replies[0].pv)).gain <= -400 if s.played else False:
            return "얻는 것 없이 퀸을 잃어요"
    return None


_graded("botez_gambit", "보테즈 갬빗", "Botez Gambit", "퀸을 실수로 잃는 것을 농담으로 부르는 말.", "퀸 블런더", test=_botez)


# --- 수의 뜻 ------------------------------------------------------------------------------


def _attacks(s: Scores) -> str | None:
    hit = menaces(s.step) if s.step and s.fine else []
    return f"{eul(piece(s.step.then, hit[0]))} 노려요" if s.step and hit else None


_graded("attack", "공격", "Attack", "상대의 기물이나 킹을 노리는 것.", "어택", test=_attacks)


def _stops(s: Scores) -> bool:
    """쉬었으면 상대가 얻었을 것을 이 수가 막았나."""
    return s.fine and s.idle is not None and s.played is not None and (s.foiled is None or s.foiled <= s.idle.score_cp - 50)


_graded("defense", "수비", "Defense", "상대의 위협을 막는 것.", "방어", test=lambda s: f"{foe(s.side)}의 {eul(s.idle.san)} 막아요" if s.idle and s.threatens and s.threat >= 100 and _stops(s) else None)
_graded("defensive_move", "수비적인 수", "Defensive Move", "얻는 것 없이 상대의 위협부터 막는 수.", "수비수", "방어적인 수", test=lambda s: f"쉬면 상대가 {eul(s.idle.san)} 두어 {_worth(s.threat, '을 얻어서')}, 먼저 막아요".replace("메이트해요,", "메이트하니까,") if s.idle and s.threatens and s.played and s.quiet and s.threat >= 100 and _stops(s) and s.line(s.played).gain < 90 else None)


def _prevents(s: Scores) -> str | None:
    if s.idle and s.quiet and 15 <= s.threat < 100 and _stops(s) and s.step:
        rest = s.board.copy(stack=False)
        rest.push(chess.Move.null())
        idea = chess.Move.from_uci(s.idle.move)
        if not rest.is_capture(idea) and not rest.gives_check(idea):
            return f"{iga(foe(s.side))} {eul(s.idle.san)} 두려던 것을 미리 막아요"
    return None


_graded("prophylaxis", "프로필락시스", "Prophylaxis", "당장의 위협이 아니라 상대의 다음 계획을 미리 막는 것.", "예방", "예방수", test=_prevents)


def _waits(s: Scores) -> str | None:
    if s.quiet and s.fine and s.step and not menaces(s.step) and s.stuck is not None and s.replies and win_percent(s.stuck) - win_percent(s.replies[0].score_cp) >= 5:
        return f"차례를 {foe(s.side)}에게 넘겨요. {eun(foe(s.side))} 꼭 두어야 해서 오히려 나빠져요"
    return None


_graded("waiting_move", "대기수", "Waiting Move", "내 쪽은 그대로 두고 차례만 넘기는 수.", "기다리는 수", "웨이팅 무브", test=_waits)
_graded("cheapo", "치포", "Cheapo", "상대가 제대로 받으면 통하지 않지만, 한 번 걸리면 크게 얻는 얕은 함정.", "얕은 함정", test=lambda s: f"{s.replies[0].san}로 받으면 통하지 않지만, 다른 수로 받으면 크게 얻어요" if s.played and len(s.replies) > 1 and s.played.score_cp <= -LOTS and s.replies[1].score_cp <= EVEN else None)


@score_word("swindle", "스윈들", "Swindle", "지는 판에서 상대의 실수를 끌어내 살아나는 것.", "역전 함정")
def _swindle(s: Scores) -> Iterable[Hit]:
    if s.before is not None and s.before <= -WINNING and s.cp >= -50:
        yield _at(s.best), s.side, f"{pawns(s.before)} 지던 판인데 상대의 실수로 살아났어요"


@score_word("equalize", "이퀄라이즈", "Equalize", "나쁘던 형세를 같게 만드는 것.", "균형을 맞추다", "동등하게 만들기")
def _equalize(s: Scores) -> Iterable[Hit]:
    if s.before is not None and -WINNING < s.before <= -50 and abs(s.cp) <= EVEN:
        yield _at(s.best), s.side, f"{pawns(s.before)} 뒤지던 {iga(me(s.side))} 이제 거의 같아졌어요"


def _converts(s: Scores) -> str | None:
    if s.step and s.played and s.fine and s.cp >= WINNING and s.board.is_capture(s.step.move) and is_endgame(s.step.then):
        return f"기물을 바꾸어 이기는 엔드게임으로 가요. 바꾼 뒤에도 {pawns(s.played.score_cp)} 좋아요"
    return None


_graded("conversion", "컨버전", "Conversion", "우세를 실제 승리로 바꾸는 것.", "우세 굳히기", test=_converts)


def _consolidates(s: Scores) -> str | None:
    if s.idle and s.quiet and _stops(s) and s.cp >= LOTS and material(s.board, s.side) >= 100 and s.threat >= 80:
        return f"기물에서 앞선 {iga(me(s.side))} 욕심내지 않고 {eul(s.idle.san)} 먼저 막아요"
    return None


_graded("consolidation", "컨솔리데이션", "Consolidation", "이득을 본 뒤 기물과 킹을 정돈해 우세를 단단히 하는 것.", "정돈", test=_consolidates)

__all__ = ["Scores", "measure", "pawns", "standing"]
