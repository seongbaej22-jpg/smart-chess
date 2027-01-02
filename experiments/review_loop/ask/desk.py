"""프론티어 모델과 주장의 틀을 잇는 창구.

모델은 사람의 말을 주장의 칸으로 옮기고, 잰 표를 말로 옮긴다. 판정은 여기서 나온다. 답을 낼 때 모델은 근거로 쓴 주장과
그 판정을 함께 적어야 하고, 잰 것과 다르면 돌려보낸다. 엔진이 안 본 수순과 판에 없는 기물은 부모 창구가 거른다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import chess

from app.analyzer.stockfish_engine import EngineError, StockfishEngine
from app.coach.moves import as_noun, view_move
from app.core.schemas import Side
from app.tutor.desk import SHOW, Desk, KnownLine, Rejected, ShownStep
from app.tutor.desk import TOOLS as BOARD_TOOLS
from app.tutor.models import ToolSpec
from app.tutor.tutor import Guide
from experiments.review_loop.ask.claim import Claim, from_json
from experiments.review_loop.ask.effect import Idea, Relation, wish
from experiments.review_loop.ask.facts import FACTS
from experiments.review_loop.ask.name import names
from experiments.review_loop.ask.read import points, read
from experiments.review_loop.ask.tell import describe, standing, tell
from experiments.review_loop.ask.terms import TERMS, Term, check, custom, subject
from experiments.review_loop.ask.weigh import Gauge, Line, Link, Scales, Sheet
from experiments.review_loop.engine import RememberingEngine
from experiments.review_loop.evidence import after
from experiments.review_loop.outlook.write import framed

WEIGH, READ, CHECK = "weigh_claim", "read_position", "check_term"
ABOUT = ("board", "general", "ask_back")

VERDICTS = {
    Link.LEGAL: ("illegal", "둘 수 없는 수다"),
    Link.SEEN: ("not_so", "판이 그 이름과 다르다. facts에 어디가 다른지 있다"),
    Link.LINKED: ("unrelated", "이 수와 그 뜻이 이어지지 않는다. 이 수가 없어도 되거나, 이 수로는 안 되거나, 막을 일이 아니다"),
    Link.HOLDS: ("blocked", "상대가 잘 받으면 이루어지지 않는다"),
    Link.WORTH: ("pointless", "이룰 수는 있지만 이루어도 좋아지는 것이 없다"),
    Link.BEST: ("costly", "이룰 수는 있지만 그 대신 더 큰 것을 내준다"),
    Link.WHOLE: ("works", "끝까지 맞는 생각이다"),
}
_LINES = {
    "best": "이 판에서 가장 좋은 수순", "mine": "주장한 수를 두고 서로 가장 잘 둔 수순", "foil": "견준 수로 시작하는 수순",
    "soft": "상대가 주장의 응수 대신 가장 잘 받은 수순", "other": "같은 뜻을 이루는 더 나은 수",
    "idle": "한 수 쉬어 주면 그 일을 이루는 수순", "follow": "상대가 받은 뒤에도 그 일을 밀고 나간 수순", "there": "상대가 받은 뒤의 가장 좋은 수순",
}  # fmt: skip
_SQUARE = re.compile(r"(?<![A-Za-z0-9])[a-h][1-8](?![0-9])")
_SCORE = re.compile(r"(?<![\d.a-h])[+-]?\d+\.\d+")

SYSTEM = """\
너는 체스 코치다. 사용자는 중급 이상이고, 화면의 판을 보며 너와 자유롭게 이야기한다. 배우는 사람이라 되묻고, 반박하고, 자기 생각을 말한다.
너는 사람의 말과 판의 사실 사이를 오간다. 말을 알아듣고 말로 풀어 주는 것이 네 일이고, 맞고 틀림은 도구가 잰 것을 따른다.

한마디를 다루는 차례
1. 말에서 주장을 찾는다. 질문도 반박도 "이 판에서 이 수를 두면, 상대가 이렇게 받아도, 이런 일이 생긴다. 그래서 저 수보다 좋다"의 어느 칸을 묻는 것이다.
   말하지 않은 칸은 앞에서 나눈 이야기에서 가져오고, 거기에도 없으면 비운다.
2. weigh_claim으로 잰다. 사용자가 생각한 수나 뜻이 있으면 네 짐작으로 답하지 말고 꼭 잰다. 이미 잰 주장이면 그 결과를 다시 쓴다.
3. 판정(verdict)이 가리키는 곳, 곧 처음 끊긴 고리로 답한다. 그 까닭은 함께 온 수순에서 찾는다.

추상적인 말
- 체스 용어는 아는 대로 널리 쓴다. 다만 이 판에서 맞는 이름인지는 도구로 확인한 것만 쓴다.
- 사용자가 "이거 나쁜 비숍이지?"처럼 수 없이 용어만 말하면 check_term으로 확인한다. 이름이 판과 다르면(not_so) 어디가 다른지부터 말한다.
- 용어로 의도를 말하면 weigh_claim으로 잰다. 그 모양을 만들려는 뜻("배터리를 만들려고")이면 relation을 becomes로, 그 이름의 것을 공격하거나 잡으려는 뜻("고립된 폰을 노리려고")이면 hits나 takes로 두고 term을 채운다. 약한 칸, 뒤처진 폰, 공간을 쓰려는 뜻은 idea로 채운다.
- 목록에 없는 용어면 포기하지 말고, 그 말이 맞으려면 판에서 무엇이 참이어야 하는지 facts로 풀어 적어 같은 도구로 확인한다. facts로도 풀 수 없는 부분은 확인하지 못했다고 말한다.
- "미리 막는 수"(프로필락시스)는 상대가 하려던 일을 never로 적어 잰다.
- "주도권", "압박", "편하게 두려고" 같은 말은 그래서 누가 무엇을 하게 되는지로 바꾸어 잰다. 압박은 잡으려는 기물로, 주도권은 상대가 막아야만 하는 위협으로 바꾼다.
- 판이 왜 좋은지, 어디를 노리는지, 무슨 계획이 있는지 물으면 read_position을 먼저 본다.
- 거꾸로 잰 사실을 말할 때는 그래서 왜 좋은지까지 잇는다. "폰을 쫓는다"에서 멈추지 말고 그 결과 무엇이 달라지는지 말한다.
- 바꿀 수 없는 말이면 판에서 확인하지 못했다고 솔직히 말하고, 확인한 데까지만 말한다.

답하는 법
- 반드시 show_on_board로 답을 끝낸다. 보통 1~3단계, 모두 합쳐 두 문장에서 다섯 문장이다.
- 첫 문장에서 물은 것에 바로 답한다. 그다음 상대가 어떻게 받는지, 그래서 무엇이 달라지는지를 말한다.
- 사용자의 생각에서 맞는 점이 있으면 먼저 인정하고, 어디에서 막히는지 짚는다. 뜻은 좋은데 수가 안 맞으면 그 뜻에 더 맞는 수(other)를 알려 준다.
- 사용자가 네 말에 반박하면 그 반박을 다시 잰다. 맞으면 고쳐 말하고, 틀리면 까닭을 댄다. 맞장구치려고 판정을 바꾸지 않는다.
- 상대의 수는 잘잘못이 아니라 무엇을 얻으려는 수인지로 말한다.
- 기물 교환은 바꿔야 할 까닭이 있을 때만 권한다.
- 뜻이 크게 다른 두 가지로 읽히고 앞 이야기로도 고를 수 없을 때만 짧게 되묻는다. 어느 쪽이든 답이 비슷하면 그냥 답한다.
- 체스와 상관없는 말에는 한 문장으로 체스 이야기로 돌아온다.

사실
- 수의 좋고 나쁨, 잃고 얻는 것, 상대의 응수는 이 대화에서 도구가 알려 준 것만 말한다. 결과에 없는 까닭을 지어내지 않는다.
- 판에서 보여 주는 수순은 도구 결과에 있는 것을 그대로 쓴다.

말투
- 짧은 존댓말(~해요). 사람에게 말하듯 쓴다. 칸은 "f3", 기물은 "나이트"라고 쓴다. Nf3 같은 기보와 0.8 같은 점수는 쓰지 않는다.
- 전초기지, 나쁜 비숍, 폰 브레이크처럼 확인된 용어로 짧게 말하고, 그래서 왜 좋은지를 잇는다. 용어의 뜻은 물을 때만 풀어 준다. 폰은 뒤로 못 간다 같은 기본 규칙은 설명하지 않는다.
- "엔진", "도구", "판정", "주장" 같은 말은 하지 않는다.

term에 쓰는 이름
""" + "\n".join(f"- {t.key}: {', '.join((t.name, *t.also))}" for t in TERMS.values()) + """

facts에 쓰는 사실
""" + "\n".join(f"- {k}: {f.about}" for k, f in FACTS.items())


def _object(**fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _text(about: str, *choices: str) -> dict[str, Any]:
    return {"type": "string", "description": about, **({"enum": list(choices)} if choices else {})}


_LOOK = next(t for t in BOARD_TOOLS if t.name == "best_moves").schema["properties"]
_BOARD: dict[str, Any] = {"start": _LOOK["start"], "pass_first": _LOOK["pass_first"]}


def _show_spec() -> ToolSpec:
    spec = next(t for t in BOARD_TOOLS if t.name == SHOW)
    used = _object(id=_text("weigh_claim이 준 id"), verdict=_text("그때 받은 verdict를 그대로", *(code for code, _ in VERDICTS.values())))
    claims = {"type": "array", "items": used, "description": "이 답의 근거로 쓴 주장. 잰 것이 없으면 []"}
    about = spec.about.replace("소리 내어 말하면서 판의 기물로", "화면에 보이면서 판에서")
    kind = _text(
        "board: 이 판의 수나 형세를 말한다. 이번 질문에서 도구로 확인한 것이 있어야 한다. "
        "general: 판과 상관없이 체스 일반이나 인사를 말한다. 칸이나 수를 말할 수 없다. ask_back: 뜻을 되묻는다",
        *ABOUT,
    )
    return ToolSpec(SHOW, about, _object(about=kind, claims=claims, **spec.schema["properties"]))


_TERM: dict[str, Any] = {
    "term": _text(
        "체스 용어. 뜻은 처음에 준 목록에 있다. 없으면 none. 목록에 없는 말이면 other로 두고 facts에 푼다",
        "none", "other", *TERMS,
    ),
    "term_name": _text('term이 other일 때 사용자가 쓴 용어 그대로. 아니면 ""'),
    "facts": {
        "type": "array", "items": {"type": "string", "enum": list(FACTS)},
        "description": "term이 other일 때, 그 말이 맞으려면 square의 기물이나 칸에 대해 모두 참이어야 하는 사실. 뜻은 처음에 준 목록에 있다. 아니면 []",
    },
}  # fmt: skip


TOOLS = (
    ToolSpec(
        WEIGH,
        "주장 하나가 어디까지 맞는지 잰다. start의 판에서 moves를 둔 뒤, 둘 차례인 쪽이 move를 두면 relation이 생긴다는 주장이다. "
        "'지킨다'는 상대가 못 잡는다(takes, never), '막는다'는 상대가 거기 못 선다(stands, never)처럼 적는다. 뜻 없이 수만 물으면 relation을 none으로 둔다.",
        _object(
            **_BOARD,
            moves={**_LOOK["moves"], "description": "주장한 수보다 앞서 두어지는 수들. " + _LOOK["moves"]["description"]},
            move=_text('주장한 수. "g1f3"처럼 쓴다'),
            reply=_text('사용자가 정한 상대의 응수. 없으면 ""이고, 그때는 상대의 가장 좋은 응수로 잰다'),
            foil=_text('이 수보다 낫다고 견주는 다른 수. 없으면 ""이고, 그때는 가장 좋은 수와 견준다'),
            relation=_text(
                "생기는 일. takes: square의 기물을 잡아 이득을 본다. hits: square의 기물을 공격한다(쫓는다, 겨눈다, 압박한다). "
                "stands: square에 안전하게 선다. opens: file을 연다. trades: piece끼리 바꾼다. castles: 캐슬링한다. "
                "becomes: 그 수로 square의 기물이나 폰이 term이라는 이름에 맞게 된다(모양을 만들거나 상대에게 약점을 남긴다). none: 뜻을 말하지 않았다",
                "none", *(r.value for r in Relation),
            ),
            never={"type": "boolean", "description": "true면 그 일을 상대가 못 하게 하려는 뜻이다. 그때는 관계를 상대 쪽에서 적는다"},
            square=_text('takes, hits, stands의 칸. becomes면 그 이름이 붙을 기물이 수를 둔 뒤에 있을 칸. 없으면 ""'),
            piece=_text('그 일을 하는 기물의 종류. trades면 맞바꾸는 기물. 상관없으면 ""', "", *(name for name in chess.PIECE_NAMES if name)),
            idea=_text(
                "사용자가 그 일을 부르는 이름. hole: 약한 칸이나 전초기지에 기물을 세운다(stands). backward: 뒤처진 폰을 공격하거나 잡거나 못 나오게 한다(hits, takes, stands+never). "
                "space: 폰을 square까지 밀어 공간을 넓힌다(stands). 판이 그 이름의 정의에 맞는지도 함께 잰다. 그런 이름을 말하지 않았으면 none",
                "none", *(i.value for i in Idea),
            ),
            file=_text('opens의 파일. 없으면 ""', "", *chess.FILE_NAMES),
            **_TERM,
        ),
    ),
    ToolSpec(
        CHECK,
        "체스 용어 하나가 start에서 moves를 둔 판에 맞는지 확인한다. 맞으면 왜 맞는지, 그래서 무엇이 달라지는지, 형세에 얼마나 중요한지를, 틀리면 어디가 다른지를 알려 준다.",
        _object(
            **_BOARD, moves=_LOOK["moves"], **_TERM,
            square=_text('그 이름으로 부르는 기물이나 칸. 파일이면 그 파일의 아무 칸. 킹이나 편 전체를 부르는 말이면 ""'),
            side=_text("그것을 가진 쪽. 빈칸이면 그 칸을 쓰려는 쪽", "white", "black"),
        ),
    ),
    ToolSpec(
        READ,
        "start의 판에서 moves를 둔 뒤의 판이 왜 한쪽에 좋은지를 약점, 공략, 상대의 대응, 서두를 쪽으로 나누어 알려 준다. 몇 초 걸린다.",
        _object(**_BOARD, moves=_LOOK["moves"]),
    ),
    *(t for t in BOARD_TOOLS if t.name != SHOW),
    _show_spec(),
)  # fmt: skip


@dataclass(frozen=True)
class Weighed:
    """잰 주장 하나. 화면에서 무엇을 어떻게 알아들었는지 보여 줄 때도 쓴다."""

    id: str
    claim: Claim
    sheet: Sheet
    named: str

    @property
    def code(self) -> str:
        return VERDICTS[self.sheet.broken][0]


class ClaimDesk(Desk):
    def __init__(
        self, engine: StockfishEngine, now: str, scene: str | None, user: Side, *,
        known: Sequence[KnownLine] = (), depth: int | None = None, gauge: Gauge | None = None,
        past: dict[str, Weighed] | None = None, asked: str = "", note: Callable[[str], None] = lambda text: None,
    ) -> None:  # fmt: skip
        super().__init__(engine, now, scene, user, known=known, depth=depth)
        self._scales, self._note = Scales(engine, gauge), note
        self._all = past if past is not None else {}  # 앞의 질문에서 잰 것도 근거로 쓸 수 있다
        self.weighed: list[Weighed] = []
        self.used: tuple[Weighed, ...] = ()
        self._asked = asked
        self.looked = False  # 이번 질문에서 모델이 도구로 판을 확인했나
        self.about = "board"

    async def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        if name not in (WEIGH, READ, CHECK):
            told = await super().call(name, arguments)
            self.looked = True
            return told
        try:
            board = await self._walk(arguments)
            found = await (self._weigh(board, arguments) if name == WEIGH else self._check(board, arguments) if name == CHECK else self._read(board))
        except EngineError as exc:
            raise Rejected("엔진이 답하지 못했습니다") from exc
        self.looked = True
        return json.dumps(found, ensure_ascii=False, separators=(",", ":"))

    async def glance(self, start: str) -> str:
        """미리 알려 준 가장 좋은 수순은 사용자의 생각을 확인한 것이 아니므로, 확인한 것으로 치지 않는다."""
        return await super().call("best_moves", {"start": start})

    async def admit(self, arguments: Mapping[str, Any]) -> tuple[ShownStep, ...]:
        rest = {k: v for k, v in arguments.items() if k not in ("claims", "about")}
        problems, used = self._grounds(arguments.get("claims") or [])
        if not problems:
            problems += self._unseen(arguments, used)
        steps: tuple[ShownStep, ...] = ()
        try:
            steps = await super().admit(rest)
        except Rejected as exc:
            problems.append(str(exc))
        if problems:
            raise Rejected("\n".join(problems))
        self.used, self.about = used, str(arguments.get("about") or "board")
        return steps

    def false_claims(self, text: str) -> list[str]:
        found = super().false_claims(text)
        if score := _SCORE.search(text):
            found.append(f"{score[0]} 같은 점수 대신 무엇을 얻고 잃는지로 말하세요.")
        return found

    def _grounds(self, told: Any) -> tuple[list[str], tuple[Weighed, ...]]:
        """근거로 댄 판정이 잰 것과 같은가."""
        problems, used = [], []
        for item in told if isinstance(told, list) else []:
            entry = item if isinstance(item, dict) else {}
            one = self._all.get(str(entry.get("id")))
            if one is None:
                problems.append(f"claims: {entry.get('id')}번 주장은 잰 적이 없습니다.")
            elif entry.get("verdict") != one.code:
                problems.append(f"claims: {one.id}번의 판정은 {one.code}({VERDICTS[one.sheet.broken][1]})입니다. 말도 이 판정에 맞게 고치세요.")
            else:
                used.append(one)
        if self.weighed and not used and not problems:
            problems.append("claims: 이번에 잰 주장 가운데 근거로 쓴 것을 적으세요.")
        return problems, tuple(used)

    def _unseen(self, told: Mapping[str, Any], used: Sequence[Weighed]) -> list[str]:
        """확인하지 않고 짐작으로 쓴 답인가."""
        if used or self.looked:
            return []
        steps = [s for s in told.get("steps") or [] if isinstance(s, dict)]
        said = " ".join(str(s.get("say", "")) for s in steps)
        about, moves = told.get("about"), any(s.get("moves") for s in steps)
        if about == "ask_back" and "?" in said and not moves:
            return []
        if about == "general" and not (moves or _SQUARE.search(said) or _SQUARE.search(self._asked)):
            return []
        return [
            f"이번 질문에서 확인한 것이 없습니다. 사용자가 수나 뜻을 말했으면 {WEIGH}으로 재고, 판을 물었으면 {READ}이나 best_moves로 본 뒤 답하세요. "
            "앞에서 잰 주장으로 답하는 것이면 claims에 적으세요. 판과 상관없는 말이면 about을 general로 두고 칸과 수를 빼세요."
        ]

    async def _walk(self, arguments: Mapping[str, Any]) -> chess.Board:
        """start에서 moves를 둔 판."""
        start = arguments.get("start", "now")
        if start not in ("now", "scene"):
            raise Rejected("start는 now나 scene이어야 합니다")
        board = self._open(start, arguments.get("pass_first") is True)
        for uci in _moves(arguments.get("moves")):
            await self._require_legal(board, uci)
            self._learn(board, (uci,))
            board.push_uci(uci)
        self._see(board)
        return board

    async def _weigh(self, board: chess.Board, told: Mapping[str, Any]) -> dict[str, Any]:
        claim = _claim(board, told)
        assert claim.move is not None
        await self._require_legal(board, claim.move)
        if claim.foil:
            await self._require_legal(board, claim.foil)
        if claim.reply:
            await self._require_legal(after(board, claim.move), claim.reply, "reply: ")
        named = _named(claim)
        self._note(named)
        sheet = await self._scales.weigh(claim)
        one = Weighed(str(len(self._all) + 1), claim, sheet, named)
        self._all[one.id] = one
        self.weighed.append(one)
        code, means = VERDICTS[sheet.broken]
        found: dict[str, Any] = {"id": one.id, "claim": named, "verdict": code, "means": means}
        found["move_itself"] = "가장 좋은 수와 비슷하게 좋다" if sheet.lost <= 3 else "가장 좋은 수보다 조금 못하다" if sheet.lost <= 10 else "가장 좋은 수보다 많이 못하다"
        if claim.foil:
            found["move_itself"] = found["move_itself"].replace("가장 좋은 수", "견준 수")
        if sheet.before:
            found["already"] = "상대는 지금도 그 일을 할 수 있다" if claim.effect and claim.effect.never else "이 수가 없어도 지금 그 일을 할 수 있다"
        found["facts"] = tell(sheet, fresh=False)
        if called := await names(self._scales, sheet):
            found["names"] = called  # 이 수가 하는 일과 바꾸는 모양을 부르는 용어
        found["lines"] = self._lines(board, sheet)
        return found

    def _lines(self, board: chess.Board, sheet: Sheet) -> dict[str, Any]:
        """잰 수순을 모두 배우고, 모델이 그대로 보여 줄 수 있게 시작하는 판과 함께 적는다."""
        claim, told = sheet.claim, {}
        assert claim.move is not None
        denies = claim.effect is not None and claim.effect.never
        then = board.copy(stack=False)
        then.push_uci(claim.move)
        met = then.copy(stack=False)
        if sheet.answer:
            met.push_uci(sheet.answer)
        mine, reply = [claim.move], [sheet.answer] if sheet.answer else []
        starts: dict[str, tuple[chess.Board, list[str], bool]] = {key: (board, [], False) for key in ("best", "mine", "foil", "soft", "other")}
        starts |= {"idle": (board, [], True) if denies else (then, mine, True), "follow": (then, mine, False) if denies else (met, mine + reply, False)}
        starts["there"] = (met, mine + reply, False)
        for key, (begun, before, passes) in starts.items():
            line: Line | None = getattr(sheet, key)
            if line is None or not line.moves or (key == "best" and sheet.mine is not None and line.moves[0] == claim.move):
                continue
            if passes:
                begun = begun.copy(stack=False)
                begun.push(chess.Move.null())
                begun = chess.Board(begun.fen())
            moves = line.moves[:8]
            self._learn(begun, moves)
            entry: dict[str, Any] = {"what": _LINES[key], "moves": list(moves), "meaning": _meaning(begun, moves[:5]), "result": standing(line.cp, board.turn)}
            if before:
                entry["after"] = before
            if passes:
                entry["pass_first"] = True
            told[key] = entry
        if sheet.slow:
            told["slow"] = {"what": "상대가 두 번 쉬어야 이루는 차례", "moves": list(sheet.slow), "after": mine}
        return told

    async def _check(self, board: chess.Board, told: Mapping[str, Any]) -> dict[str, Any]:
        term = _term(told)
        if term is None:
            raise Rejected("term을 고르거나, other로 두고 term_name과 facts를 채우세요")
        side = told.get("side") == "white"
        try:
            found = subject(term, board, chess.parse_square(told["square"]) if told.get("square") else None, side)
        except ValueError as exc:
            raise Rejected(f"{told.get('square')}: 칸을 읽을 수 없습니다") from exc
        if found is None:
            raise Rejected("그 칸에는 기물이 없습니다. 판을 다시 보고 square를 고치세요")
        one = check(term, board, *found)
        self._note(f"{one.mark.term.name}인지")
        if one.holds:
            one = await self._scales.measured(board, one.mark)
        text = describe(one, board)
        if term.key not in TERMS:
            text += " 이 이름은 적어 준 사실로만 확인했어요."
        return {"term": term.name, "holds": one.holds, "facts": text}

    async def _read(self, board: chess.Board) -> dict[str, Any]:
        self._note("이 판이 왜 좋은지")
        if not isinstance(self._engine, RememberingEngine):
            raise Rejected("이 도구는 지금 쓸 수 없습니다. best_moves를 쓰세요")
        parts = await framed(self._engine, board.fen(), {}) if any(board.legal_moves) else []
        plans = await read(self._scales, board) if any(board.legal_moves) else []
        shapes = [{"side": "백" if c.mark.side else "흑", "term": c.mark.term.name, "text": describe(c, board)} for c in await points(self._scales, board)] if any(board.legal_moves) else []
        both: dict[str, Any] = {"shapes": shapes} if shapes else {}
        both |= {"plans": [{"side": "백" if p.who else "흑", "text": p.text, "move": p.claim.move, "pass_first": p.who != board.turn} for p in plans]} if plans else {}
        for plan in plans:
            if plan.sheet.mine is not None and plan.who == board.turn:
                self._learn(board, plan.sheet.mine.moves[:8])
        if not parts:
            return {**both, "reading": "어느 쪽이 뚜렷이 좋지 않거나, 서로 잡는 도중이라 판의 모양으로 말할 것이 없다"}
        for part in parts:
            self._learn(board, part.line)
        return {**both, "to_move": "백" if board.turn else "흑", "reading": [{"title": p.title, "text": p.text, "moves": list(p.line[:8])} for p in parts]}


def guide(make: Callable[..., Desk]) -> Guide:
    return Guide(SYSTEM, TOOLS, make, brief)


_KEEP = ("id", "claim", "verdict", "means", "move_itself", "facts", "names", "term", "holds", "reading", "plans", "shapes")


def brief(who: str, text: str) -> str:
    """끝난 질문의 기록에서, 다음 이야기에 쓸 말만 남긴다. 수순은 다시 재면 바로 나온다."""
    if who == "user":
        return "\n".join(line for line in text.splitlines() if not line.startswith("엔진이 본 "))
    try:
        found = json.loads(text)
    except ValueError:
        return text[:300]
    kept = {k: v for k, v in found.items() if k in _KEEP} if isinstance(found, dict) else {}
    for key in ("reading", "plans", "shapes"):
        if isinstance(kept.get(key), list):
            kept[key] = [part.get("text", "") for part in kept[key]]
    kept["note"] = "지난 질문의 결과라 수순은 뺐다. 다시 보여 주려면 도구를 다시 부른다"
    return json.dumps(kept, ensure_ascii=False, separators=(",", ":"))


def _moves(told: Any) -> list[str]:
    if told is None:
        return []
    if not isinstance(told, list) or len(told) > 12:
        raise Rejected("moves는 열두 수까지의 목록이어야 합니다")
    return [_uci(m) for m in told]


def _uci(told: Any) -> str:
    try:
        return chess.Move.from_uci(str(told)).uci()
    except ValueError as exc:
        raise Rejected(f'{told}: 수는 "g1f3"처럼 출발 칸과 도착 칸으로 쓰세요') from exc


def _term(told: Mapping[str, Any]) -> Term | None:
    key = told.get("term")
    if key in (None, "", "none"):
        return None
    try:
        return custom(str(told.get("term_name") or "그 말"), [str(f) for f in told.get("facts") or []]) if key == "other" else TERMS[str(key)]
    except (ValueError, KeyError) as exc:
        raise Rejected(f"용어를 읽을 수 없습니다: {exc}") from exc


def _claim(board: chess.Board, told: Mapping[str, Any]) -> Claim:
    if not told.get("move"):
        raise Rejected("move가 비어 있습니다. 수를 정하지 않은 질문이면 best_moves나 read_position을 쓰세요")
    relation, never = told.get("relation") or "none", told.get("never") is True
    effect = None
    if relation != "none":
        who = board.turn is not never  # 막으려는 일은 상대가 하는 일이다
        effect = {"relation": relation, "who": "white" if who else "black", "never": never, **{k: told.get(k) or None for k in ("square", "piece", "file")}}
        term = _term(told)
        effect["term"] = None if term is None else term.key if term.key in TERMS else {"name": term.name, "facts": list(term.parts)}
        effect["idea"] = told.get("idea") if told.get("idea") not in (None, "", "none") else None
    slots = {k: _uci(told[k]) if told.get(k) else None for k in ("move", "reply", "foil")}
    try:
        return from_json({"fen": board.fen(), "effect": effect, **slots})
    except (ValueError, KeyError) as exc:
        raise Rejected(f"주장을 읽을 수 없습니다: {exc}") from exc


def _named(claim: Claim) -> str:
    """알아들은 주장을 말로: '백이 c6 폰을 잡으려는 생각으로, 백 퀸을 c2로 옮기는 수'."""
    board = claim.board
    told = as_noun(view_move(board, claim.move or ""))
    if claim.effect is not None:
        told = f"{wish(claim.effect, board)} 생각으로, {told}"
    if claim.reply:
        told += f". 상대는 {as_noun(view_move(after(board, claim.move or ''), claim.reply))}로 받는다"
    if claim.foil:
        told += f". 견주는 수는 {as_noun(view_move(board, claim.foil))}"
    return told


def _meaning(board: chess.Board, moves: Sequence[str]) -> str:
    board, names = board.copy(stack=False), []
    for uci in moves:
        names.append(as_noun(view_move(board, uci)))
        board.push_uci(uci)
    return ", ".join(names)


__all__ = ["READ", "SYSTEM", "TOOLS", "VERDICTS", "WEIGH", "ClaimDesk", "Weighed", "guide"]
