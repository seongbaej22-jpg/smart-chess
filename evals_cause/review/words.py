"""복기 설명에서 낱말을 읽는 정규식과, 말한 것이 수순에서 참인지 보는 함수. grade.py와 grade_quiet.py가 함께 쓴다."""

from __future__ import annotations

import re
from collections.abc import Iterable

import chess

from evals_cause.reading import Said
from evals_cause.review.contract import Cell
from evals_cause.review.facts import Way, passed
from evals_cause.truth import falsehoods

GUESSES = 2  # 맞지 않는 방식을 이만큼 함께 대면 아무 방식이나 늘어놓은 것이다

NAMES = {"폰": "P", "나이트": "N", "비숍": "B", "룩": "R", "퀸": "Q", "킹": "K"}
KIND = "|".join(NAMES)
SQUARE = re.compile(r"(?<![a-zA-Z0-9])([a-h][1-8])(?!\d)")
WORD = re.compile(rf"(?<!프로모션 )({KIND})(?!사이드)")
NAMED = re.compile(rf"(?<![a-zA-Z0-9])([a-h][1-8])(?:의)? ({KIND})(?!사이드)")
PUT = re.compile(r"노려(?:지던|진)|(?<!자리를 )옮기(?:면|는|세요)|옮겨 (?:두|보)|두면|보내면|가면")  # 수를 부르는 말이지 대응하는 방식이 아니다
IF_IDLE = re.compile(r"가만히 있으면|(?:그대로|그냥) 두면|놔두면")  # 아직 일어나지 않은 일을 말한다
HUNTER = re.compile(rf"({KIND})[이가] ")
PASSIVE = re.compile(r"노려(?:지던|진)")
MATE = re.compile(r"메이트")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
AIMS = re.compile(r"노[리려린]|겨[누눠눈]|위협|공격|압박|잡으려|따려|얻으려|메이트|잃|빼앗|이득을")
NOTHING = re.compile(r"(?:위협|노림|노리는 것|아이디어|까닭|뜻)[은는이가도]? ?(?:\S+ ){0,2}(?:없|아니|안 보|못 찾)")
TAKES = re.compile(r"잃|따[요내낸고려면]|딸|잡|얻|벌[어려]|내[줘주준]|빼앗|이득|떨어[지져]|공짜|메이트|승진|퀸이 되|퀸을 만들")
KEEPS = re.compile(r"지[키켜킬]|잃지|쫓기지|당하지|안 당|안 잃|안전|살[아려릴]|무사|피[해하할]|막[아을]|남[아습는]|벗어|버[텨티]")
LEFT = re.compile(
    r"막지|못 막|안 막|막을 수 없|그대로|놔[두뒀]|놓[쳤아친]|내버려|무시|신경|지키지|대비|피하지|대응|그냥|상관없|모르|여전히|못 보|보지 못"
)
HELPED = re.compile(r"도[와왔운]|돕|열어|열[려렸]|비켜|풀[어려렸]|치워|떠나|스스로|불러|자리를 내|더 쉽|더 빨|거들")
SIZE = re.compile(r"폰 ?\d|점|가치|유리|좋아[져지]|나아")
EVEN = re.compile(r"되찾|균형|본전|손해(?:가|를|는)? ?(?:없|안|보지)")
ADVICE = re.compile(r"더 좋았|좋았을|뒀어야|두는 (?:게|편이|것이)")
MY_MOVE = re.compile(r"(?:둔|옮긴|잡은|보낸|간|내|이|나쁜) 수|두면|옮기면|잡으면|보내면|가면|[둬겨해]서")
SUBJECT = re.compile(rf"([a-h][1-8]) (?:{KIND})[이가은는] ")
SUFFERS = re.compile(r"잡[히혀힐]|위험|떨어[지져]|공짜|당[하해]|묶|지켜|살[아려]|안전|사라[지져]|남[아습는]")
SPARED = re.compile(r"안전|잃지|안 잃|안 잡|잡히지|살[아려]")
TIES = re.compile(r"계획|막는 대신|노리던|[하으]려던|그 ?(?:위협|노림|아이디어|계획|공격|수|칸|길|줄|체크|메이트)|그걸|그것|이를")
CHECK_FIRST = re.compile(r"체크(?:라서|여서|부터|를 먼저|로 먼저|하면서|를 걸|로 시작|를 해서|해서)|먼저 체크")
WAYS: dict[Way, re.Pattern[str]] = {
    Way.BLOCK: re.compile(r"(?:되지 않|못 ?하|안 되)게 |막[아으는고히혀힌]|끊|지[켜키킬]|수비|없애|받[쳐치]|더는? 못|못 (?:들어|오|와|두|가)|나갈 (?:칸|곳|길)|숨통"),
    Way.MOVE: re.compile(r"피[해하할]|비[켜키킨](?!도|면|기)|옮[겨기긴]|치[워우운]|[빼뺀]|도망|빠[져지]|캐슬링|벗어"),
    Way.FORCE: re.compile(r"체크(?!메이트|가 (?:아니|안|되지)|[는도] (?:아니|안)|를 피|에서)"),
    Way.COUNTER: re.compile(r"맞[불서받]|되받|역으로|반격|더 큰 위협|(?:노려|노리|공격|위협|겨눠|겨누)|시간이 없|겨를"),
    Way.TAKE: re.compile(r"잡[아고으는]|따[내고서]|딴"),
    Way.TRADE: re.compile(r"내주|내줘|내준|(?<!상)대가|희생|맞바[꿔꾸]"),
}
LOST = re.compile(
    rf"({KIND})(?:[과와] (?:(?:백|흑) )?(?:[a-h][1-8](?:의)? )?({KIND}))?[을를]? "
    r"(?:(?:그냥|공짜로|먼저|차례로|함께|모두|다|바로|하나|더|거저) )*(?:잃어|잃게|잃는|잃고|잃었|따[요내낸고서려]|딸|잡[아고으힐혀]|내[줘주준]|빼앗)"
)


def can_take(text: str, board: chess.Board) -> bool:
    """"가만히 있으면 흑 룩이 c2 폰을 잡으려고 해요"가 참인가. board에서 둘 쪽이 쉬면 정말 그렇게 잡을 수 있나."""
    targets, hunter = NAMED.findall(text), HUNTER.search(text)
    if not IF_IDLE.search(text) or not targets or hunter is None or board.is_check():
        return False
    square, kind = chess.parse_square(targets[-1][0]), NAMES[targets[-1][1]]
    view = passed(board)
    prey = view.piece_at(square)
    takers = {p.symbol().upper() for m in view.legal_moves if m.to_square == square and (p := view.piece_at(m.from_square))}
    return prey is not None and prey.symbol().upper() == kind and NAMES[hunter[1]] in takers


def along(start: chess.Board, line: Iterable[str]) -> list[chess.Board]:
    """답이 보여 준 수순의 장면들. 둘 수 없는 수에서 멈춘다."""
    view, boards = start.copy(stack=False), []
    for uci in line:
        try:
            view.push(view.parse_uci(uci))
        except ValueError:
            break
        boards.append(view.copy(stack=1))
    return boards


def untrue(text: str, boards: list[chess.Board]) -> list[str]:
    """어느 장면에서도 참이 아닌 말. 한 문장이 수를 두기 전과 뒤를 함께 말할 수 있어 기물은 하나씩 본다."""
    checks = [set(falsehoods(Said(text=text, fen=b.fen()))) for b in boards]
    missing = [{w for w in c if w.startswith("없는 기물")} for c in checks]
    if never := set.intersection(*missing):
        return sorted(never)
    related = [c for c, m in zip(checks, missing, strict=True) if not m]  # 말한 기물이 모두 있는 장면
    return sorted(related[0])[:1] if related and all(related) else []


def after(board: chess.Board, uci: str) -> chess.Board:
    view = board.copy(stack=False)
    view.push_uci(uci)
    return view


def forks(board: chess.Board) -> bool:
    """방금 둔 기물이 두 기물을 함께 노리나."""
    if not board.move_stack or not board.peek():
        return False
    spot = board.peek().to_square
    return not falsehoods(Said(text=f"{chess.square_name(spot)}에서 포크예요.", fen=board.fen()))


def walk(board: chess.Board, line: Iterable[str]) -> tuple[list[chess.Board], set[str]]:
    view, boards, lost = board.copy(stack=False), [board], set()
    for uci in line:
        move = chess.Move.from_uci(uci)
        piece = view.piece_at(move.to_square)
        if view.is_capture(move):
            lost.add(piece.symbol().upper() if piece else "P")
        view.push(move)
        boards.append(view.copy(stack=1))
    return boards, lost


def check_shown(name: str, cell: Cell, start: chess.Board, best: str | None, played: set[str]) -> list[str]:
    """보여 주겠다는 수순을 정말 둘 수 있고, 잡는다고 한 기물이 그 수순에서 잡히나."""
    if not cell.line:
        return []
    view = start.copy(stack=False)
    for uci in cell.line:
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return [f"{name}: 둘 수 없는 수순"]
        if move not in view.legal_moves:
            return [f"{name}: 둘 수 없는 수순"]
        view.push(move)
    if name in ("answer", "gain") and cell.line[0] != best:
        return [f"{name}: 말한 수와 보여 주는 수가 다름"]
    _, lost = walk(start, cell.line)
    told = " ".join(t for t in SENTENCE.split(cell.text) if not IF_IDLE.search(t))  # 막아 낸 계획은 수순에 나오지 않는다
    named = {NAMES[w] for pair in LOST.findall(told) for w in pair if w}
    if lost and named - lost - played and not WAYS[Way.TRADE].search(cell.text) and not KEEPS.search(cell.text):
        return [f"{name}: 잡는다고 한 기물이 수순에서 잡히지 않음"]
    return []


def is_guessing(told: set[Way], true: set[Way]) -> bool:
    """맞지 않는 방식을 섞어 아무 방식이나 늘어놓았나."""
    return len(told - true) >= GUESSES or len(told) > GUESSES and bool(told - true)
