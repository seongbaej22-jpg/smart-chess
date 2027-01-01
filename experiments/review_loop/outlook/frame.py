"""구도를 약점, 공략, 상대의 대응, 서두를 쪽의 차례로 말한다.

약점은 고쳐 본 판에서 우세가 사라지거나, 좋은 수순이 정말 그곳을 노릴 때만 댄다. 앞으로 둘 수에는 왜 그 수인지와
상대가 잡으면 어떻게 되는지를 붙인다. 맞는 약점이 없으면 기물의 활동으로 말한다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from statistics import median

import chess

from app.analyzer.fact_extractor import PIECE_VALUES, best_exchange, exchange_gain
from app.analyzer.stockfish_engine import StockfishEngine
from app.coach.korean import josa
from evals_cause.outlook.contract import Outlook
from experiments.review_loop.outlook.measure import Change, Scene, settled
from experiments.review_loop.outlook.see import About, Fact, cramped, facts, side_name
from experiments.review_loop.outlook.tell import _aim, _does, _route
from experiments.review_loop.outlook.weak import (
    PAWNS,
    Kind,
    Weakness,
    rank_of,
    repaired,
    weaknesses,
)
from experiments.review_loop.outlook.why import because
from experiments.review_loop.words import acts, piece, sent

Params = Mapping[str, float]
_CAP = 1000


@dataclass(frozen=True)
class Part:
    """제목 하나와 그 아래 글. line은 글과 함께 보여 줄 수순이다."""

    title: str
    text: str
    line: tuple[str, ...] = ()


@dataclass(frozen=True)
class Weighed:
    weak: Weakness
    share: float | None  # 고치면 사라지는 우세의 몫. 고쳐 볼 수 없으면 None
    aimed: int | None  # 좋은 수순에서 처음으로 그곳을 노리는 수의 차례
    hit: bool = False  # 지금 이미 그곳을 노리고 있는가


def _value(board: chess.Board, square: chess.Square) -> int:
    return PIECE_VALUES[board.piece_type_at(square) or chess.PAWN]


def _zone(weak: Weakness) -> chess.SquareSet:
    """그 약점을 노린다고 말할 수 있는 칸."""
    if weak.kind in PAWNS:
        return chess.SquareSet([weak.square] + ([weak.hole] if weak.hole is not None else []))
    return chess.SquareSet(chess.BB_KING_ATTACKS[weak.square] | chess.BB_SQUARES[weak.square])


def aims(board: chess.Board, uci: str, weak: Weakness) -> bool:
    """그 수를 두면 약점을 새로 노리는가. 약점의 주인이 둔 수는 세지 않는다."""
    move, then = chess.Move.from_uci(uci), board.copy(stack=False)
    if board.turn == weak.side:
        return False
    then.push(move)
    zone = _zone(weak)
    if weak.kind in PAWNS and then.color_at(weak.square) != weak.side:
        return move.to_square == weak.square
    if move.to_square in zone:
        return True
    new = (then.attacks(move.to_square) & zone) - board.attacks(move.from_square)
    if weak.kind in PAWNS:
        return bool(new)
    if then.piece_type_at(move.to_square) == chess.PAWN:  # 킹 앞의 길을 여는 폰
        return bool(then.attacks(move.to_square) & then.pieces(chess.PAWN, weak.side)) and abs(chess.square_file(move.to_square) - chess.square_file(weak.square)) <= 2
    file = chess.square_file(move.to_square)
    lined = then.piece_type_at(move.to_square) in (chess.ROOK, chess.QUEEN) and file in weak.files and not then.pieces(chess.PAWN, not weak.side) & chess.SquareSet(chess.BB_FILES[file])
    return bool(new) or lined or then.is_check()


def _first(scene: Scene, weak: Weakness, ahead: int) -> int | None:
    board = scene.board.copy(stack=False)
    for n, uci in enumerate(scene.lines[0].pv[:ahead]):
        if aims(board, uci, weak):
            return n
        board.push_uci(uci)
    return None


async def weigh(engine: StockfishEngine, scene: Scene, p: Params) -> list[Weighed]:
    """나쁜 쪽의 약점마다 고친 판을 재서, 중요한 것부터."""
    found = []
    for weak in weaknesses(scene.board, not scene.good):
        shares = []
        for board in repaired(scene.board, weak):
            cp = (await engine.analyze_position(board.fen(), 1, depth=int(p["depth"]))).lines[0].score_cp
            cp = max(-_CAP, min(_CAP, cp if board.turn == scene.good else -cp))
            shares.append((scene.edge - cp) / scene.edge)
        share = median(shares) if shares else None
        if weak.kind is Kind.OPEN:  # 공격할 큰 기물을 없애 본 판으로 대신 잰다
            share = max((t.share for t in scene.tests if t.change in (Change.QUEENS, Change.ROOKS, Change.HEAVY)), default=None)
        found.append(Weighed(weak, share, _first(scene, weak, int(p["ahead"])), bool(scene.board.attackers(scene.good, weak.square))))
    return sorted(found, key=lambda w: -_rank(w))


def _rank(w: Weighed) -> float:
    return min(w.share or 0.0, 1.2) + (0.5 if w.hit else 0.5 - 0.03 * w.aimed if w.aimed is not None else 0.0)


def matters(w: Weighed, p: Params) -> bool:
    """고치면 우세가 크게 줄고, 좋은 수순도 정말 그곳을 노릴 때만. 한쪽만으로는 지어낸 까닭이 되기 쉽다."""
    return (w.share or 0.0) >= (p["share"] if w.aimed is not None else p["alone"]) and (w.aimed is not None or w.hit)


def refuted(board: chess.Board, square: chess.Square) -> tuple[str, chess.Square] | None:
    """방금 square에 둔 기물을 상대가 잡으면 더 큰 것을 잃는 까닭과 벌하는 기물의 칸: 'e5 폰으로 잡으면 e1 룩이 e7 퀸을 잡아요'."""
    for take in board.generate_legal_captures(to_mask=chess.BB_SQUARES[square]):
        gain = _value(board, square)
        then = board.copy(stack=False)
        then.push(take)
        best: tuple[int, chess.Move] | None = None
        for back in then.generate_legal_captures():
            if back.to_square == square or _value(then, back.to_square) < 300:
                continue
            idle = board.copy(stack=False)  # 잡기 전에도 잡을 수 있던 것이면 이 수와 상관없다
            idle.turn, idle.ep_square = not board.turn, None
            if idle.is_valid() and back in idle.legal_moves and exchange_gain(idle, back) >= 150:
                continue
            net = exchange_gain(then, back) - gain
            if net >= 150 and (best is None or net > best[0]):
                best = net, back
        if best is not None:
            by, prey = piece(then, best[1].from_square), piece(then, best[1].to_square)
            return f"{josa(piece(board, take.from_square), '으로/로')} 잡으면 {josa(by, '이/가')} {josa(prey, '을/를')} 잡아요", best[1].from_square
    return None


def _purpose(board: chess.Board, line: tuple[str, ...], weak: Weakness | None) -> str | None:
    """그 수를 두는 까닭 '…려고'. 약점을 노리는 수면 약점으로 말한다."""
    uci = line[0]
    move = chess.Move.from_uci(uci)
    if weak is not None and weak.kind in PAWNS and aims(board, uci, weak) and move.to_square != weak.square:
        owner = f"{side_name(weak.side)}의"
        if move.to_square == weak.hole:
            return f"{owner} {piece(board, weak.square)} 앞의 약한 칸을 차지하려고"
        then = board.copy(stack=False)
        then.push(move)
        if weak.hole is not None and weak.square not in then.attacks(move.to_square):
            return f"{owner} {josa(piece(board, weak.square), '이/가')} {josa(chess.square_name(weak.hole), '으로/로')} 못 나오게 하려고"
        return f"{owner} 약한 {josa(piece(board, weak.square), '을/를')} 압박하려고"
    goal = opens(board, line) or _does(board, uci, line)
    if goal is None and weak is not None and weak.kind not in PAWNS and aims(board, uci, weak):
        goal = _beside(board, move, weak)
    goal = goal or _aim(board, line)
    if goal is not None and board.is_capture(move) and board.piece_type_at(move.to_square) != chess.PAWN and "겹치게" in goal:
        return None  # 기물을 잡는 수에서 폰의 모양은 덤이다
    if goal is not None and board.is_capture(move) and goal.endswith("겨누려고"):
        return None
    if goal is not None and goal.endswith("못 오게 하려고") and because(board, line, goal) is None:
        return None  # 그 칸이 왜 중요한지 대지 못하면 막는다는 말도 하지 않는다
    return goal.replace("내 ", f"{side_name(board.turn)}의 ") if goal else None


def _beside(board: chess.Board, move: chess.Move, weak: Weakness) -> str | None:
    """킹 옆의 어느 칸을 새로 겨누는가."""
    then = board.copy(stack=False)
    then.push(move)
    home = then.king(weak.side)
    assert home is not None
    spots = [s for s in (then.attacks(move.to_square) & chess.SquareSet(chess.BB_KING_ATTACKS[home])) - board.attacks(move.from_square) if then.color_at(s) != board.turn]
    spots.sort(key=lambda s: then.piece_at(s) is None)
    return f"{side_name(weak.side)} 킹 옆의 {josa(piece(then, spots[0]), '을/를')} 겨누려고" if spots else None


def _faint(goal: str | None) -> bool:
    """참이지만 그래서 무엇이 좋은지 들리지 않는 까닭. 더 나은 말이 있으면 쓰지 않는다."""
    return goal is None or goal.startswith("중앙의") or goal.endswith(("길을 열려고", "킹 앞을 막으려고")) or (goal.endswith("겨누려고") and "킹 옆" not in goal)


def opens(board: chess.Board, line: tuple[str, ...]) -> str | None:
    """폰을 밀어 상대 폰과 맞바꾸고 그 길을 룩이나 퀸이 쓰는 수. 이어지는 수순에서 정말 그렇게 될 때만."""
    move, side = chess.Move.from_uci(line[0]), board.turn
    if board.piece_type_at(move.from_square) != chess.PAWN or board.is_capture(move):
        return None
    then = board.copy(stack=False)
    then.push(move)
    prey = [s for s in then.attacks(move.to_square) if then.piece_at(s) == chess.Piece(chess.PAWN, not side)]
    swapped = False
    for uci in line[1:]:
        step = chess.Move.from_uci(uci)
        if then.piece_type_at(step.from_square) == chess.PAWN and then.is_capture(step) and {step.from_square, step.to_square} & {move.to_square, *prey}:
            swapped = True
        then.push(step)
        file = chess.square_file(step.to_square)
        heavy = then.piece_type_at(step.to_square) in (chess.ROOK, chess.QUEEN) and then.color_at(step.to_square) == side
        gone = not then.pieces(chess.PAWN, side) & chess.SquareSet(chess.BB_FILES[file])
        if swapped and prey and heavy and gone and board.pieces(chess.PAWN, side) & chess.SquareSet(chess.BB_FILES[file]):
            return f"{side_name(not side)}의 {josa(piece(board, prey[0]), '과/와')} 맞바꿔 {chess.FILE_NAMES[file]}파일을 열려고"
    return None


def _sent(board: chess.Board, uci: str) -> str:
    """폰은 '보내'가 아니라 '밀어'."""
    text = sent(board, uci)
    pawn = board.piece_type_at(chess.Move.from_uci(uci).from_square) == chess.PAWN
    return text.removesuffix("보내") + "밀어" if pawn and text.endswith("보내") else text


def _plain(board: chess.Board, uci: str) -> str:
    move = chess.Move.from_uci(uci)
    prey = board.piece_type_at(move.to_square)
    if prey not in (None, chess.PAWN) and abs(_value(board, move.to_square) - _value(board, move.from_square)) <= 50:
        return f"{sent(board, uci)} 없애요"
    return _sent(board, uci) + "요" if _sent(board, uci).endswith("밀어") else acts(board, uci)


def _act(board: chess.Board, uci: str, goal: str | None) -> str:
    return f"{_sent(board, uci)} {goal} 해요" if goal else _plain(board, uci)


def _told(board: chess.Board, line: tuple[str, ...], goal: str | None, late: bool = False) -> str:
    good = because(board, line, goal, late) if goal else None
    return f"{_act(board, line[0], goal)}. {good}" if good else _act(board, line[0], goal)


def _step(board: chess.Board, line: tuple[str, ...], weak: Weakness | None, late: bool = False) -> tuple[str, bool]:
    """수 하나를 까닭과 함께, 그래서 왜 좋은지까지. 둘째 값은 까닭을 댔는가."""
    goal = _purpose(board, line, weak)
    text = _told(board, line, goal, late)
    then = board.copy(stack=False)
    then.push_uci(line[0])
    why = refuted(then, chess.Move.from_uci(line[0]).to_square)
    return f"{text}. {side_name(then.turn)}이 {why[0]}" if why else text, not _faint(goal) or why is not None


def _called(w: Weakness) -> str:
    """이름을 아는 약점은 이름으로 부른다."""
    what = "지켜 줄 폰이 없어요" if w.kind is Kind.LOOSE else f"{w.kind.value}이에요"
    return f"겹쳐 있고 {what}" if w.doubled else what


def _describe(board: chess.Board, w: Weakness) -> str:
    owner = side_name(w.side)
    if w.kind is Kind.CENTER:
        rights = board.has_castling_rights(w.side)
        return f"{owner} 킹이 아직 {chess.square_name(w.square)}에 있어요. 안전해지려면 캐슬링에 한 수를 더 써야 해요" if rights else f"{owner} 킹이 가운데 남았고 이제 캐슬링도 못 해요"
    if w.kind is Kind.OPEN:
        files = ", ".join(f"{chess.FILE_NAMES[f]}파일" for f in w.files)
        return f"{owner}의 {piece(board, w.square)} 앞은 {files}에 막아 줄 폰이 없어서 열려 있어요"
    name = piece(board, w.square)
    text = f"{owner}의 {josa(name, '은/는')} {_called(w)}"
    if w.hole is not None:
        text += f". 그래서 그 앞의 {josa(chess.square_name(w.hole), '이/가')} 약한 칸이 돼요"
    guards = [s for s in board.attackers(w.side, w.square) if board.piece_type_at(s) != chess.PAWN]
    if not guards:
        text += ". 지금은 지키는 기물도 없어요"
    return text


@dataclass(frozen=True)
class Goal:
    """약점이 없는 판에서 좋은 수순이 이루는 것."""

    head: str
    text: str | None


def _goal(scene: Scene, p: Params) -> Goal | None:
    """수순에서 나은 쪽이 파일을 열거나, 지키는 기물이 없는 폰을 잡는가."""
    good, bad = side_name(scene.good), side_name(not scene.good)
    board, line = scene.board.copy(stack=False), scene.lines[0].pv
    for n, uci in enumerate(line[: int(p["ahead"])]):
        move = chess.Move.from_uci(uci)
        if board.turn == scene.good:
            if (way := opens(board, line[n:])) is not None:
                return Goal(f"{good}이 {way.split(' 맞바꿔 ')[1].removesuffix('을 열려고').removesuffix('를 열려고')}을 열어 공격하기 좋은 판이에요", None)
            same = scene.board.piece_at(move.to_square) == board.piece_at(move.to_square)
            if board.piece_type_at(move.to_square) == chess.PAWN and same and best_exchange(board, move.to_square) >= 80:
                name = piece(board, move.to_square)
                guards = scene.board.attackers(not scene.good, move.to_square)
                bare = f"{bad}의 {josa(name, '은/는')} 지키는 기물이 없어요" if not guards else None
                return Goal(f"{good}이 {bad}의 {josa(name, '을/를')} 노리기 좋은 판이에요", bare)
        board.push(move)
    return None


def _head(scene: Scene, weak: Weakness | None, backing: Fact | None, urgent: bool) -> str:
    good, bad = side_name(scene.good), side_name(not scene.good)
    if weak is None:
        if backing is not None and backing.about is About.TIED and backing.prey is not None:
            return f"{good}이 {bad}의 {josa(piece(scene.board, backing.prey), '을/를')} 압박하는 판이에요"
        if backing is not None and backing.about is About.POST:
            return f"{good}이 전초기지를 차지한 판이에요"
        if cramped(scene.board, scene.good):
            return f"{good}의 기물이 더 편하게 움직이는 판이에요"
        return f"{good}이 조금 더 편한 판이에요"
    if weak.kind is Kind.CENTER:
        if scene.board.has_castling_rights(weak.side):
            return f"{bad}이 캐슬링하기 전에 {good}이 서둘러야 하는 판이에요"
        return f"{good}이 가운데 남은 {bad} 킹을 공격하기 좋은 판이에요"
    if weak.kind is Kind.OPEN:
        return f"{good}이 {bad} 킹을 공격하기 좋은 판이에요"
    now = "서둘러 " if urgent else ""
    return f"{good}이 {bad}의 약한 {josa(piece(scene.board, weak.square), '을/를')} {now}공략하기 좋은 판이에요"


def _attack(scene: Scene, found: list[Weighed], p: Params) -> tuple[Part, int] | None:
    """나은 쪽이 둘 수 둘까지. 약점을 노리는 수는 꼭 넣는다. 둘째 값은 말한 데까지의 수순 길이다."""
    board, line = scene.board.copy(stack=False), scene.lines[0].pv
    told: list[tuple[int, str, bool, bool]] = []
    weak = next((w for w in found if w.aimed is not None), None)
    late = any(w.weak.kind is Kind.CENTER for w in found)
    for n, uci in enumerate(line[: int(p["ahead"])]):
        if board.turn == scene.good and not (told and told[-1][0] > n):
            route = _route(board, line[n:]) if weak is None or weak.aimed != n else None
            text, known = (f"{route}요", True) if route else _step(board, line[n:], next((w.weak for w in found if aims(board, uci, w.weak)), None), late)
            if route:
                then = board.copy(stack=False)
                for played in line[n : n + 2]:
                    then.push_uci(played)
                goal = _purpose(then, line[n + 2 :], weak.weak if weak else None)
                known = not _faint(goal)
                if goal:
                    good = because(then, line[n + 2 :], goal, late)
                    text = f"{route} {goal} 해요" + (f". {good}" if good else "")
            move = chess.Move.from_uci(uci)
            file = chess.SquareSet(chess.BB_FILES[chess.square_file(move.to_square)])
            mine = chess.Piece(chess.PAWN, scene.good)
            if board.piece_type_at(move.from_square) in (chess.ROOK, chess.QUEEN) and any(scene.board.piece_at(s) == mine for s in file) and not any(board.piece_at(s) == mine for s in file):
                route, known = None, True
                text = f"{sent(board, uci)} 새로 열린 {chess.FILE_NAMES[chess.square_file(move.to_square)]}파일로 들어가려고 해요"
            last = n + 3 if route else n + 1
            hit = weak is not None and weak.aimed is not None and n <= weak.aimed < last
            told.append((last, text, known, hit))
        board.push_uci(uci)
    if not told:
        return None
    best = [t for t in told if t[3]][:1]
    best += [t for t in told if t[2] and t not in best][: 2 - len(best)]
    best = sorted(best or told[:1])
    said: list[str] = []
    for _, one, _, _ in best:  # 같은 까닭은 한 번만 말한다
        said.append(". ".join(x for x in one.split(". ") if "캐슬링할 한 수를" not in x or not any("캐슬링할 한 수를" in y for y in said)))
    text = ". 이어서 ".join(said)
    if any(w.weak.kind in PAWNS and not any(scene.board.attackers(w.weak.side, w.weak.square)) for w in found):
        text = text.replace("지키는 기물이 없어서 그대로 두면 잡을 수 있어요", "그대로 두면 그 폰을 잡을 수 있어요")
    return Part(f"{side_name(scene.good)}의 공략", text, line[: best[-1][0]]), best[0][0]


def _answer(scene: Scene, start: int, p: Params) -> Part | None:
    """나쁜 쪽의 대응. 수순에서 되잡기가 아닌, 까닭을 말할 수 있는 첫 수."""
    board, line = scene.board.copy(stack=False), scene.lines[0].pv
    mine = weaknesses(scene.board, scene.good)
    last: chess.Move | None = None
    for n, uci in enumerate(line[: int(p["ahead"])]):
        move = chess.Move.from_uci(uci)
        back = last is not None and board.is_capture(move) and move.to_square == last.to_square
        if board.turn != scene.good and n >= start and not back:
            weak = next((w for w in mine if w.kind in PAWNS and aims(board, uci, w)), None)
            goal = _purpose(board, line[n:], weak)
            if not _faint(goal) or board.is_capture(move):
                goal = None if _faint(goal) else goal
                text = _told(board, line[n:], goal)
                if weak is not None and goal and "약한" in goal:
                    text += f". 이 폰은 {_called(weak)}"
                return Part(f"{side_name(not scene.good)}의 대응", text, line[: n + 1])
        last = move
        board.push(move)
    return None


def _haste(scene: Scene, p: Params) -> Part | None:
    good, bad = side_name(scene.good), side_name(not scene.good)
    test = next((t for t in scene.tests if t.change is Change.MOVE), None)
    if test is None or test.share * scene.edge > p["hangs"]:
        return None  # 기물이 걸린 판에서는 쉬면 나빠지는 것이 당연하다
    if test.share < p["calm"]:
        return Part("서두를 쪽", f"{good}은 서두르지 않아도 돼요. 한 수를 쉬어도 우세가 남아요")
    if test.share < p["hurry"]:
        return None
    falls = "오히려 나빠져요" if test.share >= 1.3 else "우세가 거의 사라져요" if test.share >= 0.8 else "우세가 크게 줄어요"
    idle = settled(scene.board, scene.good, scene.lines[0].pv)
    if idle is None or not test.line:
        return Part("서두를 쪽", f"{good}이에요. 한 수 늦으면 {falls}")
    line, uci = scene.lines[0].pv, test.line[0]
    if scene.board.turn == scene.good and len(line) > 1 and line[1] == uci:  # 지금도 둘 수 있는 수다. 먼저 두면 왜 다른지를 말한다
        first, then = chess.Move.from_uci(line[0]), scene.board.copy(stack=False)
        for n, step in enumerate(line[: int(p["ahead"])]):
            then.push_uci(step)
            why = refuted(then, chess.Move.from_uci(step).to_square) if n >= 2 and n % 2 == 0 else None
            if why is not None and why[1] == first.to_square:
                spot = chess.square_name(first.to_square)
                return Part("서두를 쪽", f"{good}이에요. {josa(piece(scene.board, first.from_square), '이/가')} {spot}에 먼저 가 있어야 {good}의 반격이 통해요. 한 수 늦어서 {bad}이 먼저 {_plain(idle, uci).removesuffix('요')} 버리면 {falls}")
    if idle.is_capture(chess.Move.from_uci(uci)) and exchange_gain(idle, chess.Move.from_uci(uci)) >= 250:
        return None
    goal = _purpose(idle, test.line, None)
    goal = None if _faint(goal) else goal
    if goal is None and not idle.is_capture(chess.Move.from_uci(uci)):
        return Part("서두를 쪽", f"{good}이에요. 한 수 늦으면 {falls}")
    return Part("서두를 쪽", f"{good}이에요. 한 수 늦으면 {bad}이 {_act(idle, uci, goal)}. 그러면 {good}은 {falls}")


async def frame(engine: StockfishEngine, scene: Scene, p: Params) -> list[Part]:
    weighed = [w for w in await weigh(engine, scene, p) if matters(w, p)]
    main = weighed[0] if weighed else None
    seen = [f for f in facts(scene.board, scene.good) if f.weight >= p["worth"]]
    haste = _haste(scene, p)
    attack = _attack(scene, weighed, p)
    backing = seen[0] if seen else None
    if main is None and backing is None and attack is None:
        return []
    goal = _goal(scene, p) if main is None else None
    parts = [Part("한마디로", goal.head if goal else _head(scene, main.weak if main else None, backing, haste is not None and "한 수 늦" in haste.text))]
    if main is not None:
        text = _describe(scene.board, main.weak)
        near = next((f for f in seen if main.weak.square in f.squares and f.about is not About.HELD), None)
        text = f"{text}. {near.text}" if near else text
        if more := [w.weak for w in weighed[1:] if w.weak.kind in PAWNS][:1]:
            text += f". {piece(scene.board, more[0].square)}도 {_called(more[0])}"
        parts.append(Part("약점", text))
    elif goal is not None and goal.text:
        parts.append(Part("약점", goal.text))
    elif backing is not None:
        parts.append(Part("좋은 까닭", backing.text))
    if attack is not None:
        parts.append(attack[0])
        answer = _answer(scene, attack[1], p)
        if answer is not None:
            parts.append(answer)
    if haste is not None:
        parts.append(haste)
    return parts


def spoken(parts: list[Part]) -> Outlook:
    return Outlook(text=". ".join(part.text for part in parts) + "." if parts else "", line=max((part.line for part in parts), key=len, default=()))


__all__ = ["Part", "Weighed", "aims", "best_exchange", "frame", "matters", "rank_of", "refuted", "spoken", "weigh"]
