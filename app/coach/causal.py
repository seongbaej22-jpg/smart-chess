"""검증된 근거를 '결론 → 제약 → 돌파 위협 → 도피 차단' 3~4개의 Beat로 말한다.

EvidenceItem.consequence에 계산된 값만 쓴다. 값이 없는 칸은 건너뛰고 지어내지 않는다.

1. 진단: 기물을 견준 형세와, 어디에 누구의 화력이 겹쳤는지
2. 제약: 그래서 상대가 무엇을 못 하는지, 전력 차이가 얼마나 나는지
3. 돌파: 한 수 뒤에 어디가 몇 대 몇으로 뚫리고 무엇이 드러나는지
4. 도피 차단: 캐슬링으로 피해도 왜 안 되는지
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import chess

from app.analyzer.consequence import BreachForecast, BreachTrigger, PathKind, PowerGap
from app.analyzer.evidence import (
    PAWN_WEAKNESSES,
    ConceptCategory,
    ConceptId,
    EvidenceItem,
    PositionDiagnosis,
    material_lead,
)
from app.analyzer.fact_extractor import PIECE_VALUES
from app.analyzer.position_factors import FactorKind, king_escapes
from app.analyzer.pressure import (
    OFFICERS,
    CastlingSide,
    attackers_of,
    fire_on,
    king_zone,
    winnable,
    xray_attackers,
)
from app.analyzer.proof import LedRole, led_groups
from app.analyzer.severity import Severity
from app.coach.concept_cards import CARDS
from app.coach.korean import KIND_KO, SIDE_KO, fit, fits_beat, josa, kind_of, other
from app.coach.pressure_lines import (
    count_line,
    headline,
    name,
    one_move_away,
    slow_defender_line,
    spot,
    strain,
    tie_line,
    what_remains,
)
from app.coach.schemas import BeatRole, BeatTag, CausalBeat, LayeredHighlight
from app.core.schemas import Beat, Highlight, HighlightTone, Side, Square

MIN_BEATS, MAX_BEATS = 3, 4
_WINGS = {CastlingSide.SHORT: "킹사이드", CastlingSide.LONG: "퀸사이드"}
_WEAK_NAMES = {
    FactorKind.ISOLATED_PAWN: "고립된 ",
    FactorKind.DOUBLED_PAWN: "겹친 ",
    FactorKind.BACKWARD_PAWN: "뒤처진 ",
    FactorKind.KING_ATTACK: "킹 옆 ",
    FactorKind.KING_CENTER: "킹 옆 ",
    FactorKind.PAWN_SHIELD: "킹 앞 ",
}
_Said = tuple[BeatRole, str, Highlight | None]


def causal_story(
    found: PositionDiagnosis, standing: str, *, losing: bool = False
) -> tuple[tuple[Beat, ...], int]:
    """왜 유리하고 불리한지를 3~4개의 Beat로 말한다. 말한 근거의 수도 돌려준다.

    standing은 유불리만 말하는 문장이다. 한 문장에 형세와 압박을 함께 담지 못할 때 쓴다.
    """
    top, board = found.evidence[0], chess.Board(found.fen)
    lights = lights_of(top)
    opener = _opener(found, board, top, losing)
    said: list[_Said] = []
    if opener is None:
        said.append((BeatRole.DIAGNOSIS, _with_material(found, board, standing), lights))
        said.append((BeatRole.PRESSURE, _pressure_line(board, top), lights))
    else:
        said.append((BeatRole.DIAGNOSIS, opener, lights))
    said += _so_what(board, top)
    if top.factor.kind is FactorKind.MATERIAL and (holds := _lead_holds(found, board)) is not None:
        said.append((BeatRole.BREACH, holds, lights))
    if len(said) > MAX_BEATS and top.consequence.active_power_gap is None:
        # 자리가 모자라면 묶인 수비를 세는 말보다 돌파와 도피 차단을 남긴다
        said = [line for line in said if line[0] is not BeatRole.CONSTRAINT]
    beats = unique_beats(_tagged(top, said))
    told = 1
    if len(beats) < MAX_BEATS and (len(beats) < MIN_BEATS or _is_grave(found)):
        for item in found.evidence[1:]:
            told += 1
            if item.concept_id is ConceptId.MATERIAL:
                continue  # 기물 차이는 첫 문장에서 말했다
            beats += _tagged(item, [(BeatRole.PRESSURE, _pressure_line(board, item), lights_of(item))])
            break
    if len(beats) < MIN_BEATS:
        taken = {beat.tag.role for beat in beats if isinstance(beat, CausalBeat)}
        free = (r for r in (BeatRole.PRESSURE, BeatRole.CONSTRAINT, BeatRole.BREACH) if r not in taken)
        more = zip(free, _spare(board, top)[: MIN_BEATS - len(beats)], strict=False)
        beats += _tagged(top, [(role, text, lights) for role, text in more])
    return tuple(unique_beats(beats)[:MAX_BEATS]), told


def reason_beats(found: PositionDiagnosis, item: EvidenceItem) -> tuple[Beat, ...]:
    """'다른 이유는?'에 답하는 근거 하나. 누가 무엇을 겨누는지와, 그래서 무엇을 못 하는지."""
    board = chess.Board(found.fen)
    pressure = (BeatRole.PRESSURE, _pressure_line(board, item), lights_of(item))
    beats = unique_beats(_tagged(item, [pressure, *_so_what(board, item)]))
    return tuple(beats[: MIN_BEATS])


def unique_beats(beats: Iterable[Beat]) -> list[Beat]:
    """같은 (개념, 타깃 칸, 역할)이거나 문장이 같은 Beat를 하나만 남긴다. 기물을 옮기는 Beat는 그대로 둔다."""
    kept: list[Beat] = []
    tags: set[BeatTag] = set()
    texts: set[str] = set()
    for beat in beats:
        tag = beat.tag if isinstance(beat, CausalBeat) else None
        if beat.board_action is None and (beat.speak in texts or tag in tags):
            continue
        if tag is not None:
            tags.add(tag)
        texts.add(beat.speak)
        kept.append(beat)
    return kept


def _tagged(item: EvidenceItem, said: Iterable[_Said]) -> list[Beat]:
    target = next(iter(item.target_pressure.target_squares), None)
    return [
        CausalBeat(
            speak=text,
            highlight=lights,
            tag=BeatTag(concept_id=item.concept_id, target_square=target, role=role),
        )
        for role, text, lights in said
    ]


def _is_grave(found: PositionDiagnosis) -> bool:
    return found.severity is Severity.WINNING


# --- 1. 진단 -------------------------------------------------------------------


def _opener(
    found: PositionDiagnosis, board: chess.Board, item: EvidenceItem, losing: bool
) -> str | None:
    """'기물은 같은데 e4·e8 룩이 e3에 겹쳐 흑이 크게 앞서요.' 길이가 맞지 않으면 None."""
    if found.leader is None or found.white_mate_in is not None:
        return None
    if losing and item.factor.kind is not FactorKind.MATERIAL and not _same_army(board):
        return None  # '기물도 많고 … 백이 밀려요'처럼 누구의 기물 이야기인지 헷갈리는 문장이 된다
    verdict = _verdict(found.leader, found.severity, losing)
    if item.factor.kind is FactorKind.MATERIAL:
        lines = [_surplus(item, losing) + " " + verdict]
    elif item.category is ConceptCategory.TACTICAL or not item.is_aimed:
        return None
    else:
        clauses = _clauses(board, item)
        prefix = _balance_words(board, found.leader, joined=True)
        lines = [f"{prefix} {clause} {verdict}" for clause in clauses]
        lines += [f"{clause} {verdict}" for clause in clauses] if _same_army(board) else []
    return next((line for line in lines if fits_beat(line)), None)


def _pressure_line(board: chess.Board, item: EvidenceItem) -> str:
    """어디를 누가 겨누는지. 급소의 요약문은 한 수 뒤의 돌파까지 말하므로, 겨누는 모습만 따로 말한다."""
    line = headline(board, item.factor, item.target_pressure)
    if item.factor.kind is not FactorKind.PRESSURE_POINT or item.consequence.breach_forecast is None:
        return line
    target, by = item.target_pressure.target_squares[0], item.favors is Side.WHITE
    hunters = [
        s
        for s in fire_on(board, chess.parse_square(target), by)
        if board.piece_type_at(s) != chess.KING
    ]
    if not hunters:
        return line
    who, goal = josa(crew(board, hunters), "이/가"), josa(spot(board, target), "을/를")
    side = SIDE_KO[other(item.favors)]
    if len(hunters) > 1:  # 앞의 기물 뒤에 겹쳐 선 기물도 들어 있다
        there = f"{spot(board, target)}에"
        return fit(f"{who} {side} {there} 겹쳐 있어요.", f"{who} {there} 겹쳐요.")
    return fit(f"{who} {side} {goal} 겨누고 있어요.", f"{who} {goal} 겨눠요.")


def _verdict(leader: Side, severity: Severity, losing: bool) -> str:
    side = SIDE_KO[other(leader) if losing else leader]
    state = {
        Severity.SLIGHT: "조금 불리해요" if losing else "조금 더 편해요",
        Severity.CLEAR: "확실히 불리해요" if losing else "확실히 유리해요",
        Severity.WINNING: "크게 밀려요" if losing else "크게 앞서요",
    }[severity]
    return f"{side}이 {state}."


def _clauses(board: chess.Board, item: EvidenceItem) -> list[str]:
    """어디에 누가 겹쳤는지. 긴 말부터 적는다."""
    by, target = item.favors is Side.WHITE, item.target_pressure.target_squares[0]
    fire = [
        s
        for s in fire_on(board, chess.parse_square(target), by)
        if board.piece_type_at(s) != chess.KING
    ]
    if not fire or board.color_at(chess.parse_square(target)) == by:
        return []
    weak = _WEAK_NAMES.get(item.factor.kind, "")
    who = crew(board, fire)
    goals = [f"{weak}{spot(board, target)}", f"{weak}{target}", target]
    if len(fire) == 1:
        return [f"{josa(who, '이/가')} {josa(goal, '을/를')} 겨눠" for goal in dict.fromkeys(goals)]
    return [f"{josa(who, '이/가')} {goal}에 겹쳐" for goal in dict.fromkeys(goals)]


def _same_army(board: chess.Board) -> bool:
    """기물 수가 똑같으면 기물 이야기를 빼도 뜻이 바뀌지 않는다."""
    return all(
        len(board.pieces(kind, chess.WHITE)) == len(board.pieces(kind, chess.BLACK))
        for kind in chess.PIECE_TYPES
    )


def _balance_words(board: chess.Board, leader: Side, *, joined: bool) -> str:
    lead = material_lead(board, leader)
    if _same_army(board):
        return "기물은 같은데" if joined else "기물은 같지만"
    if lead == 0:
        return "기물 점수는 같은데" if joined else "기물 점수는 같지만"
    return f"{_what_differs(board, '도')} 많고" if lead > 0 else f"{_what_differs(board, '은')} 적어도"


def _what_differs(board: chess.Board, particle: str) -> str:
    """폰만 다르면 '폰도 하나'처럼 몇 개인지까지, 아니면 '기물도'."""
    gaps = {
        kind: len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK))
        for kind in chess.PIECE_TYPES
    }
    pawns = abs(gaps.pop(chess.PAWN))
    if any(gaps.values()):
        return f"기물{particle}"
    return f"폰{particle} {'하나' if pawns == 1 else f'{pawns}개'}"


def _with_material(found: PositionDiagnosis, board: chess.Board, standing: str) -> str:
    """'지금은 흑이 …'를 '기물은 같지만 흑이 …'로. 기물 차이나 전술이 까닭이면 그대로 둔다."""
    if found.leader is None or found.white_mate_in is not None:
        return standing
    if found.evidence[0].factor.kind is FactorKind.MATERIAL or not standing.startswith("지금은 "):
        return standing
    losing = standing.startswith(f"지금은 {SIDE_KO[other(found.leader)]}")
    lead = material_lead(board, found.leader) * (-1 if losing else 1)
    verdict = standing.removeprefix("지금은 ")
    if _same_army(board) or not lead:
        text = f"{_balance_words(board, found.leader, joined=False)} {verdict}"
    else:
        who, state = verdict.split(" ", 1)
        agrees = (lead < 0) == losing  # 기물 차이와 형세가 같은 쪽을 가리키는가
        words = {True: ("많고", "적고"), False: ("많아도", "적어도")}[agrees][lead < 0]
        what = _what_differs(board, "도" if agrees else "은")
        text = f"{who.removesuffix('이')}은 {what} {words} {state}" if agrees else f"{what} {words} {verdict}"
    return text if fits_beat(text) else standing


def _lead_holds(found: PositionDiagnosis, board: chess.Board) -> str | None:
    """기물 차이가 곧 되돌려질 것이 아니라는 확인. 서로 최선을 다한 점수가 기물 차이보다 작지 않을 때만 말한다."""
    if found.leader is None or found.white_mate_in is not None:
        return None
    if abs(found.white_cp) < material_lead(board, found.leader):
        return None
    return f"{SIDE_KO[other(found.leader)]}이 가장 좋은 수를 둬도 이 차이는 줄지 않아요."


def _surplus(item: EvidenceItem, losing: bool) -> str:
    factor, kinds = item.factor, list(dict.fromkeys(item.factor.surplus))
    if not factor.deficit and len(kinds) == 1:
        amount = "하나" if len(factor.surplus) == 1 else f"{len(factor.surplus)}개"
        what = f"{KIND_KO[kinds[0]]} {amount}"
    else:
        what = f"기물이 폰 {factor.amount // 100}개만큼"
        return f"{what} 모자란" if losing else f"{what} 많은"
    return f"{josa(what, '이/가')} 모자란" if losing else f"{josa(what, '을/를')} 더 가진"


# --- 2~4. 제약, 돌파, 도피 차단 --------------------------------------------------------


def _so_what(board: chess.Board, item: EvidenceItem) -> list[_Said]:
    return [*_constraint(board, item), *_breach(board, item), *_escape(board, item)]


def _constraint(board: chess.Board, item: EvidenceItem) -> list[_Said]:
    """그 압박 때문에 상대가 못 하는 일. 전력 차이, 막힌 캐슬링, 묶인 수비, 막힌 진입 순서로 본다."""
    found, lights = item.consequence, lights_of(item)
    if found.active_power_gap is not None:
        gap = found.active_power_gap
        glow = _glow(
            (LedRole.TARGET, gap.idle_rooks or gap.idle_minors), (LedRole.ATTACKER, gap.active_rooks)
        )
        return [(BeatRole.CONSTRAINT, power_line(gap), glow)]
    if item.factor.kind is FactorKind.MATERIAL:
        text = what_remains(item.factor)
        return [(BeatRole.CONSTRAINT, text, lights)] if text is not None and fits_beat(text) else []
    if not item.is_aimed or item.category is ConceptCategory.TACTICAL:
        return []
    text = strain(board, item.factor, item.target_pressure)
    if text is None and found.entry_denied is not None:
        text = entry_line(item)
    return [(BeatRole.CONSTRAINT, text, lights)] if text is not None else []


def power_line(gap: PowerGap) -> str:
    rival, side = SIDE_KO[other(gap.side)], SIDE_KO[gap.side]
    if gap.idle_minors:
        return f"그만큼 {side}이 싸움에 기물 {gap.gap}개를 더 쓰는 셈이에요."
    idle = f"{rival} {'·'.join(gap.idle_rooks)} 룩"
    count = "하나" if gap.gap == 1 else f"{gap.gap}개"
    return fit(
        f"{josa(idle, '이/가')} 놀고 있어 {side}이 룩 {count} 더 쓰는 셈이에요.",
        f"{josa(idle, '이/가')} 놀아서 {side}이 룩 {count} 더 써요.",
    )


def entry_line(item: EvidenceItem) -> str | None:
    found = item.consequence.entry_denied
    if found is None:
        return None
    text = f"{josa(name(found.runner), '이/가')} {josa(found.square, '으로/로')} 나오면 {name(found.guard)}에게 잡혀요."
    return text if fits_beat(text) else None


def _breach(board: chess.Board, item: EvidenceItem) -> list[_Said]:
    found, path = item.consequence.breach_forecast, item.consequence.material_or_promotion_path
    side = SIDE_KO[item.favors]
    if found is not None and item.category is ConceptCategory.POSITIONAL:
        text = breach_line(board, item, found)
        if text is not None:
            return [(BeatRole.BREACH, text, _breach_lights(item, found))]
    if path is None:
        return []
    text = None
    match path.kind:
        case PathKind.WINS if path.gain_cp >= 100:
            text = f"이어지는 수순이면 {side}이 폰 {path.gain_cp // 100}개 가치를 벌어요."
        case PathKind.PROMOTION if path.piece is not None:
            text = fit(f"{josa(name(path.piece), '은/는')} 이어지는 수순에서 승격까지 가요.")
        case PathKind.UNSTOPPABLE if path.piece is not None:
            text = f"상대 킹이 {josa(name(path.piece), '을/를')} 따라잡지 못해 퀸이 돼요."
        case PathKind.MATE if item.category is ConceptCategory.POSITIONAL:
            text = f"이어지는 수순으로 {side}이 체크메이트까지 가요."
    return [(BeatRole.BREACH, text, lights_of(item))] if text is not None else []


def breach_line(board: chess.Board, item: EvidenceItem, found: BreachForecast) -> str | None:
    """지금은 버티는 타깃이 한 수 뒤에 어떻게 뚫리는지."""
    target, goal = found.target, spot(board, found.target)
    by, square = item.favors is Side.WHITE, chess.parse_square(found.target)
    match found.trigger:
        case BreachTrigger.NOW if board.piece_at(square) is not None:
            taker = _cheapest(board, square, by)
            return fit(f"{josa(taker, '이/가')} 지금 {josa(goal, '을/를')} 잡기만 해도 이득이에요.")
        case BreachTrigger.NOW:
            guards = [
                s for s in fire_on(board, square, not by) if board.piece_type_at(s) != chess.KING
            ]
            hold = f"수비는 {len(guards)}개뿐이에요" if guards else "지키는 건 킹뿐이에요"
            return f"킹 옆 {target}에 {found.attackers}개가 겨누는데 {hold}."
        case BreachTrigger.LEAVES:
            assert found.guard is not None
            guard = josa(spot(board, found.guard), "이/가")
            return fit(f"{guard} 비키는 순간 {josa(goal, '을/를')} 잃게 돼요.")
    coming = next(m for m in item.target_pressure.one_ply if m.move == found.move)
    only = item.target_pressure.model_copy(
        update={"reinforcer_moves": (coming,), "remover_moves": ()}
    )
    if not (found.trigger is BreachTrigger.REINFORCE and found.flips and coming.wins):
        return one_move_away(board, only, goal)
    mover, landing = josa(spot(board, coming.move[:2]), "이/가"), josa(coming.move[2:4], "으로/로")
    ratio = f"{josa(target, '이/가')} {found.attackers_after}대{josa(str(found.defenders_after), '으로/로')}"
    step = f"{mover} {landing} 가면 {ratio} 뚫려"
    lines = [f"{step} {KIND_KO[ref.kind]}도 노출돼요." for ref in found.exposed[:1]]
    lines += [f"{step}요.", f"{landing} 하나 더 오면 {ratio} 뚫려요."]
    if board.piece_at(chess.parse_square(coming.move[2:4])) is not None:
        return one_move_away(board, only, goal)  # 잡으면서 들어가는 수다
    return next((line for line in lines if fits_beat(line)), one_move_away(board, only, goal))


def _escape(board: chess.Board, item: EvidenceItem) -> list[_Said]:
    found, lost = item.consequence.escape_denied, item.consequence.castling_lost
    if lost is not None:
        text = f"{SIDE_KO[lost]}은 캐슬링할 권리를 잃어 킹이 바로 숨지 못해요."
        return [(BeatRole.ESCAPE, text, lights_of(item))]
    if found is None:
        return []
    route = found.route
    glow = _glow(
        (LedRole.TARGET, (route.shield,)),
        (LedRole.ATTACKER, (*((route.remover[:2],) if route.remover else ()), *route.attackers)),
        (LedRole.DEFENDER, (route.guard,) if route.guard is not None else ()),
    )
    wing = _WINGS[route.wing]
    if route.remover is None:
        text = f"{josa(wing, '으로/로')} 캐슬링해도 {josa(spot(board, route.shield), '을/를')} 지키지 못해요."
        return [(BeatRole.ESCAPE, text, glow)]
    assert route.guard is not None
    hunter = josa(spot(board, route.remover[:2]), "이/가")
    guard, shield = josa(route.guard, "을/를"), josa(route.shield, "이/가")
    text = fit(
        f"{josa(wing, '으로/로')} 숨어도 {hunter} {guard} 잡으면 {shield} 뚫려요.",
        f"{josa(wing, '으로/로')} 숨어도 {guard} 잡히면 {shield} 뚫려요.",
    )
    return [(BeatRole.ESCAPE, text, glow)]


def _spare(board: chess.Board, item: EvidenceItem) -> list[str]:
    """세 문장이 안 될 때 덧붙일, 같은 근거의 다른 사실들. 센 값이나 확인한 수순만 말한다."""
    factor, proof = item.factor, item.target_pressure
    if factor.kind is FactorKind.MATERIAL:
        counts = CARDS[ConceptId.MATERIAL].layer1_measure.measured[0]
        points = {side: item.layer1_evidence.metrics[f"{side}_material"] for side in ("white", "black")}
        return [counts.format(**points)]
    if not item.is_aimed or item.category is ConceptCategory.TACTICAL:
        return []
    lines = [
        _stuck_line(board, item),
        tie_line(board, factor, proof),
        entry_line(item),
        count_line(board, proof, item.favors),
        _piling_line(board, item),
        slow_defender_line(board, proof, item.favors),
    ]
    return [line for line in lines if line is not None and fits_beat(line)]


def _stuck_line(board: chess.Board, item: EvidenceItem) -> str | None:
    """타깃이 킹 앞의 핀에 묶여 둘 수 있는 수가 하나도 없으면 그 모습."""
    target = chess.parse_square(item.target_pressure.target_squares[0])
    color, kind = board.color_at(target), board.piece_type_at(target)
    if color is None or color == (item.favors is Side.WHITE) or kind not in OFFICERS:
        return None
    king = board.king(color)
    if king is None or not board.is_pinned(color, target):
        return None
    if board.attacks(target) & board.pin(color, target) & ~board.occupied_co[color]:
        return None
    who = josa(spot(board, chess.square_name(target)), "은/는")
    return f"{who} {chess.square_name(king)} 킹 앞에 묶여 비킬 수 없어요."


def _piling_line(board: chess.Board, item: EvidenceItem) -> str | None:
    """시연할 수순이 끝났을 때 타깃을 겨누는 기물이 지금보다 많아지면 그 수."""
    plan, by = item.layer3_plan, item.favors is Side.WHITE
    if plan is None or not plan.plan_aligned:
        return None
    target = chess.parse_square(item.target_pressure.target_squares[0])
    after = chess.Board(plan.start_fen)
    for uci in plan.demo_moves_uci:
        after.push(chess.Move.from_uci(uci))
    now, then = (len(fire_on(view, target, by)) for view in (board, after))
    if then <= now or after.piece_at(target) != board.piece_at(target):
        return None
    return f"이어지는 수순이면 {spot(board, chess.square_name(target))} 공격이 {then}개로 늘어나요."


# --- 레이어 1: 근거를 센 값 -------------------------------------------------------------


def counted_beats(board: chess.Board, item: EvidenceItem) -> list[Beat]:
    """레이어 0에서 말한 원인이 어떤 수에서 나왔는지."""
    if item.factor.kind in (FactorKind.MATERIAL, FactorKind.CHECKMATE):
        lines = _army_counts(board) if item.factor.kind is FactorKind.MATERIAL else _king_counts(board, item)
        return [Beat(speak=text, highlight=lights_of(item)) for text in lines if fits_beat(text)]
    if not item.is_aimed or item.category is ConceptCategory.TACTICAL:
        return []
    found, lights = item.consequence, lights_of(item)
    target = chess.parse_square(item.target_pressure.target_squares[0])
    by = item.favors is Side.WHITE
    if board.color_at(target) == by:
        return []
    counted: list[tuple[str, Highlight | None]] = []
    hits, guards = len(fire_on(board, target, by)), len(fire_on(board, target, not by))
    if hits:
        goal, mark = spot(board, chess.square_name(target)), "도" if hits == guards else "는"
        counted.append((f"{josa(goal, '은/는')} 공격 {hits}개를 받고 수비{mark} {guards}개예요.", lights))
    if behind := xray_attackers(board, target, by):
        front = _in_front(board, target, behind[0], by)
        if front is not None:
            text = f"{spot(board, front)}이 잡으면 뒤의 {spot(board, chess.square_name(behind[0]))}이 이어서 닿아요."
            counted.append((_particles(text), lights))
    breach = found.breach_forecast
    if breach is not None and breach.trigger is BreachTrigger.REINFORCE and breach.move is not None:
        mover, to = spot(board, breach.move[:2]), breach.move[2:4]
        counted.append(
            (
                f"{josa(mover, '이/가')} {josa(to, '으로/로')} 가면 {josa(breach.target, '은/는')} "
                f"공격 {breach.attackers_after}개, 수비 {breach.defenders_after}개예요.",
                _breach_lights(item, breach),
            )
        )
    if breach is not None and breach.exposed:
        names = [name(ref) for ref in breach.exposed[:2]]
        who = names[0] if len(names) == 1 else f"{josa(names[0], '과/와')} {names[1]}"
        text = f"{josa(breach.target, '이/가')} 뚫리면 {josa(who, '이/가')} 바로 공격받아요."
        counted.append((text, _breach_lights(item, breach)))
    if found.active_power_gap is not None and found.active_power_gap.active_rooks:
        gap = found.active_power_gap
        mine, theirs = len(gap.active_rooks), len(gap.active_rooks) - gap.gap
        text = f"열린 줄로 적진까지 닿는 룩은 {SIDE_KO[gap.side]} {mine}개, {SIDE_KO[other(gap.side)]} {theirs}개예요."
        glow = _glow((LedRole.TARGET, gap.idle_rooks), (LedRole.ATTACKER, gap.active_rooks))
        counted.append((text, glow))
    return [Beat(speak=text, highlight=glow) for text, glow in counted if fits_beat(text)]


def _army_counts(board: chess.Board) -> list[str]:
    """수가 다른 기물을 비싼 것부터 센다."""
    lines = []
    for kind in sorted(chess.PIECE_TYPES, key=lambda k: -PIECE_VALUES[k]):
        white, black = (len(board.pieces(kind, color)) for color in (chess.WHITE, chess.BLACK))
        if white != black:
            lines.append(f"{josa(KIND_KO[kind_of(kind)], '은/는')} 백이 {white}개, 흑이 {black}개 남아 있어요.")
    return lines


def _king_counts(board: chess.Board, item: EvidenceItem) -> list[str]:
    """메이트를 당하는 킹이 지금 갈 수 있는 칸과, 그 둘레를 겨누는 기물."""
    color, side = item.side is Side.WHITE, SIDE_KO[item.side]
    lines = [f"지금 {side} 킹이 안전하게 갈 수 있는 칸은 {len(king_escapes(board, color))}개예요."]
    zone = king_zone(board, color)
    if zone is not None and zone.attackers:
        count = len(zone.attackers)
        lines.append(f"폰을 빼고 {SIDE_KO[item.favors]} 기물 {count}개가 {side} 킹과 둘레 칸을 겨눠요.")
    return lines


def _in_front(
    board: chess.Board, target: chess.Square, rear: chess.Square, by: chess.Color
) -> Square | None:
    """rear와 target 사이에서 rear 바로 앞에 선 자기편 기물."""
    between = chess.SquareSet.between(rear, target) & board.occupied_co[by]
    front = min(between, key=lambda s: chess.square_distance(s, rear), default=None)
    direct = front is not None and front in attackers_of(board, target, by)
    return chess.square_name(front) if front is not None and direct else None


def _particles(text: str) -> str:
    """'e4 룩이', '뒤의 e7 퀸이'처럼 받침 있는 기물 이름 뒤의 조사를 나이트에 맞게 고친다."""
    return text.replace("나이트이", "나이트가")


# --- LED와 이름 ------------------------------------------------------------------


def lights_of(item: EvidenceItem | None) -> Highlight | None:
    """근거의 LED 묶음을 한 Beat의 하이라이트로 바꾼다."""
    if item is None or not item.layer1_evidence.led_groups:
        return None
    evidence = item.layer1_evidence
    return LayeredHighlight(
        squares=evidence.squares, tone=HighlightTone.INFO, groups=evidence.led_groups
    )


def _glow(*lit: tuple[LedRole, Sequence[Square]]) -> Highlight | None:
    groups = led_groups(lit)
    squares = tuple(s for group in groups for s in group.squares)
    if not squares:
        return None
    return LayeredHighlight(squares=squares, tone=HighlightTone.INFO, groups=groups)


def _breach_lights(item: EvidenceItem, found: BreachForecast) -> Highlight | None:
    """뚫리는 타깃과 드러나는 기물은 빨강, 지금 겨누거나 합류할 기물은 주황, 합류할 칸은 초록."""
    proof = item.target_pressure
    move = found.move
    return _glow(
        (LedRole.TARGET, (found.target, *(ref.square for ref in found.exposed))),
        (LedRole.ATTACKER, (*((move[:2],) if move else ()), *(a.square for a in proof.attackers))),
        (LedRole.CONTROL, (move[2:4],) if move else ()),
        (LedRole.DEFENDER, tuple(d.square for d in proof.tied)),
    )


def crew(board: chess.Board, squares: Sequence[chess.Square]) -> str:
    """같은 종류면 'e4·e8 룩', 둘이면 'd6 비숍과 c7 퀸', 더 많으면 '흑 기물 3개'."""
    kinds = {board.piece_type_at(s) for s in squares}
    names = [chess.square_name(s) for s in squares]
    kind = board.piece_type_at(squares[0])
    assert kind is not None
    if len(kinds) == 1 and len(names) <= 3:
        return f"{'·'.join(names)} {KIND_KO[kind_of(kind)]}"
    if len(names) == 2:
        return f"{josa(spot(board, names[0]), '과/와')} {spot(board, names[1])}"
    return f"{'백' if board.color_at(squares[0]) else '흑'} 기물 {len(names)}개"


def _cheapest(board: chess.Board, square: chess.Square, by: chess.Color) -> str:
    def price(s: chess.Square) -> int:
        kind = board.piece_type_at(s)
        return 10_000 if kind == chess.KING else PIECE_VALUES[kind or chess.PAWN]

    return spot(board, chess.square_name(min(attackers_of(board, square, by), key=price)))
