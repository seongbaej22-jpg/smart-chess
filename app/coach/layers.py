"""형세 설명을 레이어별 Beat로 만든다.

- 레이어 0(진단): 유불리의 정도와 큰 근거 한두 개
- 레이어 1(측정): 판에서 센 수치. 근거가 된 칸을 LED 여러 색으로 켠다
- 레이어 2(가치): 일상 비유, 원리, 오해에 대한 답. 막는 기물이 있으면 지금 상태도 말한다
- 레이어 3(결과): Stockfish 수순을 판에서 움직여 보여 주고, 되돌리는 법을 알려 준다

각 레이어는 자기 레이어의 카드 필드와 EvidenceItem의 값만 쓴다. 문장 속 칸, 기물, 숫자는 모두
거기서 온다.
"""

from __future__ import annotations

import chess

from app.analyzer.evidence import (
    ConceptId,
    DemoMode,
    DiagnosisKind,
    EvidenceItem,
    Layer3Plan,
    PositionDiagnosis,
    compare,
)
from app.analyzer.position_factors import Factor, FactorKind, PieceNote, PieceTrait
from app.analyzer.severity import Severity, leader_of, severity_of
from app.coach.concept_cards import CARDS, ConceptCard
from app.coach.korean import KIND_KO, SIDE_KO, fit, josa, other
from app.coach.moves import as_event, move_beat, view_move
from app.coach.schemas import BeatRequest, Layer, LayeredHighlight
from app.core.schemas import Beat, Highlight, HighlightTone, PieceKind, PieceRef, Side

TOLD_AT_ONCE = 2  # 레이어 0에서 한 번에 말하는 근거의 수
CLOSING_LINE = "알겠어라고 하면 원래 자리로 되돌려 놓을게요."


def explain_layer(request: BeatRequest) -> tuple[Beat, ...]:
    if request.fen is None:
        raise ValueError("형세 설명에는 국면이 필요합니다")
    card = CARDS[request.concept] if request.concept is not None else None
    match request.layer:
        case Layer.DIAGNOSIS:
            return _diagnosis(request)
        case Layer.MEASURE:
            return _measure(request, card)
        case Layer.VALUE:
            return _value(request, card)
        case Layer.CONSEQUENCE:
            return _consequence(request, card)


# --- 레이어 0: 진단 -------------------------------------------------------------


def standing_line(white_cp: int, white_mate_in: int | None, *, losing: bool = False) -> str:
    """유불리의 정도를 한 문장으로 말한다. losing이면 불리한 쪽을 주어로 쓴다."""
    leader = leader_of(white_cp, white_mate_in)
    if leader is None:
        return "지금은 양쪽 형세가 비슷해요."
    if white_mate_in is not None:
        return f"{SIDE_KO[leader]}이 {abs(white_mate_in)}수 안에 체크메이트할 수 있어요."
    side = SIDE_KO[other(leader) if losing else leader]
    state = {
        Severity.SLIGHT: "조금 불리한" if losing else "조금 더 편한",
        Severity.CLEAR: "확실히 불리한" if losing else "확실히 유리한",
        Severity.WINNING: "크게 뒤져 있는" if losing else "크게 앞서 있는",
    }[severity_of(white_cp)]
    return f"지금은 {side}이 {state} 형세예요."


def _diagnosis(request: BeatRequest) -> tuple[Beat, ...]:
    found = request.diagnosis
    if found is None:
        raise ValueError("진단 자료가 필요합니다")
    if request.more:
        return _more(found, request.told)
    losing = "불리" in request.question and "유리" not in request.question
    beats = [Beat(speak=standing_line(found.white_cp, found.white_mate_in, losing=losing))]
    match found.kind:
        case DiagnosisKind.EQUAL:
            beats.append(Beat(speak="어느 한쪽이 앞선다고 볼 만한 차이는 없어요."))
        case DiagnosisKind.DYNAMIC_LINE_ONLY:
            beats.append(Beat(speak="눈에 띄는 약점보다 이어지는 수순이 까닭이에요."))
            if request.plan is not None:
                beats += _play_plan(request, request.plan, None)
        case DiagnosisKind.EVIDENCE:
            beats += [_headline_beat(item) for item in top_reasons(found)]
    return tuple(beats)


def top_reasons(found: PositionDiagnosis) -> tuple[EvidenceItem, ...]:
    """첫 근거와, 그에 견줄 만한 다음 근거. 훨씬 작은 근거는 물어볼 때까지 말하지 않는다."""
    first = found.evidence[:1]
    return first + tuple(
        item
        for item in found.evidence[1:TOLD_AT_ONCE]
        if item.priority_score * 5 >= first[0].priority_score
    )


def _more(found: PositionDiagnosis, told: int) -> tuple[Beat, ...]:
    if told < len(found.evidence):
        return (_headline_beat(found.evidence[told]),)
    beats = [Beat(speak="제가 찾은 뚜렷한 이유는 여기까지예요.")]
    if found.counters:
        beat = _headline_beat(found.counters[0])
        beats.append(beat.model_copy(update={"speak": fit(f"그래도 {beat.speak}", beat.speak)}))
    return tuple(beats)


def _headline_beat(item: EvidenceItem) -> Beat:
    return Beat(speak=headline(item.factor), highlight=_lights(item))


def headline(factor: Factor) -> str:
    """근거 하나를 요약한 한 문장."""
    side, rival = SIDE_KO[factor.side], SIDE_KO[other(factor.side)]
    piece = _name(factor.pieces[0]) if factor.pieces else ""
    match factor.kind:
        case FactorKind.MATERIAL:
            return _material(factor)
        case FactorKind.KING_FILE if factor.blockers:
            attacker = josa(_name(factor.others[0]), "이/가")
            return fit(
                f"{attacker} {side} 킹 쪽 줄에 있지만 아직 막혀 있어요.",
                f"{attacker} {side} 킹 쪽에 있지만 아직 막혔어요.",
            )
        case FactorKind.KING_FILE:
            attacker = josa(_name(factor.others[0]), "이/가")
            if factor.amount:
                return fit(f"{attacker} 열린 {factor.file}파일에서 {side} 킹을 겨눠요.")
            return fit(f"{attacker} {side} 킹 옆의 열린 {factor.file}파일에 있어요.")
        case FactorKind.KING_ATTACK:
            return f"{rival} 기물 {factor.amount}개가 {side} 킹 주변을 노리고 있어요."
        case FactorKind.KING_CENTER:
            return f"{side} 킹이 캐슬링하지 못하고 가운데 남아 있어요."
        case FactorKind.BACK_RANK:
            return f"{side} 킹이 첫 줄에 갇혀 있어서 위험해요."
        case FactorKind.PASSED_PAWN:
            return f"{side}의 {piece}은 막을 {rival} 폰이 없는 통과 폰이에요."
        case FactorKind.ISOLATED_PAWN:
            return f"{side}의 {piece}은 옆에 자기편 폰이 없는 고립 폰이에요."
        case FactorKind.DOUBLED_PAWN:
            return f"{side}은 {factor.file}파일에 폰이 겹쳐 있어요."
        case FactorKind.BACKWARD_PAWN:
            return f"{side}의 {piece}은 뒤처져서 약점이 됐어요."
        case FactorKind.OUTPOST:
            return fit(f"{side}의 {josa(piece, '은/는')} 전초기지에 자리 잡았어요.")
        case FactorKind.BAD_BISHOP:
            return f"{side}의 {josa(piece, '은/는')} 자기 폰들에 길이 막혔어요."
        case FactorKind.PASSIVE_PIECE:
            return f"{side}의 {josa(piece, '은/는')} 갈 만한 칸이 거의 없어요."
        case FactorKind.TRAPPED_PIECE:
            return f"{side}의 {josa(piece, '이/가')} 도망갈 곳 없이 갇혀 있어요."
        case FactorKind.HANGING_PIECE:
            return f"{side}의 {josa(piece, '을/를')} 지키는 기물이 하나도 없어요."
        case FactorKind.BISHOP_PAIR:
            return f"{side}만 비숍 두 개를 모두 가지고 있어요."
        case FactorKind.ROOK_FILE:
            return f"{side}의 {josa(piece, '이/가')} 열린 {factor.file}파일을 차지했어요."
        case FactorKind.ROOK_SEVENTH:
            return f"{side}의 {josa(piece, '이/가')} 상대 진영 깊숙이 들어갔어요."
        case FactorKind.PIN:
            pinned, behind = _name(factor.others[0]), KIND_KO[factor.others[1].kind]
            return fit(f"{josa(piece, '이/가')} {josa(pinned, '을/를')} {behind} 앞에 묶어 뒀어요.")
        case FactorKind.FORK:
            return fit(
                f"{josa(piece, '이/가')} 기물 {len(factor.others)}개를 함께 노리는 포크가 있어요.",
                f"{josa(piece, '으로/로')} 거는 포크가 있어요.",
            )
        case FactorKind.SKEWER:
            return fit(f"{josa(piece, '이/가')} 한 줄에 선 두 기물을 꿰뚫어요.")
        case FactorKind.DISCOVERED_ATTACK:
            return fit(f"{josa(piece, '의/의')} 길을 열며 공격하는 수가 있어요.")
        case FactorKind.DEVELOPMENT:
            return f"{side}은 아직 시작 칸에 있는 기물이 {len(factor.pieces)}개예요."
        case FactorKind.CENTER_SPACE:
            return f"{side}이 중앙에서 더 넓은 공간을 쓰고 있어요."
        case FactorKind.MOBILITY:
            return f"{side} 기물들이 {rival}보다 훨씬 활발하게 움직여요."
        case FactorKind.CHECKMATE:
            return f"{side} 킹이 체크메이트를 피할 수 없는 상태예요."
        case FactorKind.STRONG_PIECE:
            return fit(f"{side}의 {josa(piece, '이/가')} 유난히 크게 활약하고 있어요.")
        case FactorKind.WEAK_PIECE:
            return fit(f"{side}의 {josa(piece, '이/가')} 제 몫을 못 하고 있어요.")
        case FactorKind.TACTIC:
            pawns = factor.amount // 100
            return f"이어지는 수순에서 {side}이 폰 {pawns}개만큼 벌어요."


def _material(factor: Factor) -> str:
    side, kinds = SIDE_KO[factor.side], list(dict.fromkeys(factor.surplus))
    if not factor.deficit and len(kinds) == 1:
        count = len(factor.surplus)
        amount = "하나" if count == 1 else f"{count}개"
        return f"{side}이 {josa(KIND_KO[kinds[0]], '을/를')} {amount} 더 가지고 있어요."
    return f"기물 가치로는 {side}이 폰 {factor.amount // 100}개만큼 앞서 있어요."


# --- 레이어 1: 측정 -------------------------------------------------------------


def _measure(request: BeatRequest, card: ConceptCard | None) -> tuple[Beat, ...]:
    item, board = request.evidence, chess.Board(request.fen or "")
    if card is None:
        return _balance(board)
    criterion = Beat(speak=card.layer1_measure.criterion, highlight=_lights(item))
    if item is None:
        return (criterion, *_nothing_here(card, board))
    slots = _slots(item)
    texts = card.layer1_measure.measured_by.get(item.factor.kind, card.layer1_measure.measured)
    beats = [criterion]
    beats += [
        Beat(speak=text, highlight=_lights(item)) for t in texts if (text := fill(t, slots))
    ]
    if item.factor.note is not None:
        beats.append(Beat(speak=_note(item.factor.pieces[0], item.factor.note), highlight=_lights(item)))
    if item.concept_id is ConceptId.BLOCKED_OPEN_FILE:
        beats.append(_guarded(item))
    return tuple(beats)


def _nothing_here(card: ConceptCard, board: chess.Board) -> list[Beat]:
    """근거로 볼 만한 모습이 판에 없을 때. 셀 수 있으면 수치를 그대로 말한다."""
    numbers = _numbers(compare(board, card.id))
    beats = [
        Beat(speak=text) for t in card.layer1_measure.measured if (text := fill(t, numbers))
    ]
    if beats:
        return [*beats, Beat(speak="그래서 형세를 가를 만한 차이는 아니에요.")]
    name = josa(card.name_ko, "이/가")
    return [
        Beat(
            speak=fit(
                f"지금 판에는 {name} 보이지 않아요.", f"지금 판에는 눈에 띄는 {name} 보이지 않아요."
            )
        )
    ]


def _balance(board: chess.Board) -> tuple[Beat, ...]:
    """비슷한 형세의 근거. 억지로 약점을 찾지 않고 양쪽을 견준 수치만 말한다."""
    beats = []
    for concept in (ConceptId.MATERIAL, ConceptId.CENTRAL_SPACE):
        text = fill(CARDS[concept].layer1_measure.measured[0], _numbers(compare(board, concept)))
        if text:
            beats.append(Beat(speak=text))
    return (*beats, Beat(speak="엔진 점수도 폰 반 개보다 작은 차이로 나와요."))


class _Word(str):
    """틀에서 '{piece:이/가}'처럼 쓰면 받침에 맞는 조사를 붙인다."""

    def __format__(self, pair: str) -> str:
        return josa(str(self), pair) if pair else str(self)


def fill(template: str, slots: dict[str, _Word | int]) -> str | None:
    """빈칸을 채운다. 지금 판에 없는 값이 필요하면 그 문장은 쓰지 않는다."""
    try:
        return template.format_map(slots)
    except KeyError:
        return None


def _numbers(metrics: dict[str, int]) -> dict[str, _Word | int]:
    """'white_…', 'black_…'으로 짝지은 첫 지표."""
    slots: dict[str, _Word | int] = {}
    for side in ("white", "black"):
        if (value := next((v for k, v in metrics.items() if k.startswith(side)), None)) is not None:
            slots[side] = value
    return slots


def _slots(item: EvidenceItem) -> dict[str, _Word | int]:
    factor, metrics = item.factor, item.layer1_evidence.metrics
    slots = _numbers(metrics)
    mine, theirs = item.side.value, other(item.side).value
    if mine in slots:
        slots["own"] = slots[mine]
    if theirs in slots:
        slots["theirs"] = slots[theirs]
    words = {
        "side": SIDE_KO[item.side],
        "rival": SIDE_KO[other(item.side)],
        "gainer": SIDE_KO[item.favors],
        "king": f"{SIDE_KO[item.side]} 킹",
        "file": factor.file,
        "key": factor.key_square,
    }
    named = {
        "piece": factor.pieces[:1],
        "opener": factor.pieces[1:2],
        "target": factor.others[:1],
        "behind": factor.others[1:2],
        "blocker": factor.blockers[:1],
        "officer": factor.others[:1] if factor.kind is FactorKind.KING_FILE else factor.pieces[:1],
    }
    slots |= {key: _Word(word) for key, word in words.items() if word is not None}
    slots |= {key: _Word(_name(refs[0])) for key, refs in named.items() if refs}
    if factor.pieces:
        slots["kind"] = _Word(KIND_KO[factor.pieces[0].kind])
    direct = {
        "escape_squares": "escapes",
        "king_escape_squares": "king_escapes",
        "mate_in": "mate_in",
        "squares_to_promotion": "to_go",
        "pawn_supporters": "supporters",
        "same_color_pawns": "pawns",
        "pawns_on_rank": "rank_pawns",
        "targets": "targets",
        "pawn_attackers": "attackers",
        "pawn_defenders": "defenders",
        "piece_attackers": "attackers",
        "piece_defenders": "defenders",
        f"{mine}_king_attackers": "attackers",
    }
    return slots | {slot: metrics[key] for key, slot in direct.items() if key in metrics}


def _note(piece: PieceRef, note: PieceNote) -> str:
    """기물이 활약하거나 부진한 까닭."""
    subject = f"그 {josa(KIND_KO[piece.kind], '은/는')}"
    match note.trait:
        case PieceTrait.PINS:
            pinned, behind = note.refs
            return fit(
                f"{subject} {josa(_name(pinned), '을/를')} {KIND_KO[behind.kind]} 앞에 묶어 뒀어요."
            )
        case PieceTrait.AIMS_AT_KING:
            king = SIDE_KO[note.refs[0].side]
            return f"{subject} {king} 킹 바로 옆의 {note.squares[0]} 칸을 노려요."
        case PieceTrait.OPEN_LINE:
            return f"{subject} 자기 폰이 없는 {piece.square[0]}파일에 서 있어요."
        case PieceTrait.ROAMS:
            return f"{subject} 안전하게 갈 수 있는 칸이 {note.amount}개나 돼요."
        case PieceTrait.CENTRAL:
            return f"{subject} 중앙의 {', '.join(note.squares[:2])} 칸을 지켜보고 있어요."
        case PieceTrait.ATTACKS:
            return f"{subject} {josa(_name(note.refs[0]), '을/를')} 노리고 있어요."
        case PieceTrait.AT_HOME:
            return f"{subject} 아직 시작 칸에서 나오지 못했어요."
        case PieceTrait.PINNED:
            return f"{subject} {_name(note.refs[0])}에게 묶여 비키기 어려워요."
        case PieceTrait.CRAMPED if note.amount == 0:
            return f"{subject} 안전하게 갈 수 있는 칸이 없어요."
        case PieceTrait.CRAMPED:
            return f"{subject} 안전하게 갈 칸이 {note.amount}개밖에 없어요."
        case PieceTrait.ON_RIM:
            return f"{subject} 가장자리에 있어 갈 수 있는 칸이 적어요."


# --- 레이어 2: 가치 -------------------------------------------------------------


def _value(request: BeatRequest, card: ConceptCard | None) -> tuple[Beat, ...]:
    if card is None:
        return (
            Beat(speak="작은 차이는 실수 한 번이면 바로 뒤집혀요."),
            Beat(speak="그래서 지금은 다음 수를 잘 고르는 쪽이 앞서요."),
        )
    value, item = card.layer2_value, request.evidence
    lights = _lights(item)

    def say(text: str) -> Beat:
        return Beat(speak=text, highlight=lights)

    if request.challenge:
        now = _challenged(item) if item is not None else _nothing_here(card, chess.Board(request.fen or ""))
        return (*now, say(value.misconception), say(value.principle))
    beats = [say(value.analogy), say(value.principle)]
    if item is not None and item.concept_id is ConceptId.BLOCKED_OPEN_FILE:
        beats += _barrier(item)
    return (*beats, say(value.misconception))


def _challenged(item: EvidenceItem) -> list[Beat]:
    """'괜찮은 거 아니야?'에 지금 판을 보고 맞는지 틀린지 먼저 답한다."""
    factor = item.factor
    if factor.kind is FactorKind.KING_FILE:
        if factor.blockers:
            return [*_barrier(item, agreeing=True), _guarded(item)]
        attacker = josa(_name(factor.others[0]), "이/가")
        text = fit(f"지금은 막는 기물이 없어서 {attacker} 바로 노려요.")
        return [Beat(speak=text, highlight=_lights(item))]
    slots = _slots(item)
    card = CARDS[item.concept_id].layer1_measure
    text_ = next(
        (t for raw in card.measured_by.get(factor.kind, card.measured) if (t := fill(raw, slots))),
        headline(factor),
    )
    return [Beat(speak=text_, highlight=_lights(item))]


def _barrier(item: EvidenceItem, *, agreeing: bool = False) -> list[Beat]:
    """막힌 열린 파일의 지금 상태. 막는 기물이 누구 것인지, 비킬 수 있는지에 따라 다르다."""
    factor, lights = item.factor, _lights(item)
    lead = "맞아요, " if agreeing else ""
    if len(factor.blockers) > 1:
        text = f"{lead}사이에 기물이 {len(factor.blockers)}개라 당장은 괜찮아요."
        return [Beat(speak=text, highlight=lights)]
    name = josa(_name(factor.blockers[0]), "이/가")
    beats = [
        Beat(
            speak=fit(f"{lead}지금은 {name} 막아서 당장은 괜찮아요.", f"{lead}{name} 막아 당장은 괜찮아요."),
            highlight=lights,
        )
    ]
    if factor.blockers[0].side is not factor.side:
        beats.append(
            Beat(speak="하지만 상대 기물이라 언제든 비키며 공격할 수 있어요.", highlight=lights)
        )
    return beats


def _guarded(item: EvidenceItem) -> Beat:
    """막는 기물을 노리는 수와 지키는 수를 세어 준다."""
    metrics = item.layer1_evidence.metrics
    kind = KIND_KO[item.factor.blockers[0].kind]
    attackers, guards = metrics["blocker_attackers"], metrics["blocker_defenders"]
    if attackers:
        text = f"그 {josa(kind, '은/는')} 공격 {attackers}개를 받고 수비 {guards}개로 버텨요."
    else:
        text = f"지금 그 {josa(kind, '을/를')} 노리는 상대 기물은 없어요."
    return Beat(speak=text, highlight=_lights(item))


# --- 레이어 3: 결과 -------------------------------------------------------------


def _consequence(request: BeatRequest, card: ConceptCard | None) -> tuple[Beat, ...]:
    plan = request.plan
    if plan is None or not plan.demo_moves_uci:
        text = card.layer3_consequence.template if card is not None else "지금은 바로 보여 줄 만한 수순이 없어요."
        return (Beat(speak=text, highlight=_lights(request.evidence)),)
    return tuple(_play_plan(request, plan, card))


def _play_plan(
    request: BeatRequest, plan: Layer3Plan, card: ConceptCard | None
) -> list[Beat]:
    """수순을 한 수씩 두며 말한다. 마지막에는 무엇을 잃는지와 되돌리는 법을 말한다."""
    board = chess.Board(plan.start_fen)
    found = request.diagnosis
    if found is not None and found.kind is DiagnosisKind.EQUAL and request.evidence is None:
        beats = [Beat(speak="서로 가장 좋은 수를 두면 이렇게 이어져요.")]
    else:
        beats = [_opening(plan, card, request.evidence)]
    for uci in plan.demo_moves_uci:
        view = view_move(board, uci)
        threat = view.side is plan.side and (view.captured is not None or view.gives_check)
        tone = HighlightTone.THREAT if threat else HighlightTone.INFO
        beats.append(move_beat(view, as_event(view), tone, demonstrate=request.demonstrate))
        board = view.after
    beats.append(Beat(speak=_outcome(request, plan, card)))
    if request.demonstrate:
        beats.append(Beat(speak=CLOSING_LINE))
    return beats


def _opening(plan: Layer3Plan, card: ConceptCard | None, item: EvidenceItem | None) -> Beat:
    side, rival = SIDE_KO[plan.side], SIDE_KO[other(plan.side)]
    if plan.demo is DemoMode.BLOCKER_REMOVAL and item is not None:
        blocker = _name(item.factor.blockers[0])
        text = fit(
            f"{side}이 막고 있는 {josa(blocker, '을/를')} 노리는 수순이에요.",
            f"{side}이 {josa(blocker, '을/를')} 노리는 수순을 볼게요.",
        )
        return Beat(speak=text, highlight=_lights(item))
    if plan.assumes_pass:
        text = f"{rival}이 한 수 쉰다면 {side}이 무엇을 할지 볼게요."
    elif card is not None and not plan.plan_aligned:
        text = f"{side}의 가장 좋은 계획은 다른 곳에 있어요."
    elif chess.Board(plan.start_fen).turn != (plan.side is Side.WHITE):
        text = f"{rival}이 최선으로 버텨도 이렇게 이어져요."
    else:
        text = f"이제 {side}이 어떻게 이용하는지 보여 줄게요."
    return Beat(speak=text, highlight=_lights(item))


def _outcome(request: BeatRequest, plan: Layer3Plan, card: ConceptCard | None) -> str:
    side = SIDE_KO[plan.side]
    if plan.mates:
        return "체크메이트라서 여기서 승부가 끝나요."
    if plan.gain_cp >= 100:
        return f"이 수순이면 {side}이 폰 {plan.gain_cp // 100}개 가치를 벌어요."
    if card is not None and plan.plan_aligned:
        return card.layer3_consequence.template
    found = request.diagnosis
    if found is not None:
        return standing_line(found.white_cp, found.white_mate_in)
    return "당장 잃는 것은 없지만 압박은 계속 남아요."


# --- 도우미 --------------------------------------------------------------------


def _lights(item: EvidenceItem | None) -> Highlight | None:
    """근거의 LED 묶음을 한 Beat의 하이라이트로 바꾼다."""
    if item is None or not item.layer1_evidence.led_groups:
        return None
    evidence = item.layer1_evidence
    return LayeredHighlight(
        squares=evidence.squares, tone=HighlightTone.INFO, groups=evidence.led_groups
    )


def _name(ref: PieceRef) -> str:
    return f"{ref.square} {KIND_KO[ref.kind]}"
