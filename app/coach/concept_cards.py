"""체스 개념을 3레이어(측정 → 가치 → 결과)로 설명하는 카드.

- layer1_measure: 무엇을 세어 판단하는지. {이름} 자리는 EvidenceItem의 수치와 기물로 채운다.
- layer2_value: 왜 중요한지. 판에서 기물이 실제로 겪는 일(수의 차이, 길막, 수비 묶임, 교환 뒤에 남는 것)과
  그 결과, 흔한 오해에 대한 답이다. 판에서 확인할 수 없는 비유는 쓰지 않는다.
- layer3_consequence: 그대로 두면 무엇을 잃는지와, 판에서 보여 주는 방식이다.

개념의 뜻은 국면이 바뀌어도 그대로이고 작은 LLM은 이런 정의를 자주 틀린다. 그래서 문장을 미리
써 둔다. 빈칸을 채운 뒤에도 한 문장이 15~35자가 되도록 쓴다(테스트가 확인한다).
"""

from __future__ import annotations

import re
from enum import StrEnum

from app.analyzer.evidence import (
    TACTICAL_CONCEPTS,
    ConceptCategory,
    ConceptId,
    DemoMode,
)
from app.analyzer.position_factors import FactorKind
from app.analyzer.proof import LedRole
from app.core.schemas import Schema

_T, _A, _C, _D, _B = (
    LedRole.TARGET,
    LedRole.ATTACKER,
    LedRole.CONTROL,
    LedRole.DEFENDER,
    LedRole.BLOCKER,
)


class Physics(StrEnum):
    """모든 가치 설명이 돌아가는 네 가지 원리."""

    TEMPO = "tempo"  # 앞의 기물은 한두 수, 뒤의 기물은 서너 수가 걸린다
    DENIAL = "denial"  # 상대가 앞 칸으로 나오지 못하고 돌아간다
    TIE_DOWN = "tie_down"  # 화력이 겹치면 지키는 기물이 다른 일을 못 한다
    TRADE_DOWN = "trade_down"  # 똑같이 바꾸고 나면 남는 기물이 이긴다


class Layer1Measure(Schema):
    criterion: str  # 측정 기준. '그게 뭐야?'의 답이기도 하다
    measured: tuple[str, ...]  # 지금 판의 수치를 말하는 틀
    # 같은 개념이라도 모습이 다르면 따로 쓰는 틀
    measured_by: dict[FactorKind, tuple[str, ...]] = {}
    metrics: tuple[str, ...]  # 필요한 지표. 앞의 white_, black_은 뺀 이름이다
    leds: tuple[LedRole, ...]


class Layer2Value(Schema):
    physics: Physics
    mechanism: str  # 판에서 기물이 겪는 일
    principle: str  # 그래서 어느 쪽이 무엇을 못 하게 되는지
    misconception: str  # '괜찮은 거 아니야?'에 대한 답


class Layer3Consequence(Schema):
    template: str
    demo: DemoMode


class ConceptCard(Schema):
    id: ConceptId
    name_ko: str
    category: ConceptCategory
    names: str  # 발화에서 이 개념을 찾는 정규식
    layer1_measure: Layer1Measure
    layer2_value: Layer2Value
    layer3_consequence: Layer3Consequence


def _card(
    concept: ConceptId,
    name: str,
    names: str,
    *,
    criterion: str,
    measured: tuple[str, ...],
    metrics: tuple[str, ...],
    leds: tuple[LedRole, ...],
    physics: Physics,
    mechanism: str,
    principle: str,
    misconception: str,
    consequence: str,
    demo: DemoMode,
    measured_by: dict[FactorKind, tuple[str, ...]] | None = None,
) -> ConceptCard:
    tactical = concept in TACTICAL_CONCEPTS
    return ConceptCard(
        id=concept,
        name_ko=name,
        category=ConceptCategory.TACTICAL if tactical else ConceptCategory.POSITIONAL,
        names=names,
        layer1_measure=Layer1Measure(
            criterion=criterion,
            measured=measured,
            measured_by=measured_by or {},
            metrics=metrics,
            leds=leds,
        ),
        layer2_value=Layer2Value(
            physics=physics,
            mechanism=mechanism,
            principle=principle,
            misconception=misconception,
        ),
        layer3_consequence=Layer3Consequence(template=consequence, demo=demo),
    )


_PIECE_ROOM = (
    "{piece:이/가} 앞에서 안전하게 누르는 칸은 {own}개예요.",
    "가장 활발한 상대 {kind:은/는} 앞에서 {theirs}칸을 눌러요.",
)
_COUNTED = ("{piece:은/는} 공격 {attackers}개를 받고 수비는 {defenders}개예요.",)

_ALL = (
    # --- 전술 ---
    _card(
        ConceptId.PIN,
        "핀",
        r"(?<![가-힣])핀(?:이|은|에|을|으로|인|이란|이라)?(?![가-힣])|묶(?:여|인|였)",
        criterion="핀은 뒤에 더 귀한 기물이 있어 못 비키는 상태예요.",
        measured=("{piece} 앞에 {target:과/와} {behind:이/가} 한 줄로 서 있어요.",),
        metrics=("pinned_piece_moves", "absolute_pin"),
        leds=(_T, _A, _D, _C),
        physics=Physics.TIE_DOWN,
        mechanism="앞의 기물이 비키면 뒤의 기물이 그대로 잡혀요.",
        principle="그래서 묶인 기물은 공격도 수비도 하러 못 가요.",
        misconception="지금 지켜져도 한 번 더 공격받으면 버티기 어려워요.",
        consequence="묶인 기물을 더 공격하면 결국 잃게 돼요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.FORK,
        "포크",
        r"포크|양수겸장|양걸이",
        criterion="포크는 기물 하나로 둘 이상을 함께 노리는 거예요.",
        measured=(
            "{piece:이/가} {fork_from}에서 기물 {targets}개를 함께 노려요.",
            "{forking:이/가} 기물 {targets}개를 함께 노리고 있어요.",
        ),
        metrics=("targets",),
        leds=(_T, _A, _C),
        physics=Physics.TEMPO,
        mechanism="한 기물이 두 곳을 겨눠도 상대는 한 수만 둬요.",
        principle="한 수에 하나만 피할 수 있어 나머지를 잃어요.",
        misconception="지켜져 있어도 값싼 기물에 비싼 기물을 잃으면 손해예요.",
        consequence="하나를 피하면 남은 기물을 그대로 잃어요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.SKEWER,
        "스큐어",
        r"스큐어|꼬챙이",
        criterion="스큐어는 앞의 귀한 기물이 비키면 뒤를 잡는 거예요.",
        measured=("{target} 뒤에 {behind:이/가} 한 줄로 서 있어요.",),
        metrics=("targets",),
        leds=(_T, _A, _C),
        physics=Physics.TEMPO,
        mechanism="앞의 귀한 기물이 먼저 비켜야 해서 뒤가 드러나요.",
        principle="한 수로 둘을 다 지킬 수 없어 뒤를 잃어요.",
        misconception="앞의 기물만 피하면 뒤의 기물은 그대로 남아요.",
        consequence="앞이 비키는 순간 뒤의 기물을 잃어요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.DISCOVERED_ATTACK,
        "디스커버드 어택",
        r"디스커버|발견\s?공격|열린\s?공격",
        criterion="앞 기물이 비키면서 뒤 기물이 공격하는 전술이에요.",
        measured=("{opener:이/가} 비키면 {piece:이/가} {target:을/를} 노려요.",),
        metrics=("targets",),
        leds=(_T, _A, _C),
        physics=Physics.TEMPO,
        mechanism="앞 기물이 비키는 한 수로 공격이 두 개 생겨요.",
        principle="상대는 한 수에 하나만 막으니 나머지를 잃어요.",
        misconception="비키는 기물만 보지 말고 그 뒤의 줄도 봐야 해요.",
        consequence="두 공격을 한 번에 막지 못해 기물을 잃어요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.HANGING_PIECE,
        "무방비 기물",
        r"무방비|공짜\s?기물|행잉|걸린\s?기물|안\s?지켜",
        criterion="무방비 기물은 지켜 주는 기물이 없는 기물이에요.",
        measured=("{piece:은/는} 공격 {attackers}개를 받는데 수비는 {defenders}개예요.",),
        metrics=("piece_attackers", "piece_defenders"),
        leds=(_T, _A),
        physics=Physics.TRADE_DOWN,
        mechanism="지키는 기물이 없으면 잡혀도 되잡지 못해요.",
        principle="기물 하나가 빠진 채로 남은 싸움을 해야 해요.",
        misconception="다른 급한 일이 있어 보여도 먼저 지켜야 해요.",
        consequence="그대로 두면 기물 하나를 공짜로 잃어요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.TRAPPED_PIECE,
        "갇힌 기물",
        r"갇(?:힌|혀|혔|히)|트랩",
        criterion="갇힌 기물은 어디로 가도 잡히는 기물이에요.",
        measured=("{piece:이/가} 안전하게 갈 수 있는 칸이 {escapes}개예요.",),
        metrics=("escape_squares", "piece_attackers", "piece_defenders"),
        leds=(_T, _A),
        physics=Physics.DENIAL,
        mechanism="옮겨 갈 칸을 상대가 모두 지켜보고 있어요.",
        principle="못 움직이니 상대는 천천히 공격을 더 모아요.",
        misconception="지금 지켜져도 값싼 기물로 공격하면 잃게 돼요.",
        consequence="결국 이 기물을 잃거나 헐값에 바꿔야 해요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.BACK_RANK,
        "백랭크 약점",
        r"백\s?랭크|(?:첫|맨\s?뒤|마지막)\s?줄",
        criterion="백랭크 약점은 킹이 첫 줄에서 못 나오는 상태예요.",
        measured=("{side} 킹이 첫 줄에서 빠져나갈 칸이 {king_escapes}개예요.",),
        metrics=("king_escape_squares",),
        leds=(_T, _A, _B),
        physics=Physics.DENIAL,
        mechanism="앞의 자기 폰이 막아서 킹이 위로 못 나가요.",
        principle="룩이나 퀸이 첫 줄에 들어오면 막기가 어려워요.",
        misconception="앞의 폰은 킹을 지키지만 도망갈 길도 막아요.",
        consequence="첫 줄을 내주면 체크메이트로 끝날 수 있어요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.CHECKMATE,
        "체크메이트",
        r"체크\s?메이트|메이트|외통",
        criterion="체크메이트는 킹이 체크를 피할 방법이 없는 거예요.",
        measured=("{gainer:이/가} {mate_in}수 안에 체크메이트할 수 있어요.",),
        metrics=("mate_in",),
        leds=(_T, _A),
        physics=Physics.DENIAL,
        mechanism="킹이 갈 칸도, 막아 줄 기물도 없는 상태예요.",
        principle="킹이 잡히면 끝이라 다른 이득보다 먼저 봐야 해요.",
        misconception="기물이 더 많아도 킹이 막히면 그 자리에서 져요.",
        consequence="막지 못하면 이 수순으로 바로 승부가 끝나요.",
        demo=DemoMode.PV,
    ),
    # --- 포지션 ---
    _card(
        ConceptId.OPEN_FILE,
        "열린 파일",
        r"(?<!막힌 )(?:반(?:쯤)?\s?)?열린\s?(?:[a-h]\s?)?(?:파일|줄|라인|세로)|오픈\s?파일|(?:파일|줄)이?\s?(?:\S+\s)?열",
        criterion="열린 파일은 폰이 없는 줄이고 반열린 줄은 한쪽만 없어요.",
        measured=("{file}파일에는 {side} 폰이 없어 {officer:이/가} 킹 쪽까지 닿아요.",),
        metrics=("pawns_on_file",),
        leds=(_T, _A, _C, _D),
        physics=Physics.TEMPO,
        mechanism="폰이 없으면 룩이 한 수에 상대 진영까지 닿아요.",
        principle="닿는 칸을 지키느라 상대 기물이 뒤에 묶여요.",
        misconception="조용해 보여도 막는 기물이 없으면 바로 들어와요.",
        consequence="이 줄로 룩이 들어오면 킹과 폰이 함께 공격받아요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.ROOK_OPEN_FILE,
        "룩이 차지한 열린 파일",
        r"룩\S*\s(?:\S+\s)?열린\s?(?:파일|줄)|열린\s?(?:파일|줄)\S*\s(?:\S+\s)?룩|(?:파일|줄)\S*\s(?:차지|장악)",
        criterion="열린 파일은 폰이 하나도 없는 세로줄이에요.",
        measured=("{file}파일에 선 룩과 퀸은 백 {white}개, 흑 {black}개예요.",),
        metrics=("pawns_on_file", "heavy_on_file"),
        leds=(_T, _A, _C, _D),
        physics=Physics.TEMPO,
        mechanism="먼저 차지한 룩은 한 수에 상대 진영까지 닿아요.",
        principle="상대 룩은 그 줄에 들어오려 해도 먼저 잡혀요.",
        misconception="겨누는 것이 있어야 해요. 줄만 열렸다고 좋진 않아요.",
        consequence="룩이 이 줄로 깊이 들어와 뒤의 폰을 노리게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.BLOCKED_OPEN_FILE,
        "막힌 열린 파일",
        r"막힌\s?(?:열린\s?)?(?:파일|줄)|(?:막고|막아|막혀|가로막|가려).{0,8}(?:괜찮|안전|상관)",
        criterion="막힌 열린 파일은 폰은 없고 기물이 막은 줄이에요.",
        measured=("{file}파일에서 {blocker:이/가} {officer:을/를} 막고 있어요.",),
        metrics=("pawns_on_file", "blockers", "blocker_attackers", "blocker_defenders"),
        leds=(_T, _A, _B, _C),
        physics=Physics.TIE_DOWN,
        mechanism="막던 기물이 비키면 룩의 길이 바로 뚫려요.",
        principle="그래서 막는 기물은 다른 일을 하러 가기 어려워요.",
        misconception="기물이 막아도 폰과 달리 비키거나 잡힐 수 있어요.",
        consequence="막던 기물이 사라지면 그 줄로 바로 공격이 들어와요.",
        demo=DemoMode.BLOCKER_REMOVAL,
    ),
    _card(
        ConceptId.KING_SAFETY,
        "킹 안전",
        r"폰\s?방패|방패|킹\s?앞\s?폰|킹(?:의|이|은|을)?\s?(?:\S+\s){0,2}(?:안전|위험|불안|약하|약해|노출)|킹\s?세이프티",
        criterion="킹 안전은 킹과 둘레를 겨누는 상대 기물 수로 재요.",
        measured=("폰을 빼고 {rival} 기물 {attackers}개가 {side} 킹과 둘레 칸을 겨눠요.",),
        metrics=("king_attackers", "attacked_squares_near_king", "overlapped_squares"),
        leds=(_T, _A, _D),
        physics=Physics.TIE_DOWN,
        mechanism="킹 옆에 공격이 겹치면 수비도 거기 모여야 해요.",
        principle="수비 기물이 묶여서 다른 곳을 못 지켜요.",
        misconception="지금 체크가 아니어도 수비가 모자라면 위험해요.",
        consequence="킹 앞이 무너지면 기물을 내주며 막아야 해요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.UNCASTLED_KING,
        "가운데 남은 킹",
        r"캐슬링|킹이?\s?(?:\S+\s)?(?:가운데|중앙|중간)|(?:가운데|중앙)에?\s?(?:남은|있는)\s?킹",
        criterion="캐슬링으로 킹을 구석에 숨겼는지를 봐요.",
        measured=("{king:은/는} {stuck} 있고 이제 캐슬링할 수 없어요.",),
        metrics=("castling_rights", "open_center_files"),
        leds=(_T, _A),
        physics=Physics.TEMPO,
        mechanism="가운데 줄이 열리면 룩과 퀸이 한 수에 닿아요.",
        principle="킹이 피하는 데 수를 써서 룩도 늦게 나와요.",
        misconception="지금 조용해도 가운데가 열리면 숨을 곳이 없어요.",
        consequence="줄이 열리면 킹이 도망 다니느라 수를 잃어요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.ISOLATED_PAWN,
        "고립 폰",
        r"고립|외톨이\s?폰|아이솔",
        criterion="고립 폰은 양옆 세로줄에 자기편 폰이 없는 폰이에요.",
        measured=("{piece} 양옆 세로줄에는 {side} 폰이 하나도 없어요.", *_COUNTED),
        metrics=("isolated_pawns", "pawn_attackers", "pawn_defenders"),
        leds=(_T, _A, _D),
        physics=Physics.TIE_DOWN,
        mechanism="폰이 못 지켜 주니 비싼 기물이 대신 지켜야 해요.",
        principle="지키는 기물은 거기에 묶여 공격하러 못 가요.",
        misconception="지금 지켜져도 공격이 하나 더 붙으면 버거워요.",
        consequence="공격이 쌓이면 폰을 잃거나 기물이 묶여 버려요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.DOUBLED_PAWN,
        "겹폰",
        r"이중\s?폰|겹(?:친|쳐|폰|치)|더블\s?폰|더블드",
        criterion="겹폰은 같은 세로줄에 겹쳐 선 자기편 폰이에요.",
        measured=("{side} 폰이 {file}파일 한 줄에 겹쳐 서 있어요.",),
        metrics=("doubled_pawns",),
        leds=(_T, _A, _D),
        physics=Physics.TRADE_DOWN,
        mechanism="앞 폰이 뒤 폰의 길을 막고 서로 지키지 못해요.",
        principle="다른 폰을 다 바꾸면 폰 하나가 모자란 셈이에요.",
        misconception="폰 수가 같아도 하나는 제 일을 못 하는 셈이에요.",
        consequence="기물이 줄어들수록 폰 하나가 모자란 듯 밀려요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.BACKWARD_PAWN,
        "뒤처진 폰",
        r"뒤처진\s?폰|뒤쳐진\s?폰|후진\s?폰|백워드",
        criterion="뒤처진 폰은 옆 폰들보다 뒤에 남은 폰이에요.",
        measured=("{piece} 앞 칸을 {rival} 폰이 지켜서 나가기 어려워요.",),
        metrics=("pawn_defenders", "front_square_guards"),
        leds=(_T, _A, _D),
        physics=Physics.DENIAL,
        mechanism="앞 칸을 상대 폰이 지켜서 나가면 바로 잡혀요.",
        principle="멈춘 폰을 지키느라 뒤의 기물까지 묶여요.",
        misconception="가만히 있어도 앞 칸을 상대 기물에게 내주게 돼요.",
        consequence="앞 칸을 빼앗기면 폰이 고정된 표적이 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.PASSED_PAWN,
        "통과 폰",
        r"통과\s?(?:한\s?)?폰|패스트?\s?폰|패스드",
        criterion="통과 폰은 앞길을 막을 상대 폰이 없는 폰이에요.",
        measured=("{side}의 {piece:은/는} 승격까지 {to_go}칸 남았어요.",),
        metrics=("passed_pawns", "squares_to_promotion"),
        leds=(_T, _A, _B, _C),
        physics=Physics.TIE_DOWN,
        mechanism="막을 폰이 없어 상대 기물이 직접 막아야 해요.",
        principle="막는 기물은 묶이고, 비키면 폰이 퀸이 돼요.",
        misconception="막혀 있어도 상대 기물 하나를 거기에 묶어 둬요.",
        consequence="못 막으면 퀸이 되고, 막으면 기물이 거기 묶여요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.OUTPOST,
        "전초기지",
        r"전초\s?기지|아웃포스트|약한\s?칸|구멍",
        criterion="전초기지는 상대 폰이 쫓아낼 수 없는 앞쪽 칸이에요.",
        measured=("{piece:을/를} 쫓을 폰은 0개, 받쳐 주는 폰은 {supporters}개예요.",),
        measured_by={
            FactorKind.WEAK_SQUARE: ("{key}에 선 기물을 쫓아낼 {rival} 폰은 하나도 없어요.",)
        },
        metrics=("pawn_supporters", "pawn_chasers"),
        leds=(_T, _A, _C, _D),
        physics=Physics.DENIAL,
        mechanism="상대 폰이 그 칸을 칠 수 없어 쫓아내지 못해요.",
        principle="상대는 그 앞으로 못 나오고 돌아가야 해요.",
        misconception="다른 기물과 바꿀 수는 있어도 폰으로는 못 쫓아요.",
        consequence="이 기물을 없애려면 상대가 좋은 기물을 내줘야 해요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.BAD_BISHOP,
        "나쁜 비숍",
        r"나쁜\s?비숍|배드\s?비숍|막힌\s?비숍",
        criterion="나쁜 비숍은 자기 폰과 같은 색 칸에 갇힌 비숍이에요.",
        measured=(
            "{piece:은/는} {own}칸만 갈 수 있고 같은 색 폰이 {pawns}개예요.",
            "가장 활발한 상대 비숍은 {theirs}칸까지 갈 수 있어요.",
        ),
        metrics=("bishop_moves", "same_color_pawns"),
        leds=(_T, _B),
        physics=Physics.DENIAL,
        mechanism="자기 폰이 대각선을 막아 앞으로 나가지 못해요.",
        principle="돌아서 나가느라 공격과 수비에 몇 수씩 늦어요.",
        misconception="기물 수가 같아도 못 움직이면 하나 적은 셈이에요.",
        consequence="싸움이 나면 이 비숍 없이 막아야 해서 밀려요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.BISHOP_PAIR,
        "비숍 쌍",
        r"비숍\s?(?:쌍|페어|두\s?개|둘)|투\s?비숍",
        criterion="비숍 쌍은 비숍 두 개를 모두 가진 상태를 말해요.",
        measured=("남은 비숍이 백은 {white}개, 흑은 {black}개예요.",),
        metrics=("bishops",),
        leds=(_A, _C),
        physics=Physics.DENIAL,
        mechanism="비숍 하나는 한 가지 색 칸만 다닐 수 있어요.",
        principle="둘이면 두 색 칸을 다 눌러 상대 길을 막아요.",
        misconception="지금 폰에 막혀 있어도 판이 열리면 힘이 커져요.",
        consequence="판이 열리면 한쪽 색 칸을 지키기 어려워져요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.CENTRAL_SPACE,
        "중앙 공간",
        r"공간|스페이스|중앙|센터|넓(?:다|은|어|으)|좁(?:다|은|아|으)",
        criterion="중앙 16칸을 누가 더 많이 지배하는지로 재요.",
        measured=("중앙에서 백은 {white}칸, 흑은 {black}칸을 지배해요.",),
        metrics=("center_ctrl", "entry_squares"),
        leds=(_T, _A, _C),
        physics=Physics.DENIAL,
        mechanism="가운데 기물은 어느 쪽이든 한두 수면 닿아요.",
        principle="상대는 앞 칸이 막혀서 뒤로 돌아가야 해요.",
        misconception="당장 잡히는 건 없어도 좁은 쪽은 기물이 엉켜요.",
        consequence="좁은 쪽은 수비할 자리가 모자라 약점이 생겨요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.DEVELOPMENT,
        "기물 전개",
        r"전개|디벨롭|안\s?나온|안\s?나왔",
        criterion="시작 칸에서 못 나온 나이트와 비숍 수로 재요.",
        measured=("시작 칸에 남은 기물이 백 {white}개, 흑 {black}개예요.",),
        metrics=("undeveloped",),
        leds=(_T,),
        physics=Physics.TEMPO,
        mechanism="시작 칸의 기물은 싸움터까지 두세 수가 걸려요.",
        principle="그사이 상대는 나온 기물로 먼저 공격해요.",
        misconception="기물 수가 같아도 나오지 않은 기물은 못 싸워요.",
        consequence="중앙이 열리면 준비된 기물이 적어 밀리게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.PIECE_ACTIVITY,
        "기물 활동성",
        r"활동\s?(?:성|범위|반경)|기동성|모빌리티|활발",
        criterion="활동성은 앞에서 안전하게 누르는 칸의 수로 재요.",
        measured=("앞에서 누르는 칸이 백은 {white}개, 흑은 {black}개예요.",),
        measured_by={
            FactorKind.STRONG_PIECE: _PIECE_ROOM,
            FactorKind.WEAK_PIECE: _PIECE_ROOM,
            FactorKind.PASSIVE_PIECE: _PIECE_ROOM,
        },
        metrics=("forward_squares",),
        leds=(_T, _A, _C),
        physics=Physics.TEMPO,
        mechanism="앞에 나온 기물은 한두 수면 공격에 들어가요.",
        principle="뒤의 기물은 서너 수가 걸려 수비가 늦어요.",
        misconception="기물 수가 같아도 못 움직이면 힘을 쓰지 못해요.",
        consequence="필요한 곳에 제때 못 가서 손해를 보게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.SEVENTH_RANK,
        "룩 침투",
        r"룩\s?침투|침투|(?:6|7|육|칠|여섯|일곱)\s?(?:번째\s?)?(?:줄|랭크)",
        criterion="룩이 상대 쪽 6~7번째 줄까지 들어갔는지를 봐요.",
        measured=("{piece:은/는} {gainer} 쪽에서 {depth}번째 줄까지 들어갔어요.",),
        metrics=("rank_from_own_side", "pawns_on_rank"),
        leds=(_T, _A, _C, _D),
        physics=Physics.TIE_DOWN,
        mechanism="룩이 옆에서 치면 폰끼리 서로 지키지 못해요.",
        principle="폰을 지키느라 상대 기물이 뒤에 묶여요.",
        misconception="룩 하나뿐이어도 쫓아내지 못하면 계속 눌러요.",
        consequence="폰을 하나씩 잃거나 킹이 갇혀 공격받게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.MATERIAL,
        "기물 차이",
        r"기물\s?(?:의\s?)?(?:가치|점수|값|수\s?차이|차이|수)|기물이\s?(?:\S+\s)?(?:많|적|부족)",
        criterion="폰 1점, 나이트와 비숍 3점, 룩 5점, 퀸 9점이에요.",
        measured=("기물을 합치면 백은 {white}점, 흑은 {black}점이에요.",),
        metrics=("material", "sleeping_pieces"),
        leds=(_A,),
        physics=Physics.TRADE_DOWN,
        mechanism="똑같이 하나씩 바꾸면 더 가진 기물만 남아요.",
        principle="끝에는 남은 폰을 막을 말이 없어 퀸이 돼요.",
        misconception="지금 조용해도 교환할수록 차이가 더 크게 느껴져요.",
        consequence="하나씩 바꾸다 보면 적은 쪽은 막을 기물이 없어요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.CROSS_FIRE,
        "협공",
        r"협공|화력|(?:함께|같이|동시에)\s?(?:겨누|겨눠|공격|노리|노려)|압박",
        criterion="협공은 기물 하나를 둘 이상이 함께 겨누는 거예요.",
        measured=_COUNTED,
        metrics=("piece_attackers", "piece_defenders", "tied_defender_count"),
        leds=(_T, _A, _D),
        physics=Physics.TIE_DOWN,
        mechanism="공격이 하나 늘 때마다 수비도 하나 붙어야 해요.",
        principle="지키는 기물은 거기 묶여 공격도 전개도 못 해요.",
        misconception="지금 잡히지 않아도 수비 하나만 빠지면 무너져요.",
        consequence="공격이 하나 더 붙으면 버티지 못하고 잃어요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.PRESSURE_POINT,
        "급소",
        r"급소|한\s?수(?:면|만에)\s?무너|무너지(?:는|기)\s?(?:곳|칸|직전)|수비(?:수)?(?:를|을)?\s?(?:제거|없애)",
        criterion="급소는 상대의 한 수면 지키지 못하고 잃는 곳이에요.",
        measured=_COUNTED,
        metrics=("piece_attackers", "piece_defenders", "reinforcer_moves", "remover_moves"),
        leds=(_T, _A, _D, _C),
        physics=Physics.TIE_DOWN,
        mechanism="공격이 하나 늘거나 수비가 하나 빠지면 바로 잡혀요.",
        principle="그래서 지키는 기물은 그 자리를 떠날 수 없어요.",
        misconception="지금 지켜져도 수비 하나만 없애면 버티지 못해요.",
        consequence="그 한 수를 막지 못하면 이 기물을 잃게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
)

CARDS: dict[ConceptId, ConceptCard] = {card.id: card for card in _ALL}

# 큰 개념은 같아도 재는 것과 원리가 다른 근거의 카드
VARIANTS: dict[FactorKind, ConceptCard] = {
    FactorKind.PAWN_SHIELD: _card(
        ConceptId.KING_SAFETY,
        "폰 방패",
        r"폰\s?방패|방패",
        criterion="폰 방패는 킹 앞 세 줄에 폰이 남아 있는지로 봐요.",
        measured=("{side} 킹 앞에서 방패 폰이 빠진 줄이 {gaps}개예요.",),
        metrics=("shield_gaps",),
        leds=(_T, _A, _D),
        physics=Physics.TIE_DOWN,
        mechanism="폰이 없으면 룩과 퀸이 킹 옆 칸까지 바로 닿아요.",
        principle="빈 칸을 지키느라 다른 기물이 킹 곁에 묶여요.",
        misconception="지금 체크가 없어도 나간 폰은 되돌아올 수 없어요.",
        consequence="빈 칸으로 기물이 들어오면 킹이 숨을 곳이 없어요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
}


def card_of(concept: ConceptId, kind: FactorKind | None = None) -> ConceptCard:
    """근거의 종류까지 알면 그 종류에 꼭 맞는 카드를 고른다."""
    variant = VARIANTS.get(kind) if kind is not None else None
    return variant if variant is not None and variant.id is concept else CARDS[concept]


_NAMES = {card.id: re.compile(card.names) for card in _ALL}


def find_concept(text: str) -> tuple[ConceptId, str] | None:
    """발화에 가장 먼저 나오는 개념과, 그 이름을 뺀 나머지 말. 같은 자리면 긴 이름을 고른다."""
    found = [
        (match.start(), -len(match[0]), concept, match)
        for concept, pattern in _NAMES.items()
        if (match := pattern.search(text))
    ]
    if not found:
        return None
    _, _, concept, match = min(found, key=lambda item: item[:2])
    return concept, text[: match.start()] + " " + text[match.end() :]
