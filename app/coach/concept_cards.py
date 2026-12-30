"""체스 개념을 3레이어(측정 → 가치 → 결과)로 설명하는 카드.

- layer1_measure: 무엇을 세어 판단하는지. {이름} 자리는 EvidenceItem의 수치와 기물로 채운다.
- layer2_value: 왜 중요한지. 일상 비유, 체스 원리, 흔한 오해에 대한 답이다.
- layer3_consequence: 그대로 두면 무엇을 잃는지와, 판에서 보여 주는 방식이다.

개념의 뜻은 국면이 바뀌어도 그대로이고 작은 LLM은 이런 정의를 자주 틀린다. 그래서 문장을 미리
써 둔다. 빈칸을 채운 뒤에도 한 문장이 15~35자가 되도록 쓴다(테스트가 확인한다).
"""

from __future__ import annotations

import re

from app.analyzer.evidence import (
    TACTICAL_CONCEPTS,
    ConceptCategory,
    ConceptId,
    DemoMode,
    LedRole,
)
from app.analyzer.position_factors import FactorKind
from app.core.schemas import Schema

_A, _W, _B, _P = LedRole.ADVANTAGE, LedRole.WEAKNESS, LedRole.BLOCKER, LedRole.PATH


class Layer1Measure(Schema):
    criterion: str  # 측정 기준. '그게 뭐야?'의 답이기도 하다
    measured: tuple[str, ...]  # 지금 판의 수치를 말하는 틀
    # 같은 개념이라도 모습이 다르면 따로 쓰는 틀
    measured_by: dict[FactorKind, tuple[str, ...]] = {}
    metrics: tuple[str, ...]  # 필요한 지표. 앞의 white_, black_은 뺀 이름이다
    leds: tuple[LedRole, ...]


class Layer2Value(Schema):
    analogy: str
    principle: str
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
    analogy: str,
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
            analogy=analogy, principle=principle, misconception=misconception
        ),
        layer3_consequence=Layer3Consequence(template=consequence, demo=demo),
    )


_PIECE_ROOM = ("{piece:은/는} 지금 갈 수 있는 칸이 {own}개예요.", "가장 활발한 상대 {kind:은/는} {theirs}칸까지 갈 수 있어요.")

_ALL = (
    # --- 전술 ---
    _card(
        ConceptId.PIN,
        "핀",
        r"(?<![가-힣])핀(?:이|은|에|을|으로|인|이란|이라)?(?![가-힣])|묶(?:여|인|였)",
        criterion="핀은 뒤에 더 귀한 기물이 있어 못 비키는 상태예요.",
        measured=("{piece} 앞에 {target:과/와} {behind:이/가} 한 줄로 서 있어요.",),
        metrics=("pinned_piece_moves", "absolute_pin"),
        leds=(_A, _W, _P),
        analogy="뒤에 아이를 둔 보호자가 자리를 못 뜨는 것과 같아요.",
        principle="묶인 기물은 지키거나 공격하는 힘이 줄어들어요.",
        misconception="지금 지켜져도 한 번 더 공격받으면 버티기 어려워요.",
        consequence="묶인 기물을 더 공격하면 결국 잃게 돼요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.FORK,
        "포크",
        r"포크|양수겸장|양걸이",
        criterion="포크는 기물 하나로 둘 이상을 함께 노리는 거예요.",
        measured=("{piece:이/가} {key}에서 기물 {targets}개를 함께 노려요.",),
        metrics=("targets",),
        leds=(_A, _W, _P),
        analogy="공 두 개가 동시에 날아오면 하나만 받는 것과 같아요.",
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
        leds=(_A, _W, _P),
        analogy="앞사람이 피하면 뒷사람이 공을 맞는 것과 같아요.",
        principle="앞의 기물이 더 귀해서 먼저 피할 수밖에 없어요.",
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
        leds=(_A, _W, _P),
        analogy="커튼을 젖히자 뒤에 숨은 대포가 나타나는 셈이에요.",
        principle="한 수로 두 기물이 함께 공격해서 막기 어려워요.",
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
        leds=(_A, _W),
        analogy="문을 잠그지 않은 집에 귀중품을 둔 것과 같아요.",
        principle="상대가 아무 대가 없이 그냥 잡아 갈 수 있어요.",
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
        leds=(_A, _W),
        analogy="막다른 골목에 들어가 버린 것과 같아요.",
        principle="도망갈 칸이 없으면 천천히 공격해도 잡을 수 있어요.",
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
        leds=(_A, _W, _B),
        analogy="비상구가 모두 잠긴 방에 있는 것과 같아요.",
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
        leds=(_A, _W),
        analogy="결승선을 먼저 넘으면 경기가 끝나는 것과 같아요.",
        principle="킹이 잡히면 끝이라 다른 이득보다 먼저 봐야 해요.",
        misconception="기물이 더 많아도 킹이 막히면 그 자리에서 져요.",
        consequence="막지 못하면 이 수순으로 바로 승부가 끝나요.",
        demo=DemoMode.PV,
    ),
    # --- 포지션 ---
    _card(
        ConceptId.OPEN_FILE,
        "열린 파일",
        r"(?<!반)(?<!반 )(?<!막힌 )열린\s?(?:파일|줄|라인|세로)|오픈\s?파일|(?:파일|줄)이?\s?(?:\S+\s)?열",
        criterion="열린 파일은 폰이 하나도 없는 세로줄이에요.",
        measured=("{file}파일에는 폰이 없어 {officer:이/가} 멀리까지 닿아요.",),
        metrics=("pawns_on_file",),
        leds=(_A, _W, _P),
        analogy="막힌 차 없이 뻥 뚫린 고속도로와 같아요.",
        principle="룩과 퀸이 그 줄을 타고 깊이 들어올 수 있어요.",
        misconception="조용해 보여도 막는 기물이 없으면 바로 들어와요.",
        consequence="이 줄로 룩이 들어오면 킹과 폰이 함께 공격받아요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.BLOCKED_OPEN_FILE,
        "막힌 열린 파일",
        r"막힌\s?(?:열린\s?)?(?:파일|줄)|(?:막고|막아|막혀|가로막|가려).{0,8}(?:괜찮|안전|상관)",
        criterion="막힌 열린 파일은 폰은 없고 기물이 막은 줄이에요.",
        measured=("{file}파일에서 {blocker:이/가} {officer:을/를} 막고 있어요.",),
        metrics=("pawns_on_file", "blockers", "blocker_attackers", "blocker_defenders"),
        leds=(_A, _W, _B, _P),
        analogy="문은 열렸는데 사람이 서서 막고 있는 것과 같아요.",
        principle="기물이 비키는 순간 그 줄은 곧바로 공격로가 돼요.",
        misconception="기물이 막아도 폰과 달리 비키거나 잡힐 수 있어요.",
        consequence="막던 기물이 사라지면 그 줄로 바로 공격이 들어와요.",
        demo=DemoMode.BLOCKER_REMOVAL,
    ),
    _card(
        ConceptId.KING_SAFETY,
        "킹 안전",
        r"킹(?:의|이|은|을)?\s?(?:\S+\s){0,2}(?:안전|위험|불안|약하|약해|노출)|킹\s?세이프티",
        criterion="킹 안전은 킹 옆을 노리는 상대 기물 수로 재요.",
        measured=("{rival} 기물 {attackers}개가 {side} 킹 바로 옆 칸을 노려요.",),
        metrics=("king_attackers", "attacked_squares_near_king"),
        leds=(_A, _W, _P),
        analogy="경비원보다 침입자가 더 많은 집과 같아요.",
        principle="노리는 기물이 많을수록 희생 공격까지 통해요.",
        misconception="지금 체크가 아니어도 수비가 모자라면 위험해요.",
        consequence="킹 앞이 무너지면 기물을 내주며 막아야 해요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.UNCASTLED_KING,
        "가운데 남은 킹",
        r"캐슬링|킹이?\s?(?:\S+\s)?(?:가운데|중앙|중간)|(?:가운데|중앙)에?\s?(?:남은|있는)\s?킹",
        criterion="캐슬링으로 킹을 구석에 숨겼는지를 봐요.",
        measured=("{king:은/는} 가운데 있고 이제 캐슬링할 수 없어요.",),
        metrics=("castling_rights", "open_center_files"),
        leds=(_W,),
        analogy="차가 다니는 사거리 한가운데 선 것과 같아요.",
        principle="가운데 줄은 먼저 열리기 쉬워 킹이 표적이 돼요.",
        misconception="지금 조용해도 가운데가 열리면 숨을 곳이 없어요.",
        consequence="줄이 열리면 킹이 도망 다니느라 수를 잃어요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.ISOLATED_PAWN,
        "고립 폰",
        r"고립|외톨이\s?폰|아이솔",
        criterion="고립 폰은 양옆 세로줄에 자기편 폰이 없는 폰이에요.",
        measured=("{piece:은/는} 공격 {attackers}개를 받고 수비는 {defenders}개예요.",),
        metrics=("isolated_pawns", "pawn_attackers", "pawn_defenders"),
        leds=(_W,),
        analogy="도와줄 이웃이 없는 외딴집과 같아요.",
        principle="폰이 못 지켜 주니 비싼 기물이 대신 지켜야 해요.",
        misconception="지금 지켜져도 지키는 기물이 거기에 묶이게 돼요.",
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
        leds=(_W,),
        analogy="좁은 문에 두 사람이 한 줄로 낀 것과 같아요.",
        principle="서로 지켜 주지 못하고 앞 폰이 뒤 폰을 막아요.",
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
        leds=(_W, _P),
        analogy="일행은 앞서갔는데 혼자 뒤에 남은 것과 같아요.",
        principle="다른 폰이 지켜 줄 수 없고 앞으로 가기도 어려워요.",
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
        leds=(_A, _B, _P),
        analogy="골키퍼 없는 골대로 공을 몰고 가는 것과 같아요.",
        principle="끝까지 가면 퀸이 되니 상대가 계속 막아야 해요.",
        misconception="막혀 있어도 상대 기물 하나를 거기에 묶어 둬요.",
        consequence="못 막으면 퀸이 되고, 막으면 기물이 거기 묶여요.",
        demo=DemoMode.PV,
    ),
    _card(
        ConceptId.OUTPOST,
        "전초기지",
        r"전초\s?기지|아웃포스트|약한\s?칸",
        criterion="전초기지는 상대 폰이 쫓아낼 수 없는 앞쪽 칸이에요.",
        measured=("{piece:을/를} 쫓을 폰은 0개, 받쳐 주는 폰은 {supporters}개예요.",),
        metrics=("pawn_supporters", "pawn_chasers"),
        leds=(_A, _P),
        analogy="적진 앞에 세운 튼튼한 감시탑과 같아요.",
        principle="거기 선 기물은 오래 버티며 상대를 압박해요.",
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
        leds=(_W, _B, _P),
        analogy="짐으로 꽉 막힌 방 안에 있는 것과 같아요.",
        principle="폰이 대각선을 막으면 비숍이 할 일이 없어져요.",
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
        leds=(_A,),
        analogy="한 손만 쓰는 사람과 두 손을 쓰는 사람의 차이예요.",
        principle="밝은 칸과 어두운 칸을 모두 노릴 수 있어요.",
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
        metrics=("center_ctrl",),
        leds=(_A, _W),
        analogy="넓은 방에서 가구를 옮기기 쉬운 것과 같아요.",
        principle="공간이 넓으면 기물을 필요한 곳에 빨리 보내요.",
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
        leds=(_W,),
        analogy="선수 몇 명이 아직 벤치에 앉아 있는 것과 같아요.",
        principle="늦으면 싸움이 났을 때 쓸 기물이 모자라요.",
        misconception="기물 수가 같아도 나오지 않은 기물은 못 싸워요.",
        consequence="중앙이 열리면 준비된 기물이 적어 밀리게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.PIECE_ACTIVITY,
        "기물 활동성",
        r"활동\s?(?:성|범위|반경)|기동성|모빌리티|활발",
        criterion="활동성은 기물이 갈 수 있는 칸의 수로 재요.",
        measured=("지금 둘 수 있는 수가 백 {white}개, 흑 {black}개예요.",),
        measured_by={
            FactorKind.STRONG_PIECE: _PIECE_ROOM,
            FactorKind.WEAK_PIECE: _PIECE_ROOM,
            FactorKind.PASSIVE_PIECE: _PIECE_ROOM,
        },
        metrics=("legal_moves",),
        leds=(_A, _W, _P),
        analogy="큰길을 달리는 차와 골목에 갇힌 차의 차이예요.",
        principle="활발한 기물은 공격과 수비를 함께 도울 수 있어요.",
        misconception="기물 수가 같아도 못 움직이면 힘을 쓰지 못해요.",
        consequence="필요한 곳에 제때 못 가서 손해를 보게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.SEVENTH_RANK,
        "7번째 줄 룩",
        r"(?:7|칠|일곱)\s?(?:번째\s?)?(?:줄|랭크)",
        criterion="상대 폰들이 처음 선 줄에 룩이 들어갔는지를 봐요.",
        measured=("{piece:이/가} 선 줄에 상대 폰이 {rank_pawns}개 있어요.",),
        metrics=("pawns_on_rank",),
        leds=(_A, _W),
        analogy="상대 집 거실까지 들어간 것과 같아요.",
        principle="폰들을 옆에서 공격하고 킹을 첫 줄에 가둬요.",
        misconception="룩 하나뿐이어도 폰을 지키느라 기물들이 묶여요.",
        consequence="폰을 하나씩 잃거나 킹이 갇혀 공격받게 돼요.",
        demo=DemoMode.NULL_MOVE_THREAT,
    ),
    _card(
        ConceptId.MATERIAL,
        "기물 차이",
        r"기물\s?(?:의\s?)?(?:가치|점수|값|수\s?차이|차이|수)|기물이\s?(?:\S+\s)?(?:많|적|부족)",
        criterion="폰 1점, 나이트와 비숍 3점, 룩 5점, 퀸 9점이에요.",
        measured=("기물을 합치면 백은 {white}점, 흑은 {black}점이에요.",),
        metrics=("material",),
        leds=(_A,),
        analogy="선수가 더 많은 팀으로 경기하는 것과 같아요.",
        principle="기물이 많은 쪽이 공격도 수비도 더 할 수 있어요.",
        misconception="지금 조용해도 교환할수록 차이가 더 크게 느껴져요.",
        consequence="하나씩 바꾸다 보면 적은 쪽은 막을 기물이 없어요.",
        demo=DemoMode.PV,
    ),
)

CARDS: dict[ConceptId, ConceptCard] = {card.id: card for card in _ALL}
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
