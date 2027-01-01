"""형세를 묻는 말이 어느 레이어의 질문인지 읽는다.

- 레이어 0(진단): "왜 불리해?", "지금 형세 어때?"
- 레이어 1(측정): "왜 넓다는 거야?", "내 비숍이 왜 못 움직여?", "열린 파일이 뭐야?"
- 레이어 2(가치): "넓으면 왜 좋은데?", "막고 있으니까 괜찮은 거 아니야?"
- 레이어 3(결과): "그래서 당장 뭐가 문제야?", "상대가 어떻게 공격하는데?"

"왜?", "더 자세히"처럼 짧은 말은 직전 설명의 다음 레이어로 내려간다. 그 문맥은 RouterInput의
context_layer와 context_concept로 들어온다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import chess

from app.analyzer.evidence import ConceptId
from app.coach import utterance as speech
from app.coach.concept_cards import find_concept
from app.coach.korean import kind_of
from app.coach.schemas import Actor, CoachTool, Layer, RouterInput, SessionMode
from app.core.schemas import PieceKind, Square

_DEMOS = (
    CoachTool.WHAT_IF_MOVE,
    CoachTool.SUGGEST_BEST,
    CoachTool.CONTINUE_LINE,
    CoachTool.EXPLAIN_MISTAKE,
)
# 수 하나를 막 말한 뒤에 쓰는 도구. 이때의 '왜?'는 그 수를 묻는 말이다
_ABOUT_ONE_MOVE = (*_DEMOS, CoachTool.EXPLAIN_MOVE)
_FILE_CONCEPTS = (
    ConceptId.OPEN_FILE,
    ConceptId.BLOCKED_OPEN_FILE,
    ConceptId.ROOK_OPEN_FILE,
    None,
)

_WHY = re.compile(r"왜|이유|근거|때문|어째서|어떤\s?(?:점|부분)|어느\s?(?:점|부분)|어쩌다")
_LEAD = r"(?:그럼|근데|그런데|그러니까|아니|음|어|아|그래서|그건|그게|그거|이게|이건|좀|조금|잠깐|응|네|또)?\s?"
# 뜻이 직전 설명으로만 정해지는 짧은 되물음
_BARE = re.compile(
    rf"^{_LEAD}{_LEAD}(?:"
    r"왜(?:요|죠|지|야|냐|인데|일까|\s?그래요?|\s?그런데|\s?그런\s?(?:거야|건데|거예요|거지|건가요?)|\s?그렇(?:지|죠|게\s?돼)|\s?그럴까)?|"
    r"이유(?:가|는)?\s?(?:뭐야|뭔데|뭐예요|뭐죠|뭘까)?|"
    r"(?:더|좀\s?더|조금\s?더)?\s?(?:자세히|자세하게|디테일하게|구체적으로|상세히|깊이|깊게)(?:\s?(?:좀\s?)?(?:말해|설명해|알려|얘기해)\s?(?:줘|주세요|줄래)?요?)?|"
    r"(?:더|좀\s?더|조금\s?더)\s?(?:말해|설명해|알려|얘기해)\s?(?:줘|주세요|줄래)?요?|"
    r"무슨\s?(?:말|소리)이?야|(?:잘\s?)?(?:모르겠어|이해가?\s?안\s?(?:돼|가|되네))요?|"
    r"그래서"
    r")\s*[?.!~…]*$"
)
_MORE = re.compile(
    r"다른\s?(?:이유|근거|점|건|거|것)|또\s?(?:다른|뭐|있|없|어떤)|더\s?(?:있|없|뭐)|"
    r"그거\s?말고|그것\s?말고|그\s?외|그\s?밖|그것뿐|그게\s?다|그게\s?전부"
)
_CHALLENGE = re.compile(
    r"괜찮(?!아\s?보)|상관\s?없|문제\s?(?:없|안\s?되)|안전한\s?(?:거|것)|거\s?아니|것\s?아니|거\s?아냐|"
    r"아닌가|아닌\s?거|잖아"
)
# 반문에 담긴 짐작. 부정이 붙은 말을 먼저 본다
_SEEMS_SAFE = re.compile(
    r"안\s?위험|위험(?:하지|하진|하지는)\s?않|위험\s?없|괜찮|안전|상관\s?없|문제\s?(?:없|안\s?되)"
)
_SEEMS_BAD = re.compile(
    r"안\s?괜찮|안전(?:하지|하진)\s?(?:않|못)|괜찮지\s?않|위험|불안|불리|나쁜|나쁘|안\s?좋|약점|약한|"
    r"문제|큰일|뚫리|뚫린|들어오|노려|노리|잡히|잃"
)
_NOT_SAFE = re.compile(r"안\s?괜찮|안전(?:하지|하진)\s?(?:않|못)|괜찮지\s?않")
_FILE = re.compile(r"(?<![a-zA-Z])([a-h])\s?(?:파일|줄)")
_BLOCKED = re.compile(r"막고|막혀|막아|막는|막았|가로막|가려")
_RESULT = re.compile(
    r"당장|그래서\s?(?:뭐|뭘|어떻|어떡|무슨|결국)|그러면\s?(?:어떻|어떡)|"
    r"어떻게\s?(?:공격|이용|노리|노려|뚫|활용|압박|들어|써|쓰)|어떻게\s?(?:돼|되는|될|되나|되죠|되지)|"
    r"노리(?:는|고)|노려|위협|계획|작전|전략|무슨\s?일이|뭘\s?잃|무엇을\s?잃|결국"
)
_OPTIONS = re.compile(r"(?:뭘|뭐|뭐를|무엇을)\s?할\s?수")
_SHOW = re.compile(r"보여\s?(?:줘|주세요|줄|달라)|예를\s?들|예시|시연")
_PROBLEM = re.compile(r"(?:뭐가|무슨|뭔)\s?문제")
_VALUE = re.compile(
    r"좋(?:은|아|다|을|지|죠)|나쁜|나빠|나쁘|안\s?좋|문제|중요|이득|이점|장점|단점|손해|유리|불리|약점|소용|"
    r"도움|위험|신경|상관|해야|필요"
)
_STANDING = re.compile(
    r"유리|불리|형세|우세|열세|앞서|앞선|뒤지|뒤져|밀리|밀려|이기고|지고\s?있|평가|점수|"
    r"누가\s?(?:더\s?)?(?:좋|나아|이겨|이길)|어느\s?(?:쪽|편)"
)
_CLAIMED = re.compile(r"다는|단\s?거|라는|란\s?거|다고|라고|다니|어디가|어디야|어디에|어디\?|어디\s?(?:있|인)|몇\s?(?:칸|개|점)|얼마나")
_MEANING = re.compile(
    r"뭐야|뭐예요|뭐에요|뭔데|뭔가요|뭐지|뭐죠|뭔지|뭐냐|뭐임|무엇|무슨\s?(?:뜻|의미|개념)|"
    r"의미|뜻이|뜻은|뜻을|개념|정의|이란|모르겠|몰라|설명해|알려\s?줘|가르쳐"
)
_STUCK = re.compile(r"못\s?(?:움직|가|나|나가)|안\s?움직|갈\s?(?:데|곳)")
_WEAK = re.compile(r"약[하한해점]|취약|문제|나쁘|나쁜|나빠|안\s?좋|못\s?지키")
_JUDGED = re.compile(r"별로|나쁜|나빠|안\s?좋|약해|약한|쓸모|답답|활약|좋은\s?(?:거|건)|잘\s?(?:있|하고)")
# 수를 가정하거나 가리키는 말. 형세가 아니라 그 수를 묻는 질문이다
_ABOUT_MOVE = re.compile(
    r"(?:이|그|저|방금|둔|무슨|어떤)\s?수(?![비순])|두면|둬도|가면|잡으면|옮기면|"
    r"(?:둘|갈|잡을|할)\s?수\s?(?:있|없)|안\s?돼|안\s?되"
)
# 방금 말한 수가 왜 좋은지, 다른 수보다 나은 점이 무엇인지 묻는 말. 수의 좌표는 말하지 않는다
_THAT_MOVE = r"(?:그|이|저|방금|둔|추천한|추천하신|추천해\s?준|보여\s?준|알려\s?준)\s?수(?![비순])"
_WHY_MOVE = re.compile(
    rf"{_THAT_MOVE}.*(?:왜|이유|까닭|(?:뭐|뭘|어디)가?\s?(?:그렇게\s?|더\s?)?(?:좋|나아|나은|낫))|"
    rf"(?:왜|이유|까닭).*{_THAT_MOVE}|"
    r"다른\s?수(?:들)?(?:보다|랑|와|하고).*(?:왜|뭐|뭘|어디|낫|나은|나아|다르|다른|달라|차이)|"
    r"다른\s?수(?:들)?(?:는|은|도|로|를|론)?\s?.*(?:왜|안\s?돼|안\s?되|차이)"
)
# 방금 수를 말한 뒤에만 그 수를 묻는 말로 본다
_WHY_THAT = re.compile(
    r"왜.*(?:최선|최고|추천|(?:제일|가장|더)\s?(?:좋|나은|낫|나아))|(?:최선|추천).*(?:왜|이유|까닭)|"
    r"왜\s?(?:그렇게|이렇게|거기|저기|여기|그리|이리|거길|여길)\S*\s?.*(?:두|둬|둔|둘|가|놓|옮)|"
    r"(?:뭐|뭘|어디)가?\s?(?:더\s?)?(?:나은|낫|나아|다르|다른|달라)|"
    r"^(?:그럼|근데|그런데|아니)?\s?(?:그|이)(?:게|건|거)\s?왜\s?(?:더\s?)?(?:좋|나은|낫|나아)"
)
# 꼭 그 수를 둬야 하는지, 다른 수도 되는지 묻는 말. 방금 수를 말한 뒤에만 그 수를 묻는 말로 본다
_ONLY_THAT = re.compile(
    r"꼭.*(?:해야|여야|둬야|두어야|가야|이어야|필요)|(?:해야|여야|둬야|두어야|가야)만|"
    r"(?:이|그|저)\s?(?:수|거|것)(?:밖에|뿐)|무조건.*(?:해야|여야|둬야|가야)|"
    r"(?:딴|다른)\s?(?:좋은\s?|괜찮은\s?)?(?:수|거|건|것|방법)(?:들)?(?:은|는|도|이|가|로|로는|를|을)?\s?"
    r"(?:안\s?돼|안\s?되|없|있|괜찮|좋|둬도|두면\s?안)"
)
_INSTEAD = re.compile(r"(?:은|는|도)\s?안\s?(?:돼|되)")
_DOUBT = re.compile(r"안\s?돼|안\s?되|안\s?좋|별로|나빠|나쁜|나쁘")
_WHY_BAD = re.compile(r"나빠|나쁜|나쁘|안\s?좋|별로|실수|잘못|블런더|문제")
_POINTING = re.compile(rf"^{_LEAD}(?:그|이)(?:게|거|건|것|점)|^(?:그|이)(?:게|거|건|것|점)")
_BOARD_WORD = re.compile(r"형세|국면|상황|(?<![가-힣])(?:백|흑)(?![가-힣]*수)")
_MINE = re.compile(r"(?<![가-힣])(?:내|제|나의|저의|우리)\s")


@dataclass(frozen=True)
class LayerQuestion:
    layer: Layer
    reason: str
    concept: ConceptId | None = None
    piece: PieceKind | None = None
    square: Square | None = None
    file: str | None = None  # 'e파일이 왜 문제야?'처럼 콕 집은 파일
    actor: Actor | None = None
    challenge: bool = False
    more: bool = False
    certain: bool = True
    # 좌표나 '캐슬링'이 들어 있어도 수를 묻는 말이 아니면 True
    overrides_move: bool = False


def read_question(request: RouterInput) -> LayerQuestion | None:
    """형세나 개념에 대한 질문이 아니면 None."""
    text = request.utterance_text.strip()
    if request.mode is SessionMode.PLAY and not speech.is_direct_question(text):
        return None  # 대국 중의 혼잣말에는 끼어들지 않는다
    if _BARE.match(text):
        return _bare(request)
    about_move = _ABOUT_MOVE.search(text) is not None
    if request.context_layer is not None and not about_move and _MORE.search(text):
        if find_concept(text) is None:
            return LayerQuestion(Layer.DIAGNOSIS, "다른 근거 요청", more=True)
    found = find_concept(text)
    concept, rest = found if found is not None else (None, text)
    asked = (
        _challenge(request, text, concept, about_move)
        or _result(request, text, concept, about_move)
        or _about_piece(request, text, concept, about_move)
        or _about_concept(text, concept, rest, about_move)
        or _about_standing(request, text, about_move)
        or _in_context(request, text, about_move)
    )
    file = named_file(text)
    if file is None or about_move or concept not in (None, *_FILE_CONCEPTS):
        return asked
    if asked is None and _WHY.search(text):
        asked = LayerQuestion(Layer.MEASURE, "파일 하나에 대한 질문")
    return replace(asked, file=file) if asked is not None else None


def is_bare(text: str) -> bool:
    """'왜?', '더 자세히'처럼 뜻이 직전 설명으로만 정해지는 말."""
    return _BARE.match(text.strip()) is not None


def asks_why(text: str) -> bool:
    """'왜 비숍을 e7로 둬야 해?'처럼 까닭을 묻는 말."""
    return _WHY.search(text) is not None or "까닭" in text


def doubts_move(text: str) -> bool:
    """'왜 d4는 안 돼?'처럼 그 수가 나쁘다고 짐작하며 묻는 말."""
    return asks_why(text) and _DOUBT.search(text) is not None


def asks_if_only(text: str) -> bool:
    """'꼭 이 수여야 해?', '다른 수는 안 돼?'처럼 다른 수도 되는지 묻는 말. 까닭을 묻는 말은 아니다."""
    return _ONLY_THAT.search(text) is not None and not asks_why(text)


def asks_about_told_move(text: str) -> bool:
    """수를 보여 준 뒤, 좌표로 말한 수를 그 수를 두기 전 판에서 읽어야 하는 말: '왜 d4는 안 돼?', 'd4는 안 돼?'"""
    return asks_why(text) or asks_if_only(text) or _INSTEAD.search(text) is not None


def asks_about_shown_move(request: RouterInput) -> bool:
    """방금 말한(또는 둔) 수가 왜 좋은지 묻는 말인가. 왜 나쁜지는 EXPLAIN_MISTAKE가 답한다."""
    text = request.utterance_text.strip()
    if request.recent_hand_move is not None and request.last_tool is None:
        return False  # 방금 손으로 옮긴 수를 묻는 말이다
    just_told = request.context_layer is None and request.last_tool in _ABOUT_ONE_MOVE
    if just_told and _BARE.match(text):
        return request.last_tool is not CoachTool.EXPLAIN_MOVE or request.move_concept is None
    if request.mode is SessionMode.PLAY and not (just_told or speech.is_direct_question(text)):
        return False
    if just_told and asks_if_only(text):
        return True
    if _WHY_BAD.search(text) or find_concept(text) is not None:
        return False
    if _WHY_MOVE.search(text):
        return True
    return just_told and _WHY_THAT.search(text) is not None and not _STANDING.search(text)


def fears_trouble(text: str) -> bool | None:
    """반문하는 사람이 위험하다고 짐작하면 True, 괜찮다고 짐작하면 False, 알 수 없으면 None."""
    if _SEEMS_SAFE.search(text) and not _NOT_SAFE.search(text):
        return False
    return True if _SEEMS_BAD.search(text) else None


def asks_meaning(text: str) -> bool:
    """'열린 파일이 뭐야?', '그게 무슨 뜻이야?'처럼 말뜻 자체를 되물었는가."""
    found = find_concept(text)
    rest = found[1] if found is not None else text
    named = found is not None or _POINTING.search(text) is not None
    return named and _MEANING.search(rest) is not None


def named_file(text: str) -> str | None:
    """'e파일이 왜 문제야?'처럼 콕 집은 파일."""
    found = _FILE.search(text)
    return found[1] if found is not None else None


def next_layer(layer: Layer) -> Layer:
    return Layer(min(layer + 1, Layer.CONSEQUENCE))


def _bare(request: RouterInput) -> LayerQuestion | None:
    if request.context_layer is not None:
        return LayerQuestion(
            next_layer(request.context_layer),
            "되물어서 다음 레이어로",
            concept=request.context_concept,
            more=request.context_layer is Layer.CONSEQUENCE,  # 더 내려갈 곳이 없으면 수순을 잇는다
        )
    if request.last_tool is CoachTool.EXPLAIN_MOVE and request.move_concept is not None:
        # 까닭까지 들었는데 또 물었다. 그 까닭이 왜 중요한지, 한 단계 아래의 부가 설명이다
        return LayerQuestion(
            Layer.VALUE, "수의 까닭이 왜 중요한지 되물음", concept=request.move_concept
        )
    if request.mode is SessionMode.PLAY or request.recent_hand_move is not None:
        return None
    if request.last_tool in _DEMOS:
        return None  # 방금 보여 준 수를 묻는 말이다
    return LayerQuestion(Layer.DIAGNOSIS, "설명 없이 이유를 물음", certain=False)


def _challenge(
    request: RouterInput, text: str, concept: ConceptId | None, about_move: bool
) -> LayerQuestion | None:
    if not _CHALLENGE.search(text) or _WHY.search(text):
        return None
    if _BLOCKED.search(text) and concept in _FILE_CONCEPTS and not about_move:
        concept = ConceptId.BLOCKED_OPEN_FILE
    if concept is None and not about_move:
        concept = request.context_concept
    if concept is None or (about_move and concept is ConceptId.UNCASTLED_KING):
        return None
    return LayerQuestion(Layer.VALUE, "설명에 대한 반문", concept=concept, challenge=True)


def _result(
    request: RouterInput, text: str, concept: ConceptId | None, about_move: bool
) -> LayerQuestion | None:
    options = _OPTIONS.search(text) is not None  # '흑은 뭘 할 수 있어?'
    if (about_move and not options) or speech.squares_in(text):
        return None
    problem = _PROBLEM.search(text) is not None and concept is None
    shown = request.context_layer is not None and _SHOW.search(text) is not None
    if not (_RESULT.search(text) or problem or options or shown):
        return None
    if request.context_layer is None and request.last_tool in _DEMOS:
        return None  # 방금 보여 준 수의 결과를 묻는 말이다
    if request.mode is SessionMode.PLAY and not (problem or speech.is_direct_question(text)):
        return None
    return LayerQuestion(
        Layer.CONSEQUENCE,
        "결과 질문",
        concept=concept if concept is not None else request.context_concept,
        actor=_actor(text),
    )


def _about_piece(
    request: RouterInput, text: str, concept: ConceptId | None, about_move: bool
) -> LayerQuestion | None:
    """'내 비숍이 왜 못 움직여?', 'd6 비숍은 왜 좋아?'처럼 기물을 콕 집은 질문."""
    if about_move or concept not in (None, ConceptId.PIECE_ACTIVITY, ConceptId.TRAPPED_PIECE):
        return None
    judged = _JUDGED.search(text) is not None and speech.is_question(text)
    if not (judged or _WHY.search(text) or _STUCK.search(text)):
        return None
    kind, squares = speech.piece_in(text), speech.squares_in(text)
    if kind is None or kind == chess.KING or len(squares) > 1:
        return None
    if kind == chess.PAWN and not _WEAK.search(text):
        return None  # 폰은 '왜 약해?'라고 물을 때만 그 폰의 약점을 찾아 답한다
    if request.recent_hand_move is not None and speech.is_deictic(text):
        return None  # 방금 옮긴 수를 가리키는 말이다
    square = next(iter(squares), None)
    if square is not None:
        board = chess.Board(request.current_board_fen)
        if board.piece_type_at(chess.parse_square(square)) != kind:
            return None  # 그 칸으로 두는 수를 묻는 말이다
    side = re.search(r"(?<![가-힣])(백|흑)(?=의|이|은|\s|나|비|룩|퀸)", text)
    actor = _actor(text)
    if side is not None:
        white = side[1] == "백"
        actor = Actor.ME if white == (request.user_side.value == "white") else Actor.OPPONENT
    return LayerQuestion(
        Layer.MEASURE,
        "기물 하나에 대한 질문",
        piece=kind_of(kind),
        square=square,
        actor=actor,
        overrides_move=square is not None,
    )


def _about_concept(
    text: str, concept: ConceptId | None, rest: str, about_move: bool
) -> LayerQuestion | None:
    if concept is None:
        return None
    meaning = _MEANING.search(rest) is not None
    if about_move and not meaning:
        return None
    # '캐슬링'은 수의 이름이기도 하다. 왜 하는지 물으면 그 수가 아니라 개념을 묻는 말이다.
    idea = meaning or (_WHY.search(text) is not None and not speech.squares_in(text))
    if _VALUE.search(rest) and not _CLAIMED.search(rest):
        return LayerQuestion(
            Layer.VALUE, "개념이 왜 중요한지 질문", concept=concept, overrides_move=idea
        )
    if meaning or _WHY.search(text) or _CLAIMED.search(rest):
        return LayerQuestion(
            Layer.MEASURE, "개념의 측정 기준 질문", concept=concept, overrides_move=idea
        )
    if speech.is_question(text):
        return LayerQuestion(
            Layer.MEASURE, "개념을 언급한 질문", concept=concept, certain=False
        )
    return None


def _about_standing(
    request: RouterInput, text: str, about_move: bool
) -> LayerQuestion | None:
    """누가 왜 유리한지 묻는 말. 진단을 막 들은 뒤라면 근거를 더 파고드는 말로 본다."""
    if about_move or not _STANDING.search(text) or not speech.is_question(text):
        return None
    why = _WHY.search(text) is not None
    if why and request.context_layer is not None:
        if request.context_layer is Layer.DIAGNOSIS:
            return LayerQuestion(
                Layer.MEASURE, "진단에 이어 근거를 물음", concept=request.context_concept
            )
        if _POINTING.search(text) and "형세" not in text:
            return LayerQuestion(
                Layer.VALUE, "방금 말한 근거가 왜 문제인지 질문", concept=request.context_concept
            )
    return LayerQuestion(Layer.DIAGNOSIS, "형세 진단 질문")


def _in_context(
    request: RouterInput, text: str, about_move: bool
) -> LayerQuestion | None:
    """방금 한 설명을 이어서 묻는 말."""
    layer = request.context_layer
    if layer is None or about_move:
        return None
    if request.recent_hand_move is not None and speech.is_deictic(text):
        if not _BOARD_WORD.search(text):
            return None  # 방금 옮긴 수를 가리키는 말이다
    concept = request.context_concept
    if _CLAIMED.search(text) or (_POINTING.search(text) and _MEANING.search(text)):
        return LayerQuestion(Layer.MEASURE, "방금 말한 근거의 측정 질문", concept=concept)
    if _VALUE.search(text) and speech.is_question(text):
        return LayerQuestion(
            Layer.VALUE, "방금 말한 근거가 왜 문제인지 질문", concept=concept
        )
    if _WHY.search(text):
        return LayerQuestion(next_layer(layer), "이어진 이유 질문", concept=concept, certain=False)
    return None


def _actor(text: str) -> Actor | None:
    if speech.mentions_opponent(text):
        return Actor.OPPONENT
    if speech.mentions_me(text) or _MINE.search(text):
        return Actor.ME
    return None
