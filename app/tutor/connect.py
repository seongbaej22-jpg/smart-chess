"""환경변수로 2층의 모델을 고른다.

    TUTOR=off      2층을 쓰지 않는다(기본)
    TUTOR=fake     키 없이 흐름만 돌려 보는 가짜 모델
    TUTOR=claude   키는 ANTHROPIC_API_KEY 또는 `ant auth login`. 모델의 기본값이 있다
    TUTOR=openai   키는 OPENAI_API_KEY, 모델은 TUTOR_MODEL
    TUTOR=gemini   키는 GEMINI_API_KEY, 모델은 TUTOR_MODEL
    TUTOR=compatible   OpenAI 호환 서버. TUTOR_BASE_URL, TUTOR_MODEL, 필요하면 TUTOR_API_KEY
    TUTOR_EFFORT   생각하는 깊이(low, medium, high 등). 정하면 어느 모델에나 보낸다

키는 화면이나 기록에 내보내지 않는다.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field

from app.analyzer.stockfish_engine import StockfishEngine
from app.tutor.fake import FakeModel
from app.tutor.models import TutorError, TutorModel
from app.tutor.openai_model import OpenAiModel
from app.tutor.tutor import Guide, Tutor, TutorConfig

logger = logging.getLogger(__name__)

_EFFORT = "low"  # 사실은 엔진이 알려 주므로 기다림을 줄이는 쪽을 골랐다

# 회사마다 주소와 키를 읽을 환경변수
_COMPATIBLE = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
}


@dataclass(frozen=True)
class TutorSettings:
    kind: str = "off"
    model: str = ""
    base_url: str = ""
    effort: str = ""  # 모델이 생각하는 깊이. 비우면 Claude와 Gemini는 low, 다른 모델은 그 모델의 기본값
    fake_delay_s: float = 0.0
    api_key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls) -> TutorSettings:
        kind = os.environ.get("TUTOR", "off").strip().lower()
        key_name = _COMPATIBLE[kind][1] if kind in _COMPATIBLE else "TUTOR_API_KEY"
        return cls(
            kind=kind,
            model=os.environ.get("TUTOR_MODEL", "").strip(),
            base_url=os.environ.get("TUTOR_BASE_URL", "").strip(),
            effort=os.environ.get("TUTOR_EFFORT", "").strip(),
            fake_delay_s=0.8,
            api_key=os.environ.get(key_name, "").strip(),
        )


def connect(
    settings: TutorSettings,
    engine: StockfishEngine,
    depth: int | None = None,
    *,
    config: TutorConfig | None = None,
    guide: Guide | None = None,
) -> tuple[Tutor | None, str | None]:
    """2층과, 켜지 못했으면 그 까닭. 2층이 없어도 체스판은 1층만으로 동작한다."""
    if settings.kind in ("", "off"):
        return None, None
    try:
        model = _model(settings)
    except TutorError as exc:
        logger.warning("2층을 켜지 못했습니다: %s", exc)
        return None, str(exc)
    return Tutor(model, engine, config or TutorConfig(depth=depth), guide), None


def _model(settings: TutorSettings) -> TutorModel:
    builders: dict[str, Callable[[TutorSettings], TutorModel]] = {
        "fake": lambda s: FakeModel(s.fake_delay_s),
        "claude": _claude,
        "openai": _compatible,
        "gemini": _compatible,
        "compatible": _compatible,
    }
    if settings.kind not in builders:
        raise TutorError(f"TUTOR 값을 알 수 없습니다: {settings.kind}")
    return builders[settings.kind](settings)


def _claude(settings: TutorSettings) -> TutorModel:
    try:
        from app.tutor.claude_model import DEFAULT_MODEL, ClaudeModel
    except ImportError as exc:
        raise TutorError('anthropic 패키지가 없습니다. pip install -e ".[claude]"로 설치하세요.') from exc
    return ClaudeModel(settings.model or DEFAULT_MODEL, effort=settings.effort or _EFFORT)


def _compatible(settings: TutorSettings) -> TutorModel:
    address, key_name = _COMPATIBLE.get(settings.kind, ("", ""))
    address = settings.base_url or address
    if not settings.model:
        raise TutorError("TUTOR_MODEL에 모델 이름을 적어 주세요.")
    if not address:
        raise TutorError("TUTOR_BASE_URL에 서버 주소를 적어 주세요.")
    if key_name and not settings.api_key:
        raise TutorError(f"환경변수 {key_name}가 비어 있습니다.")
    effort = settings.effort or (_EFFORT if settings.kind == "gemini" else "")  # 받지 않는 모델도 있어 정했을 때만 보낸다
    return OpenAiModel(settings.model, address, settings.api_key, effort=effort)
