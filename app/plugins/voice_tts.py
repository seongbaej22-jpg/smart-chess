"""음성 출력 인터페이스와 테스트용 구현."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod


class SpeechOutput(ABC):
    @abstractmethod
    async def speak(self, text: str) -> None:
        """재생이 완전히 끝난 뒤 반환한다. 취소되면 즉시 소리를 멈춰야 한다."""


class MockSpeech(SpeechOutput):
    """글자 수에 비례해 기다리기만 하는 TTS."""

    def __init__(self, chars_per_second: float = 7.0, time_scale: float = 1.0) -> None:
        self._chars_per_second = chars_per_second
        self._time_scale = time_scale
        self.spoken: list[str] = []

    async def speak(self, text: str) -> None:
        await asyncio.sleep(len(text) / self._chars_per_second * self._time_scale)
        self.spoken.append(text)
