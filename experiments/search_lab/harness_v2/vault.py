"""validation과 holdout을 봉인하고 연다. 표준 라이브러리만 쓴다.

봉인의 목적은 전략을 만드는 쪽이 저장소를 읽다가 문항을 보게 되는 일을 막는 것이다. 열쇠는 저장소, 기록, 결과 파일
어디에도 적지 않는다. SHAKE-256으로 만든 난수열을 내용에 덧입히고, 열쇠나 내용이 다르면 HMAC으로 알아챈다.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from base64 import b64decode, b64encode

HEADER = "search-lab-sealed-v1"
NONCE, TAG = 16, 32


class WrongKey(ValueError):
    pass


def new_key() -> str:
    return secrets.token_hex(32)


def seal(text: str, key: str) -> str:
    nonce = secrets.token_bytes(NONCE)
    body = _mask(text.encode(), key, nonce)
    packed = b64encode(nonce + _tag(key, nonce + body) + body).decode()
    lines = [packed[i : i + 100] for i in range(0, len(packed), 100)]
    return "\n".join([HEADER, *lines]) + "\n"


def unseal(sealed: str, key: str) -> str:
    header, _, packed = sealed.replace("\r", "").partition("\n")
    if header != HEADER:
        raise ValueError("봉인된 파일이 아닙니다.")
    raw = b64decode(packed.replace("\n", ""))
    nonce, tag, body = raw[:NONCE], raw[NONCE : NONCE + TAG], raw[NONCE + TAG :]
    if not hmac.compare_digest(tag, _tag(key, nonce + body)):
        raise WrongKey("열쇠가 다르거나 봉인된 파일이 바뀌었습니다.")
    return _mask(body, key, nonce).decode()


def _part(key: str, use: bytes) -> bytes:
    return hashlib.sha256(use + key.strip().encode()).digest()


def _mask(data: bytes, key: str, nonce: bytes) -> bytes:
    stream = hashlib.shake_256(_part(key, b"mask:") + nonce).digest(len(data))
    return bytes(a ^ b for a, b in zip(data, stream, strict=True))


def _tag(key: str, data: bytes) -> bytes:
    return hmac.new(_part(key, b"tag:"), data, hashlib.sha256).digest()
