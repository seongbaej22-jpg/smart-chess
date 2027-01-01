"""봉인용 문항을 여는 곳. 한 번 쓴 벌은 다시 열지 않는다."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from evals_cause.score import Bundle
from evals_cause.vault import unseal

HERE = Path(__file__).parent
SEALED, LEDGER = HERE / "sealed.txt", HERE / "sealed_runs.jsonl"


def open_sealed(key: Path) -> tuple[Bundle, str]:
    text = SEALED.read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode()).hexdigest()
    used = [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines()] if LEDGER.exists() else []
    if any(run["sha"] == sha for run in used):
        raise SystemExit("이 봉인용은 이미 썼습니다. 새 국면으로 다시 만들어 주세요.")
    return Bundle.model_validate_json(unseal(text, key.read_text(encoding="utf-8"))), sha
