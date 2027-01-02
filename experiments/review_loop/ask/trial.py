"""진짜 모델에 정해 둔 말을 차례로 물어 보고, 알아들은 주장과 답을 모두 남긴다.

    python -m experiments.review_loop.ask.trial --out trial.json [--model gemini-4-argon] [--only c6]

묻는 말은 사용자가 평가하며 남긴 물음과, 말투를 일부러 바꾼 반문이다. 부를 때마다 모델의 사용량이 든다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from app.tutor.models import TutorError
from experiments.review_loop.ask.room import SPOTS, Room, settings
from experiments.review_loop.ask.talk import STORE
from experiments.review_loop.engine import RememberingEngine

# 판마다 이어지는 대화. 앞의 수는 그 판에서 두어 본 수다
TALKS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "c6": (("a6a5", "d1c2", "e8g8"), (
        "여기서 그냥 퀸으로 c6 먹어버리면 되는 거 아니야?",
        "비숍이 a6으로 나오는 게 왜 그렇게 싫은 건데? 룩만 옆으로 피하면 되잖아",
        "아 그럼 룩을 먼저 c1로 보내두고 나중에 먹겠다는 거지?",
        "솔직히 난 공간 좀 넓히려고 b4로 밀고 싶은데 그건 어때",
    )),
    "late": ((), (
        "이 판은 백이 왜 좋은 거야? 기물 수는 같잖아",
        "흑이 그냥 캐슬링하면 끝나는 거 아니야?",
        "나는 나이트를 쫓아내려고 b4 생각했거든. 왜 안 통해?",
        "그러면 d4로 먼저 밀어야 되는 거 아냐?",
    )),
    "file": ((), (
        "주도권을 잡으려면 뭘 해야 해?",
        "나이트를 e5에 딱 박아두면 못 쫓아내지 않아?",
        "그게 왜 좋은 건데? 거기 있으면 뭐가 달라져?",
    )),
}  # fmt: skip


async def talk(name: str, told: argparse.Namespace) -> list[dict[str, Any]]:
    moves, lines = TALKS[name]
    found = []
    async with RememberingEngine(told.store.with_name(f"{told.store.stem}-{name}.sqlite")) as engine:
        room = Room(engine, settings(told.model))
        room.open(SPOTS[name].fen, SPOTS[name].side)
        for uci in moves:
            room.play(uci)
        for text in lines:
            started = time.perf_counter()
            try:
                entry = await room.ask(text)
                entry = {"talk": name, "q": text, "a": " ".join(s["say"] for s in entry["steps"]), "moves": [[f["move"] for f in s["frames"][1:]] for s in entry["steps"]], "claims": entry["claims"], "sent_back": entry["sent_back"], "cost": entry["cost"]}
            except TutorError as exc:
                cause = exc.__cause__
                answer = getattr(cause, "response", None)
                entry = {"talk": name, "q": text, "error": str(exc), "detail": answer.text[:600] if answer is not None else type(cause).__name__, "seconds": round(time.perf_counter() - started, 1)}
            found.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
        if room.tutor is not None:
            await room.tutor.close()
    return found


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="")
    parser.add_argument("--only", choices=sorted(TALKS))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--store", type=Path, default=STORE)
    told = parser.parse_args()
    found = []
    for name in [told.only] if told.only else list(TALKS):
        found += await talk(name, told)
    if told.out:
        told.out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(_main())
