"""저장소 루트를 찾을 수 있게 해, `pytest experiments/search_lab/harness`만으로도 돌아가게 한다."""

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[3])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
