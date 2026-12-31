# 자원 점검표

2026-12-31에 클라우드 작업 환경(리눅스, Intel Xeon 2.10GHz, Python 3.13.18, Stockfish 16)에서 확인했습니다.
없는 자원을 난수나 가짜 값으로 채운 곳은 없습니다. 신경망 파일을 못 찾으면 `NnueUnavailable`을 내고 멈추며, 이 동작은
테스트로 확인합니다.

## 한눈에 보기

| 자원 | 코드 | 상태 | 확인한 방법 |
|---|---|---|---|
| Stockfish 탐색: 점수, 14수까지의 수순, 한 수 쉬기, MultiPV | `resources/sf_nnue.py` | 동작 | 심판의 엔진 창구를 그대로 씀 |
| Stockfish `eval` 표(고전 항목과 신경망 기물 값) | `resources/sf_nnue.py`의 `UciEval` | 동작. 점검과 검산에만 씀 | Stockfish 16에서 읽음 |
| 신경망 표: 기물-칸 PSQT, 기물을 뺀 점수 차이, 킹 날개 비대칭, 폰 쌍 | `resources/nnue_lut.py` | 동작 | 무작위 60판에서 `eval` 표와 1.1cp 안에서 일치 |
| WhiteBox 표(NNUE-WhiteBox) | 없음 | **없음** | 작업 환경과 사용자 PC 모두에 파일이 없음 |
| 고전 평가(HCE) | `resources/classical_hce.py` | 동작. python-chess로 새로 씀 | Stockfish 16의 고전 점수와 상관 0.93, 신경망 점수와 0.91(150판) |
| 판 위의 물리: TargetPressure, KingEscapeMap, DirtySquares | `resources/symbolic_physics.py` | 동작 | python-chess의 합법 수, 공격 목록과 비교 |
| 비용 계측 | `resources/budget.py`의 `ResourceBudgetTracker` | 동작 | 심판이 센 호출 수와 일치 |

신경망 표는 WhiteBox의 표가 아닙니다. Stockfish 16 실행 파일 안에 든 가중치(`nn-5af11540bbfe.nnue`, 40,119,326바이트)를
꺼내 같은 종류의 값을 직접 계산한 것입니다. 파일의 SHA-256 앞 12자리가 이름과 맞을 때만 씁니다.

## 자원별 호출 속도

아무 수나 둔 100판에서 쟀습니다. 다시 재는 명령은 `python -m experiments.search_lab.resources.measure`입니다.

| 부르는 것 | 평균 ms | p95 ms |
|---|---:|---:|
| 신경망 표: 정적 점수 한 번 | 0.188 | 0.317 |
| 신경망 표: 모든 기물의 몫 | 0.553 | 0.656 |
| 신경망 표: 기물-칸 PSQT 한 칸 | 0.011 | 0.015 |
| 신경망 표: 킹 날개 비대칭 한 칸 | 0.001 | 0.002 |
| 신경망 표: 폰 쌍 하나 | 0.418 | 0.598 |
| 고전 평가: 항목 9개 | 0.218 | 0.313 |
| TargetPressure: 64칸 전부 | 0.651 | 0.886 |
| KingEscapeMap: 양쪽 킹 | 0.022 | 0.031 |
| DirtySquares | 0.014 | 0.020 |
| 폰 구조 약점: 양쪽 | 0.062 | 0.098 |
| Stockfish 깊이 8 | 12.6 | 19.9 |
| Stockfish 깊이 10 | 21.5 | 44.3 |
| Stockfish 깊이 12 | 42.1 | 109.6 |
| Stockfish 깊이 14 | 96.6 | 216.7 |
| Stockfish 깊이 12, MultiPV 2 | 87.7 | 222.9 |
| Stockfish 한 수 쉬기, 깊이 8 | 12.8 | 19.7 |
| Stockfish `eval` 표 | 1.2 | 1.5 |

- Stockfish 한 번이 파이썬 자원 전부를 합친 것보다 수십 배 비쌉니다. 그래서 비용을 줄이는 길은 엔진 호출을 아끼는 것입니다.
- 신경망 표는 처음 한 번 압축을 푸는 데 약 2~5초가 들고, 그 뒤에는 저장해 둔 파일을 1ms 안팎에 엽니다.
- 이 시간은 라즈베리파이 5에서 잰 것이 아닙니다. 최적화할 때는 파이가 이 컴퓨터보다 4배 느리다고 가정했습니다.

## 사용자 PC(Windows)에서 달라지는 점

| 항목 | 작업 환경 | 사용자 PC |
|---|---|---|
| Stockfish | 16 | 19만 있음 |
| `eval` 명령의 고전 항목과 기물 값 | 나옴 | 나오지 않음(전체 점수만) |
| 엔진 안의 신경망 | `nn-5af11540bbfe`(읽을 수 있음) | `nn-1a298aa575a0`(구조가 달라 읽지 않음) |
| numpy, optuna | 있음 | 없음 |

**1위로 고른 설정은 numpy도 신경망 파일도 쓰지 않습니다.** 따라서 PC에 더 설치할 파이썬 패키지는 없습니다. numpy는 R3, R4, R5와
최적화기를 돌릴 때만, optuna는 최적화기를 돌릴 때만 필요합니다.

## 받아야 하는 외부 파일

| 파일 | 왜 필요한가 | 받는 곳 |
|---|---|---|
| Stockfish 16(Windows용) | 문제은행의 정답과 dev 점수가 이 버전으로 만들어짐. 최종 채점을 같은 조건에서 하려면 필요 | https://github.com/official-stockfish/Stockfish/releases/tag/sf_16 |
| `nn-5af11540bbfe.nnue`(약 40MB) | Stockfish 16 없이 R3, R4, R5를 돌릴 때만 필요 | `python -m experiments.search_lab.resources.nnue_lut --fetch` (작업 환경의 네트워크에서 막혀 내려받기는 시험하지 못함) |
| NNUE-WhiteBox 표 | 이번 결과에는 필요 없음. 공개된 배포 파일도 확인하지 못함 | 없음 |
