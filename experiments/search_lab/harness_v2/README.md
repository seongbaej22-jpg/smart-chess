# 분석 전략 평가 엔진 2판 (심판)

1판(`harness/`)은 사용자가 고정한 그대로 둡니다. 2판은 **채점 규칙과 계약(`harness/schema.py`)을 1판에서 그대로 가져다
쓰고**, 문제은행을 세 묶음으로 늘려 전략을 고치는 루프에서 여러 번 채점할 수 있게 한 것입니다. 전략과 루프는 여기
없습니다.

## 세 묶음

| 묶음 | 쓰는 때 | 돌려주는 것 | 파일 |
|---|---|---|---|
| dev | 매번 | 문항별 결과와 틀린 까닭 | `datasets/dev.json` |
| validation | 좋아진 후보만 가끔. 라운드마다 20번까지 | 총점, 통과 여부, 예산 | `datasets/validation.sealed` |
| holdout | 라운드 끝에 한 번 | 총점과 유형별 점수 | `datasets/holdout.sealed` |

문항 수는 `datasets/manifest.json`에 있습니다. dev의 문항은 id의 앞머리로 어디에서 왔는지 알 수 있습니다.

| 앞머리 | 문항 | 온 곳 |
|---|---:|---|
| 없음 (`A01` 등) | 85 | 1판. 이미 쓴 1판의 holdout도 들어 있음 |
| `r1-` | 35 | validation, holdout과 함께 찾아 무작위로 나눈 문항 |
| `r1b-` | 124 | 라운드 도중에 dev에만 더한 문항. B와 C를 찾은 대국이 validation과 다름 |
| `r1c-`, `r1d-` | 97, 95 | 라운드 도중에 dev에만 더한 문항. validation과 같은 비율의 대국에서 찾음 |

`normalized_score`는 모두 맞혔을 때의 점수(A·B·C 5점, D 3점)를 1로 본 값입니다. validation과 holdout은 네 유형의 수가
같아서 늘 기권하는 전략이 0입니다. **dev는 D가 적어서 늘 기권하면 0보다 조금 낮습니다(-0.14).** 그래서 dev의 값과
validation의 값을 그대로 견주면 안 되고, 견주려면 유형별 정확도에 같은 비중을 두어 다시 계산합니다.

## 전략을 만드는 쪽

```
python -m experiments.search_lab.harness_v2.run_eval \
    --strategy my.module:MyStrategy --split dev --params-json '{}' --out result.json
```

validation은 열쇠를 환경 변수로 넣어야 열립니다.

```
SEARCH_LAB_VALIDATION_KEY=<열쇠> python -m experiments.search_lab.harness_v2.run_eval \
    --strategy my.module:MyStrategy --split validation --out validation.json
```

holdout은 심판을 맡은 쪽이 라운드 끝에 `SEARCH_LAB_HOLDOUT_KEY`와 `--split holdout --allow-holdout`으로 한 번 실행합니다.

- `metrics.passed`는 정규화 점수 0.5 이상, 틀린 해설 5% 이하, 환각과 예외 0건, `passes_rpi5`를 모두 지켰을 때만
  참입니다. 틀린 해설 하나(-15)는 맞힌 해설 하나(+5)보다 20점 낮으므로, 몇십 점 차이는 문항 한두 개 차이입니다.
- validation은 60문항이라 점수에 우연이 크게 섞입니다. R6의 문항별 점수로 어림하면 총점의 표준오차가 약 45점(정규화
  0.17)입니다. holdout은 120문항이라 정규화 0.12쯤입니다.
  두 전략의 차이가 수십 점이면 어느 쪽이 나은지 말할 수 없습니다.
- 실행할 때마다 `runs.jsonl`에 시각, 전략, 설정, 총점을 적습니다. 이 파일도 함께 커밋해 주세요. 점수를 볼 때마다
  그 묶음에 조금씩 맞춰지므로 20번이 넘으면 새 라운드가 필요합니다.
- 열쇠는 저장소, 기록, 메모에 적지 않습니다. 전략을 불러오기 전에 채점기가 환경 변수에서 지웁니다.
- 전략은 채점받는 동안 국면을 볼 수밖에 없습니다. validation에서는 국면별 기록이나 캐시를 디스크에 남기지 않습니다.
- 읽지 않는 파일은 1판과 같습니다: `harness/proofs.py`, `harness/validate_dataset.py`, 그리고 2판의 `mine.py`,
  `build.py`, `second_opinion.py`.
- `dataset_sha256`, `judge_sha256`, `engine`이 다른 점수끼리는 견주지 않습니다.

봉인은 저장소를 읽다가 문항을 보게 되는 일을 막는 장치입니다. 열쇠를 가진 쪽이 일부러 여는 것까지 막지는 못합니다.

## 새 라운드의 문항 만들기

후보(`--pool`)와 열쇠(`--keys`)는 저장소 밖의 폴더에만 둘 수 있습니다. 저장소 안의 폴더를 주면 거부합니다.

```
B=experiments.search_lab.harness_v2.build
# 1. 자체 대국에서 후보를 찾습니다. 유형마다 대략 코어 하나로 1~3분에 하나씩 나옵니다
M=experiments.search_lab.harness_v2.mine
python -m $M --kinds tactical_forcing complex_pressure deep_trap_abstain --seconds 1800 --workers 2 --pool <P>
python -m $M --games rated --kinds quiet_positional complex_pressure --seconds 1800 --workers 2 --pool <P>
# 2. 이미 쓴 holdout을 꺼내고, 지난 문항과 새 후보를 다른 버전의 Stockfish로도 확인합니다
D=experiments/search_lab/harness_v2/datasets/dev.json
python -m $B open --split holdout --keys <지난 K> --out <P>/used.json
python -m $B check --pool <P> --engine <다른 버전의 실행 파일> --carry $D <P>/used.json
# 3. 정답이 같은 것만 세 묶음으로 나누고 봉인합니다. 유형마다 dev, validation, holdout의 문항 수를 적습니다
python -m $B deal --pool <P> --keys <새 K> --prefix r2 --sizes 45 15 15 --carry $D <P>/used.json
# 4. 세 묶음을 처음부터 다시 검증하고, 오류가 없으면 manifest.json을 적습니다
python -m $B verify --keys <새 K>
```

라운드 도중에 연습 문항만 더 필요하면 2번까지 한 다음 `extend`로 dev만 늘리고 `verify`를 실행합니다. 봉인된 파일과
해시는 바뀌지 않습니다. `--add`에는 A, B, C, D의 순서로 더할 문항 수를 적습니다.

```
python -m $B extend --pool <P> --keys <K> --prefix r1b --add 40 40 40 10
```

봉인된 묶음도 아직 한 번도 실행하지 않았으면 `--split holdout`을 붙여 같은 열쇠로 늘릴 수 있습니다. 이미 실행한 묶음은
점수를 보고 문항을 바꾸는 셈이 되므로 거부합니다.

### 문항을 찾은 방식

대국을 두는 방식에 따라 문항의 성질이 조금 다릅니다. `slips`는 최선과 조금 다른 수를 섞어 두는 대국이고, `rated`는
실력을 1350~2800으로 낮춘 Stockfish끼리 두는 대국입니다. 숫자는 `rated`에서 찾은 문항의 비율입니다.

| 문항 | A | B | C | D |
|---|---:|---:|---:|---:|
| validation, holdout, `r1-` | 2% | 79% | 46% | 0% |
| `r1b-` | 3% | 5% | 10% | 0% |
| `r1c-` | 0% | 76% | 52% | 0% |
| `r1d-` | 0% | 77% | 50% | 없음 |
| holdout에 나중에 더한 60문항 | 0% | 80% | 47% | 0% |

`r1b-`의 B는 기물이 같게 유지되도록 실수의 크기를 줄인 `slips` 대국에서 찾았습니다. 그래서 `r1b-`의 점수는
validation보다 쉽거나 어려울 수 있고, validation과 견줄 때는 `r1-`, `r1c-`, `r1d-`를 씁니다. 다만 봉인된 B의 일부는 1판의
문항을 고르고 남은 대국에서 나와, 방식을 맞춘 `r1c-`와 `r1d-`의 B보다도 조금 더 까다로울 수 있습니다.

- 유형의 조건과 라벨 규칙은 1판과 같습니다(깊이 22, `harness/README.md`의 표).
- 한 대국에서는 한 문항만 뽑고, 기물 배치가 네 칸 이하로만 다른 국면은 같은 문항으로 보고 버립니다.
- 다른 버전의 수순으로 정답을 새로 만들어 저장된 정답지로 채점했을 때 맞아야 통과입니다. 함정은 다른 버전으로 보아도
  0.5폰 이상 기울고, 짧은 이득이나 증명되는 결과가 없어야 합니다.
- 눈으로 보고 맞지 않는 후보는 3번 전에 `build reject --pool <P> --fen "..." --why "..."`로 뺍니다.
- 난수의 씨앗은 어디에도 남기지 않습니다. 씨앗이 있으면 봉인한 문항을 다시 만들 수 있기 때문입니다.
- 라벨은 규칙과 엔진이 만든 것입니다. 체스를 잘 아는 사람의 검토는 아직 받지 않았습니다.

## 1라운드의 최종 결과

R7(`claude/search-lab-strategies`의 a4b1975)을 holdout 120문항으로 한 번 채점했습니다. 총점 306/540, 정규화 0.567, 틀린
해설 6개(5.0%), 환각 0개로 통과입니다. 정규화 점수의 표준오차는 약 0.09이고, 틀린 해설은 기준에 꼭 걸려 있어 하나만 더
있었으면 미달입니다. 전체 값은 `results/round1_holdout.json`에 있습니다. 이 holdout은 이제 썼으므로 다음 라운드에는 새
문항이 필요합니다.

## 심판 자체의 시험

```
pytest experiments/search_lab/harness_v2
mypy --strict -p experiments.search_lab.harness_v2
```
