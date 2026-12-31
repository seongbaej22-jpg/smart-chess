# 분석 전략 평가 엔진 (심판)

분석 전략을 같은 문제, 같은 규칙, 같은 예산으로 견주기 위한 심판입니다. 전략과 탐색 루프는 여기 없습니다.
`app/`과 `evals/`를 가져다 쓰지 않으며, python-chess와 Stockfish만으로 판정합니다.

## 전략을 만드는 쪽

**`schema.py`만 읽으면 됩니다.** `name`과 `analyze(fen, resources, params)`가 있는 클래스를 만들고 dev로 채점합니다.

```
python -m experiments.search_lab.harness.run_eval \
    --strategy my.module:MyStrategy --split dev --params-json '{}' --out result.json
```

지켜 주세요. 어기면 점수가 뜻을 잃습니다. 코드로는 막지 못하는 약속입니다.

- 전략 코드에서 `datasets/`, `dataset.py`, `proofs.py`, `validate_dataset.py`를 읽지 않습니다. `proofs.py`는 정답을
  만드는 규칙이라서, 베끼면 정답지를 베끼는 것과 같습니다.
- Stockfish는 `resources.analyse`로만 부릅니다. 따로 띄우면 호출 수를 잴 수 없습니다.
- `holdout`은 전략을 확정한 뒤 한 번만 실행합니다. `--allow-holdout`을 함께 넘겨야 돌아가고, 문항별 결과는 남기지
  않습니다.
- 두 결과를 견줄 때는 `dataset_sha256`, `judge_sha256`, `engine`이 같은지 먼저 봅니다.

## 점수

| 정답 | 전략의 답 | 점수 |
|---|---|---:|
| 설명 가능 (A·B·C) | 사실이 모두 맞고 타깃, 범인 기물, 결과가 적중 | +5 |
| 기권 (D) | `dynamic_line_only` | +3 |
| 설명 가능 (A·B·C) | `dynamic_line_only` | -1 |
| 모두 | 거짓 사실(기권해도 마찬가지), 틀린 타깃·범인·결과, 비어 있는 해설, D의 억지 해설, 예외 | -15 |

적중은 타깃, 범인 기물, 결과마다 따로 보며, 적은 것 중 하나 이상이면서 절반 이상이 정답지에 있어야 합니다.
`normalized_score`는 만점을 1로 본 값이고, 늘 기권하면 0입니다. `false_positive_rate`는 전체 문항 가운데 틀린
해설을 내놓은 비율입니다.

예산은 두 가지를 한꺼번에 판정합니다. `python_ms`는 전략이 쓴 시간에서 Stockfish를 기다린 시간을 뺀 값이고,
전략이 적은 값과 심판이 잰 값 가운데 큰 쪽을 씁니다. **채점하는 컴퓨터에서 잰 시간이므로 `passes_rpi5`는
라즈베리 파이 5에서 돌렸을 때만 실제 통과를 뜻합니다.**

| 프로파일 | p95 python_ms | 평균 Stockfish 호출 |
|---|---:|---:|
| rpi5 | 25 이하 | 2.0 이하 |
| pc | 100 이하 | 5.0 이하 |

## 사실 검증

좌표, 범인 기물의 존재, `attackers`·`defenders`·`xray_attackers`·`potential_attackers`를 python-chess로 다시 셉니다.
핀에 묶인 기물처럼 실제로는 잡을 수 없는 기물은 적어도 빼도 됩니다. `explained_ply`가 0보다 크면
`explained_line`으로 그 판까지 가서 셉니다. 수순을 적지 않으면 확인할 수 없으므로 감점하지 않고
`unverified_count`로 셉니다. 이 값이 크면 점수를 믿지 마세요.

## 문제은행

모두 96문항입니다. `dev.json` 68문항(유형별 17), `holdout.json` 28문항(유형별 7)이고, 같은 자체 대국에서 나온 국면은
하나만 썼습니다. 국면은 대부분 Stockfish 자체 대국에서 찾았고, 일부는 `evals/`의 국면(모두 dev)과 사용자가 지정한 C 유형
국면입니다.

| 유형 | 저장하는 조건(깊이 22) |
|---|---|
| A `tactical_forcing` | 둘 차례인 쪽이 2~5수 안에 메이트하거나, 2~6수째에 2점 이상 벌고 다음으로 좋은 수보다 1폰 이상 나음 |
| B `quiet_positional` | 기물이 같고 4수 안에 손익이 없는데 1.2~4.5폰 우세. 몇 수 안에 바뀌지 않는 약점이 있음 |
| C `complex_pressure` | 퀸이 모두 있는 중반. 배터리, 수비 과부하, 캐슬링 차단 가운데 하나 이상에 압박받는 곳이 둘 이상 |
| D `deep_trap_abstain` | 기물이 같고 깊이 6에서는 0.4폰 미만인데 깊이 22에서는 0.7폰 이상. 8수 안의 이득, 당장의 위협, 정적 근거가 없음 |

정답 라벨은 사람이 적지 않고 `proofs.py`가 판과 저장된 Stockfish 수순에서 만듭니다. 문항마다 근거가 `rationale`에
있습니다. 저장된 값은 Stockfish 16으로 잰 것입니다. 다시 검증하려면 다음을 실행합니다(약 2분). 지금 설치된
Stockfish로 다시 평가해 유리한 쪽과 크기를 견주고, 라벨을 처음부터 다시 만들어 저장된 것과 같은지 봅니다.

```
python -m experiments.search_lab.harness.validate_dataset
```

문항을 고쳤으면 `--lock`을 붙여 `manifest.json`의 해시를 새로 적습니다. 해시가 다르면 채점기가 실행을 거부합니다.

## holdout 보관

전략을 만드는 동안 `holdout.json`은 저장소에서 빼 두었습니다. 그동안 holdout이 필요한 시험은 건너뜁니다. 전략을 만드는
쪽은 git 기록에서 이 파일을 꺼내 보지 않습니다.

전략을 확정한 뒤 되돌려 놓고 한 번만 채점합니다. 내용이 `manifest.json`의 해시와 다르면 채점기가 실행을 거부합니다.

```
git checkout f264869 -- experiments/search_lab/harness/datasets/holdout.json
python -m experiments.search_lab.harness.run_eval --strategy my.module:MyStrategy \
    --split holdout --allow-holdout --out holdout_result.json
```

## 심판 자체의 시험

```
pytest experiments/search_lab/harness
mypy --strict -p experiments.search_lab.harness
```
