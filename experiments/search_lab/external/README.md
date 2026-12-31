# 바깥 문제로 "이 수가 왜 좋은가" 채점하기

지금까지의 심판(`harness/`, `harness_v2/`)은 우리 규칙으로 만든 정답을 씁니다. 그래서 우리가 모르는 개념은 시험에 나오지
않습니다. 이 시험은 다른 사람들이 만들고 이름 붙인 문제를 씁니다. 두 심판과 문항은 섞이지 않고, 점수도 견줄 수 없습니다.

| 자료 | 주제 | 연습용 | 봉인용 | 성질 |
|---|---:|---:|---:|---|
| STS(Strategic Test Suite) | 15 | 150 | 150 | 조용한 전략 수. 주제는 모음의 제목 |
| Lichess 퍼즐 | 17 | 136 | 136 | 전술. 주제는 Lichess가 붙인 태그. 레이팅 1400~2400 |

## 설명을 만드는 쪽

`contract.py`와 이 파일만 읽습니다. `themes.py`(주제와 까닭의 대응표)는 열어 보지 않습니다.

```
python -m experiments.search_lab.external.build fetch      # STS를 cache/에 받는다. 처음 한 번
python -m experiments.search_lab.external.run_eval \
    --explainer app.analyzer.move_reasons:MoveReasoner --workers 4 --out result.json
```

다시 확인하는 단계는 코어 하나에서 문항마다 약 2초입니다. `--limit 40`은 고르게 40문항만, `--source sts`는 한 자료만, `--no-recheck`는 다시 확인하는 단계를 빼고 돌립니다.

## 무엇을 재는가

- **주제를 맞힌 비율과 lift:** 까닭의 kind가 주제와 맞는지 봅니다. lift는 답을 문항끼리 바꾸어 끼웠을 때의 비율을 뺀
  값입니다. 늘 같은 까닭을 대면 0입니다. 첫째 까닭, 앞의 셋, 결과까지 넓게 본 것을 따로 냅니다.
- **처음 보는 미래에서 확인된 비율:** 심판이 두 수의 뒤를 12갈래씩 새로 두어 봅니다. 말한 까닭이 한쪽의 75% 이상에
  나타나고 다른 쪽의 75% 이상에는 없어야 확인된 것입니다. `piece`가 있으면 그 기물을 따라가며 봅니다.
- **방향이 거꾸로인 까닭:** 둔 쪽에 불리한 것을 이 수의 장점으로 대는 답입니다.
- **기권:** `unclear`와 `close`를 따로 셉니다. 예외나 약속을 어긴 답은 `broken`입니다.
- **이름을 말할 수 없는 주제:** 지금의 `FactorKind`에 이름이 없는 주제(수비 기물 끌어내기, 칸 비워 주기 등 14개)는
  이름을 맞힌 비율에서 빼고, 연습용 결과의 `themes`에 `named: null`로 적습니다. 빠진 개념의 목록입니다.

주제와 다른 까닭을 틀린 답이라고 부르지 않고 벌점도 없습니다. 한 수에는 까닭이 여럿일 수 있습니다. 그래서 이 시험은
"맞았다"보다 "우연보다 얼마나 자주 전문가의 이름과 같은가"를 잽니다.

## 봉인용

`datasets/holdout.sealed`는 암호화되어 있고 열쇠는 저장소에 없습니다. 심판을 맡은 쪽이 한 벌에 한 번만 실행하고, 자료별
합계만 돌려줍니다. 실행한 기록은 `runs.jsonl`에 남습니다.

## 라이선스

- **Lichess 퍼즐:** [CC0](https://database.lichess.org/)입니다. 고른 국면을 `datasets/practice.json`에 그대로 싣습니다.
- **STS:** Dann Corbit과 Swaminathan Natarajan이 만들었습니다. [원저자의 페이지](https://sites.google.com/site/strategictestsuite/about)에서
  라이선스를 찾지 못했습니다. [fsmosca/STS-Rating](https://github.com/fsmosca/STS-Rating)은 MIT로 배포하지만 그 표시가 원래의
  국면까지 허락하는지는 분명하지 않습니다. 그래서 국면을 싣지 않고 번호만 적으며, 쓸 때 고정한 커밋에서 받아 해시를
  확인합니다. 받은 `cache/`는 커밋하지 않습니다.

## 문항을 만든 방법

1. STS는 원래의 정답과 Stockfish 15로 다시 매긴 1위가 같은 국면만, Lichess는 90% 이상 좋은 평가를 받고 500번 이상
   풀린 퍼즐 가운데 주제 태그가 한 묶음뿐인 것만 고릅니다.
2. Stockfish 16 깊이 18로 확인합니다. STS는 정답 수가 최선보다 0.3폰 넘게 나쁘면, Lichess는 정답 수가 최선이면서
   둘째보다 1폰 이상 좋지 않으면 뺍니다.
3. 주제마다 같은 수를 무작위로 연습용과 봉인용에 나눕니다. 만드는 명령은 `build.py`의 맨 위에 있습니다.

## 한계

- STS의 주제는 모음의 제목이라, 문항마다 전문가가 까닭을 적은 것은 아닙니다. Lichess의 태그는 풀이 전체에 붙은 것이라
  첫 수가 아니라 뒤의 수에서 그 전술이 나올 수 있습니다.
- 주제와 까닭의 대응표는 Claude가 정했고, 체스를 잘 아는 사람의 검토는 받지 않았습니다.
- 다시 확인하는 단계는 제품의 `position_factors`로 판정합니다. 차이가 우연이 아닌지는 말해 주지만, 탐지기의 뜻풀이가
  옳은지는 말해 주지 않습니다. 포크, 스큐어처럼 그 함수가 돌려주지 않는 요소는 확인하지 못한 것으로 셉니다.
- 주제 하나는 8~10문항이라 주제별 숫자는 크게 흔들립니다. 자료별 합계로 판단합니다.

## 심판 자체의 시험

```
pytest experiments/search_lab/external
mypy --strict -p experiments.search_lab.external
```
