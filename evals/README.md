# 체스 코치 채점 도구

3레이어 코치를 제품 밖에서 100점 만점으로 채점한다. 기준은 정답지(`golden_cases.json`), python-chess로 따로 계산한 사실, 깊이 18 Stockfish뿐이고 제품의 계산은 정답으로 쓰지 않는다.

```
python evals/grade_coach.py --llm-mode mock --out evals/reports/v1_mock.json
python evals/grade_coach.py --llm-mode ollama --model qwen2.5:3b --compare evals/reports/v1_mock.json
python evals/validate_golden.py     # 정답지를 고친 뒤 반드시 실행
python -m pytest evals              # 채점기 자체 테스트
```

Stockfish는 `STOCKFISH_PATH`, `C:\tools\stockfish\stockfish.exe`, `PATH` 순서로 찾는다. 성적표는 `.json`과 `.md` 두 개로 저장한다.

| 영역 | 배점 | 보는 것 |
|---|---:|---|
| 1. 사실, 경계값, 대칭 | 20 | 근거와 수치가 판에서 사실인지, 유리한 쪽과 정도, 색 반전 일관성 |
| 2. 근거와 함정 | 25 | Top-1/Top-2가 허용 근거인지, 호각·막힌 파일·동적 국면·사소한 약점 함정 |
| 3. 3레이어와 무환각 | 25 | LED와 수치, 물은 개념에 답했는지, 시연이 합법이고 좋은 수순인지, 판에 없는 말 |
| 4. 드릴다운 | 15 | Layer 0→1→2→3, 짧은 "왜?"에서 개념 유지 |
| 5. 설명력 | 15 | 리포트의 워크시트로 직접 매기거나 `--judge-url`, `--judge-model`로 자동 채점 |

심판 서버에 키가 필요하면 `JUDGE_API_KEY`로 준다.

## 알아 둘 점

- 배점 안의 세부 비율(`scoring.py`의 `PARTS`)과 "최선보다 0.6폰까지는 좋은 수" 같은 기준은 이 도구가 정한 값이다.
- 무환각 검사는 칸, 기물, 수, 열린 파일, 칸 수, 공격·수비 수를 대조한다. "유난히 활약한다" 같은 평가는 가리지 못한다.
- Layer 3은 수순이 합법이고 Stockfish가 보기에 좋은지를 본다. 질문에 와닿는 시연인지는 설명력에서 매긴다.
- 정답지를 보고 코치를 고치면 점수가 뜻을 잃는다. 오답은 원인을 고치고, 문항에 맞춘 예외는 넣지 않는다.
- 제품의 출력 형식이 바뀌면 `adapter.py`만 고친다.
