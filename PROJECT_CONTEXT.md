# Smart Chess (온보드 AI 복기 체스판) 프로젝트 컨텍스트

## 1. 최종 시스템 구성
- **컴퓨팅:** Raspberry Pi 5 (8GB, 온보드 AI/제어) + ESP32 (CoreXY·64칸 홀센서·헤드 RFID·LED 실시간 제어)
- **기구 구조:** 통판 평면 아크릴 + 단일 CoreXY 갠트리(서보 자석 리프터) + 좌우 평면 대피소(색깔별 2×8=16칸, 잡힌 말 최대 15개 + 예비 퀸 1개, 대피소 기물 승격 재사용 허용)
- **광학/입력:** 관전자용 원편광 Eval Bar & 블라인드 2-in-1 안경, 양측 경사 베젤 DSP 마이크 + 64칸 홀센서(손+음성 통합 입력)
- **개발 순서:** Windows 노트북(Python 3.13)에서 Mock 하드웨어로 SW·모션 최적화 완성 → 추후 RPi 5로 이식

## 2. 로컬 개발 환경 규칙 (중요)
- Windows 경로 260자 제한으로 가상환경은 홈 폴더 고정: `$HOME\venvs\smart-chess`
- 테스트 실행: `& $HOME\venvs\smart-chess\Scripts\python -m pytest smart_chess`
- 타입 체크: `mypy --strict` 통과 필수
- Stockfish 실행 파일 경로: `C:\tools\stockfish\stockfish.exe` (환경변수 `STOCKFISH_PATH` 우선)
- 시뮬레이터 실행: `& $HOME\venvs\smart-chess\Scripts\python -m uvicorn app.main:app` 후 http://127.0.0.1:8000
  - 처음 한 번은 `python -m pip install -e ".[dev]"`로 fastapi, uvicorn, httpx를 설치
  - Windows에서 `--reload`를 붙이면 Stockfish를 실행할 수 없음(uvicorn이 SelectorEventLoop를 씀)
- 코치 환경변수: `LLM_BASE_URL`(기본 `http://localhost:11434/v1`), `LLM_MODEL`(기본 `qwen2.5:3b`), `LLM_MODE=mock`(LLM 없이 규칙 코치만 사용), `LLM_REWRITE=on`(LLM이 해설 문장도 다듬음. 기본은 꺼짐), `HW_TIME_SCALE`(가상 로봇 속도, 기본 0.5)
- 2층(프론티어 모델) 환경변수: `TUTOR`(`off` 기본, `fake`, `claude`, `openai`, `gemini`, `compatible`), `TUTOR_MODEL`, `TUTOR_BASE_URL`, `TUTOR_EFFORT`(Claude와 Gemini, 기본 `low`)
  - `fake`는 키와 사용료 없이 화면과 흐름을 확인하는 가짜 모델. 질문을 이해하지 못함
  - 키는 각 회사의 환경변수(`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, 그 밖은 `TUTOR_API_KEY`)에만 둠. Claude는 `ant auth login`도 되고, `pip install -e ".[claude]"`가 필요함. 코드와 로그에 키를 남기지 않음
- 복기 설명 생성기 바꾸기: `REVIEW_STRUCTURE`(루프가 만든 구조의 JSON, 기본 `experiments/review_loop/reports/round1.json`) 또는 `REVIEW_WRITER=모듈:만드는함수`
- 라이선스: 대학 캡스톤 프로젝트 용도 (python-chess, Stockfish GPL-3.0 사용 무방)

## 3. 절대 지켜야 할 아키텍처 원칙
1. **HAL 분리:** 모든 하드웨어 제어는 `HardwareInterface` 추상 클래스를 거치며, 추후 `esp32_serial.py`로 교체 가능해야 함.
2. **환각 차단 (AI 역할 분리):** 로컬 LLM(1.5B~3B Q4, Ollama/llama.cpp OpenAI 호환 API)은 수를 직접 계산하지 않음. `python-chess` + Stockfish가 결정론적 팩트 JSON을 추출하고, LLM은 ① 규칙으로 정하기 어려운 말의 의도 라우팅(손+음성 결합) ② 팩트 기반 한국어 Beat JSON 생성만 담당.
3. **배리어 동기화:** 각 Beat는 `TTS_DONE`과 `HW_ACK` 둘 다 완료되어야 다음 Beat로 진행. 중단 시 TTS는 즉시 정지하되 기물 이동은 ACK까지 대기해 물리/논리 보드 불일치 방지.
4. **Fair Play Lock:** Lichess 실시간 랭크전 연동 시 Stockfish·LLM·Eval Bar 자동 강제 차단.

## 4. 현재 진행 로드맵
- [완료] 1단계: `schemas.py`, `fsm.py`, `event_bus.py`, `base.py`, `mock_hw.py`, `motion_planner.py`, `sync_runner.py` (pytest 69개 + mypy --strict 통과)
- [완료] 2단계: `stockfish_engine.py`, `fact_extractor.py`
- [완료] 3단계: `app/coach/`(라우터, Beat 해설, 환각 검사), `session_manager.py`(중첩 탐색, RFID 고장 복구), `app/main.py` + `web/index.html`(2D 웹 시뮬레이터)
- [완료] 형세 설명 3레이어: 진단(0) → 측정(1, 수치와 다색 LED) → 가치(2, 판에서 일어나는 원리와 오해 풀이) → 결과(3, 수순 시연). "왜?"라고 되물으면 다음 레이어로 내려감
  - 근거: `app/analyzer/evidence.py`(`EvidenceItem`, `PositionDiagnosis`), 경계값 0.4/1.2/2.5는 `severity.py`, 개념 카드 27개는 `app/coach/concept_cards.py`
  - 증명: 근거마다 5대 축(+전개)과 `target_pressure`(타깃, 공격, 수비, 차단)를 남김. 탐지기 4종은 `pressure.py`, 기물 활동성은 `activity.py`, 타깃 선정과 LED 색은 `proof.py`, 문장은 `app/coach/pressure_lines.py`
  - 근거를 고르는 순서: ① 정적 화력 지도(`position_factors.py`) → ② 한 수 증원·수비 제거 탐색(`pressure.one_ply_moves`) → ③ 엔진 수순과 대조(`evidence._Plans.matching`)한 뒤 순위를 매김. 수순이 타깃을 실제로 노리면 최선 +120, 차선 +60, 빗나가면 뒤로 밀림. 맞물리는 근거가 없으면 `dynamic_line_only`
  - 수비와 공격 수는 핀에 묶여 못 움직이는 기물을 빼고 셈(`pressure.attackers_of`)
  - LED 색: 타깃 빨강, 겨누는 기물 주황, 앞에서 누르는 칸 초록, 수비에 묶인 기물 파랑, 막는 기물 노랑
  - 개념을 추가할 때: `ConceptId`와 카드를 함께 넣고, 문장은 빈칸을 채운 뒤에도 15~35자(테스트가 확인)
- [완료] 수의 까닭("이 수가 왜 좋은가"): 두 수를 각각 둔 뒤의 미래를 여러 갈래로 펼쳐, 한쪽에만 되풀이해 나타나는 것만 까닭으로 말함
  - 분석: `app/analyzer/move_reasons.py`(`MoveReasoner`). 까닭은 판에 남는 특징(`factor`) 또는 두어질 수(`plan`). 뚜렷하지 않으면 `unclear`, 비슷한 수가 여럿이면 `close`
  - 대화: 추천할 때 가장 뚜렷한 까닭 하나, "왜?"라고 물으면 견준 수와 나머지(`EXPLAIN_MOVE`). 한 번 더 물으면 그 개념의 가치 카드로 내려감. 문장은 `app/coach/move_why.py`
  - 나쁜 수의 까닭으로는 그 수가 새로 만든 약점만 말함(`narration.lasting_weakness`). 두기 전부터 있거나 최선의 수를 두어도 생기는 약점은 뺌
  - 추천할 수 고르기: 승률 차 3%p(팽팽한 판에서 약 0.3폰) 안의 수는 비슷하게 좋다고 보고, 그 가운데 목적(전개, 캐슬링, 기물 구하기 등)이 뚜렷한 수를 권함. 이때는 "가장 좋아요"가 아니라 "권해요"라고 말하고 "꼭 이 수는 아니에요"를 붙임
  - 까닭을 찾는 두 질문: 한 수 쉬면 상대가 둘 최선의 수를 이 수가 막는가(한 수 쉬기), 눈에 띄는 다른 수는 대부분 기물을 잃는가(반박). 분석은 `app/analyzer/move_advice.py`(`MoveAdvisor`), 문장은 `app/coach/advice_lines.py`
  - 목적은 나쁜 수에도 있으므로 수의 아이디어로만 말함("~하는 수예요"). 그래서 더 좋다고는 말하지 않음
  - "꼭 이 수여야 해?", "다른 수는 안 돼?"에는 비슷한 수를 하나 들거나, 다른 수가 나빠지는 까닭을 말함. 끄려면 `SessionConfig(advice=None)`
  - 느린 기기에서는 `SessionConfig(contrast=None)`으로 끄거나 `ContrastConfig`의 `fan_nodes`, `max_rivals`를 줄임. 라즈베리 파이 5에서는 아직 재지 않음
- [시제품] 두 레이어 대화: 답을 미리 준비할 수 있으면 1층(체스판), 아니면 2층(프론티어 모델)
  - 1층: `app/coach/prepare.py`가 본선의 실수를 찾아 복기 글과 그 장면의 모든 수를 미리 계산하고, `app/analyzer/remembered_engine.py`가 기억함. 장면은 `review_scenes.py`, 복기를 묻는 말은 `review.py`
  - 나누는 규칙: `app/coach/gate.py`. 일반론, 비교, 자기 생각, 맞춘 설명, 규칙이 뜻을 확신하지 못한 질문만 2층으로 감. 대국 중에는 2층을 닫아 둠
  - 2층: `app/tutor/`. 모델은 `models.py`의 약속만 지키면 바꿔 끼울 수 있음. 체스 사실은 `desk.py`의 도구로 엔진에 물음
  - 문지기(`Desk.admit`): 둘 수 없는 수, 엔진이 보지 않은 수순, 그 칸에 없던 기물을 말한 문장은 모델에게 돌려보냄. 통과한 답만 판으로 감. 뜻이 틀린 문장까지 모두 걸러내지는 못함
  - 2층이 실패하면 1층이 대신 답함. 기다리는 동안 관련된 칸을 LED로 짚고, 새로 말하면 바로 그만둠
  - 여러 수를 한꺼번에 되돌리거나 둘 때는 기물을 최종 위치로 바로 옮김(`hand_board.shortcut`)
- [완료] 병렬 트랙: `motion_optimizer.py`, `physics_profile.py` CoreXY 경로 최적화와 리플레이 뷰어 (아직 `motion_planner.py`에 연결하지 않음)
- [예정] 4단계: 음성(`whisper.cpp` + 1.5초 소프트 커밋), 로컬 TTS, Lichess/Chess.com 플러그인
