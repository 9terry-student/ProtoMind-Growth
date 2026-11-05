# Track B Origin v0.1 — 독립 검토, 자율성 경계, 다음 검증 가설

- 검토일: 2026-11-06 KST
- 분류: **EVIDENCE REVIEW + PROPOSAL** (개발 지시서 원문이 아님)
- 원본: [Track B 공식 Drive](https://drive.google.com/drive/folders/1h26OEu_xXRcRhk0FsQLwY2xrhwGu8PQ6)
- 개발자 증거 원장: [TRACK_B_EVIDENCE_LEDGER.md](TRACK_B_EVIDENCE_LEDGER.md)
- 사용자 철학: [마스터플랜 P17](PROTOMIND_LONG_TERM_MASTER_PLAN.md) — 모델의 세계 파악·분류·내부 개념 형성 과정을 설명 가능한 방식으로 연구하는 것을 단순 성능보다 우선.

## 1. 별도 검증 범위

Google Drive에 등록된 7개 자료의 실제 존재를 확인하고 Validation, Concept Formation, Research Analysis 3개 보고서를 읽었다. [Source ZIP](https://drive.google.com/file/d/1p2RWk5yuL9AgTh_LlaO61GplBVsfjXie/view)과 [GPU Results ZIP](https://drive.google.com/file/d/1J2wQZVF2-cvh0pmRLZodg7U2fH2LQ5vu/view)을 실제로 다운로드하여 각각 ZIP CRC 검사 통과. Source SHA-256 **b996c92237fb8c4776bfce961def611e2c0887fb42c1398cf7db1819d0c67216**, GPU ZIP SHA-256 **83c84e56a63ddb8101eee46661630ec4bc6011615e25d65ed6c3518fc9b0a74f**가 보고서와 일치했다.

GPU ZIP의 `gpu_execution_status.json`에서 `experiment=PASS`, T4×2, GPU worker exit 0/0 확인. 48개 `result.json`을 실제로 읽어 각 E0/E1 × 8 arms × 3 seeds의 완료와 경험 **49,152**, 초기 세포 0, 외부 라벨 0을 확인했다. 일부 CPU 결과는 연결된 보고서에 의존하며 **75MB CPU ZIP의 전체 원시 기록을 별도로 전수 재계산하지는 않았다**.

GitHub [Codex commit fb39dd5b](https://github.com/9terry-student/ProtoMind-Growth/commit/fb39dd5b23968681cbfafbb8b22cb012caf1dbc7)에서 README, 결정 기록, Track B 프로그램, Track B 증거 원장의 추가/수정 확인.

## 2. 분명한 기능적 성과

- 에이전트가 수치 관찰 6차원/정수 행동 5개의 E0/E1 환경에서 각 실행 1,024개 행동을 직접 골라 학습 경험을 획득.
- 18개 세포 사용 arm에서 제안 142건, 신규 승인 44건, revision 32건, 거절 66건; 실제 행동 예측에 참여한 세포 41개, 활성화 5,218건(보고서).
- CPU 세포 제거로 선택 행동과 시뮬레이터 다음 관찰이 달라진 **192/1,205 셀×상태 비교**. Final에서 33/44, Transfer에서 38/44는 세포 제거 시 오차 증가. **반대로 제거가 더 나은 세포 11개/6개가 존재**.
- 로그 49,152 행동 연결, fit 근거 6,117 연결, 0계수 치환의 본체 예측 경로 일치 0 오차(보고서). 이는 덧셈형 correction의 구현상 충실도를 검증한다.
- T4×2 GPU 실제 48/48 실험·원본 상태 파일 PASS. CPU/GPU의 경험 SHA가 같은 실행은 30/48뿐이므로 GPU와 CPU의 수치가 완전히 동일하다고 해석하지 않는다.
- E1에서 Prediction Error 탐색은 관측 잡음이 큰 행동을 과하게 추구했다. Learning Progress는 이 비율을 크게 줄였으나 비세포 **Random의 Final MSE 0.06126**가 Learning Progress **0.06183**보다 근소하게 나았다. 가설 지지 범위를 좁혀야 한다.

## 3. 소스를 열어 확인한 세 가지 연구상 경계

### I. '세계 모델 학습을 위한 자기 경험'과 '세포 승인을 위한 외부 검증 경험' 분리

- `track_b_origin/experiment.py` 110~155행: `Agent.policy.select`가 고른 행동으로 온라인 experience를 형성한다.
- 그러나 같은 파일 156~161행: step 128마다 `split("hold_*")`, `split("hold_transfer_*")`, `split("hold_past_*")`을 **별도 평가 데이터 생성기**에서 만든 뒤 `discovery.review(...)`에 제공한다.
- `track_b_origin/analysis.py` 28~43행의 `dataset()`은 에이전트 정책이 아니라 **독립 `rng.integers(ACTIONS)` 행동**을 이용해 전이를 수집한다.
- `track_b_origin/concepts.py` 179~215행에서 이 자료의 각 관측 `y`를 사용해 후보의 Hold 승인/거부를 결정한다.
- 이는 **정답 함수·개념 ID 또는 숨은 환경 상태의 누출이라는 증거는 아니다.** 독립 검증으로서 타당한 개발 단계이지만, '개념의 승인까지 오직 에이전트 자기 경험으로 이루어졌다'는 주장과는 구분해야 한다.
- 보고서 기준 별도 평가·검증·모니터 전이 205,824개, 반사실 실행 6,912개 역시 자율 정책의 49,152 온라인 경험과 별개. 모두 정답 의미 라벨은 아니지만 **환경 상호작용/계산 비용과 외부 경험 출처는 별도 회계**해야 한다.

**다음 설계 제안**: self-collected train/hold/protected splits를 시간/에피소드/시드 기준으로 사전 분리하거나, 에이전트가 validation experiment를 직접 선택하는 별도의 예산 지정 행동 루프를 만든다. 독립 oracle final test만 평가자로 격리. 현재 externally sampled Hold를 유지한 대조군도 함께 두어 신뢰성-자율성 tradeoff를 측정.

### II. 탐색의 Learning Progress는 동일한 고정 분포의 학습 진전이 아님

- `track_b_origin/exploration.py`의 `Policy._estimate`는 행동별/수치 bin별 온라인 오류 최근 창(최대 48)을 이전·최근으로 나누어 차이를 계산한다.
- 행동 정책이 바뀌면 방문 상태·행동의 분포도 바뀌므로 `old.mean()-recent.mean()`에는 **실제 모델 능력 향상과 입력 분포 이동이 혼합**된다.
- 고정 독립 probe 기반 추적 지표로 잠재 오류 변화를 확인하되, 정책 자체에 최종 시험 또는 숨은 환경 상태를 제공하지 않는다. 정책에서 쓰는 probe는 **스스로 모은 경험을 따로 보관하고 갱신하는 독립 예산**으로 유지한다.
- E1에는 예측 불가능한 잡음 행동이 있어 고오차 탐색의 실패를 진단하는 통제 환경으로 의미가 있다.

### III. 현재 세포는 사전에 정해진 표현 유형의 행동별 국소 선형 잔차 가설

- `track_b_origin/concepts.py`의 `Cell`은 **행동 ID, 중심/반경, 78개 국소 선형 보정 계수** 형태를 갖고, `Registry.route`가 수치 거리 기준으로 hard 선택한다.
- 세포의 **계수·지원 영역·생성 이유**는 온라인 데이터에서 적합되지만, 개념의 표현 유형(국소 선형 잔차), 생성 트리거, 라우팅 방식, Hold gate는 설계자가 정한다. **이것은 유효한 구조 기반 학습이지 선험 구조 없는 일반 개념/인과법칙 발견의 증거가 아니다.**
- `trace_faithfulness_max_abs=0`은 zero coefficients가 correction 합을 제거한다는 연산 경로의 정확성 증거이며 **세포의 의미에 대한 독립적 인과 설명**은 아니다.
- 다음 연구에서는 모델 동작과 가설적 개념 의미를 분리하고, 세포/Router 개입이 예측한 결과와 실제 변경이 독립 환경에서 얼마나 일치하는지 측정한다.

## 4. 다음 우선 연구 설계 (PROPOSAL)

1. **자율성 경계 실험**: fully self-collected Hold vs external random Hold, 동일 검증 예산. 두 방식의 승인 안정성·기능 오판·전이·환경 step 수 비교.
2. **고정 독립 probe를 통한 학습 진전 재정의**: 모니터용 held-out probe와 실제 행동 정책용 self-collected independent probe를 명확히 분리. 고오차/무의미 잡음의 유인을 제어하는 탐색 신호 ablation.
3. **전체 학습 예산이 통제된 고정 전문가**: 후보 생성/적합/거부/재검증 비용, 센터·반경·Router 선택, 파라미터·환경 경험을 포함해 dynamic vs fixed experts vs noncell을 비교.
4. **P17 기계적 해석의 다음 단계**: 세포 형성 history→선택→revision→action 원인 경로, 모듈 제거와 counterfactual 결과 예측의 사전 등록된 충실도 측정. 사후 선정한 인상적 세포 하나와 전체 무작위 표본을 구분.
5. **다단계 행동 효과의 별도 소규모 환경 실험**: 긴 horizon 성공률/행동 비용을 새로운 외부 목표 신호와 구별해 시험. 단순 단일 스텝 오차 감소를 '계획 능력'으로 취급하지 않음.
6. **Track A 재사용의 충실도**: 기존 v1.7 StudentRouter와 독립 수치 라우터는 다른 모델임을 분명히 하며, Track A 인프라의 어느 원리가 실제로 재사용됐는지 문서화. 원본 파일 무결성 유지.

## 5. 결론

Track B v0.1의 확실한 성과는 **자기 행동으로 모은 데이터에서 잔차 모듈을 형성하고 그 계산 경로·일부 행동 선택 변화를 실제 개입으로 관찰할 수 있는 플랫폼**의 구축이다. 사용자의 핵심 철학인 '내부 이해 과정의 관찰'에 진전이 있다. 그러나 **개념 승인에 외부 검증 행동이 관여하고, 세포의 타입은 설계된 것이며, 다단계 계획·독립 환경 가족 전이·형성된 개념의 일반적 의미는 미검증**이다. 이 경계의 감사가 다음 버전의 우선 과제다.
