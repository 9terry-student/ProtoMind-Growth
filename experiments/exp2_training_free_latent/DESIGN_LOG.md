# EXP2 DESIGN_LOG

각 항목: 날짜(UTC) — 결정, 근거, 영향 범위.

- 2026-12-18 07:05 — **기반 브랜치**: `sft_latent_cot`는 ProtoMind-Growth 원격 270여 개 branch와 로컬 clone 어디에도 없음(`git ls-remote` 확인). 사용자 지시(신규 독립 실험)에 따라 `exp2_training_free_latent`를 orphan branch로 시작. base commit 없음.
- 2026-12-18 07:06 — **실행 환경**: Colab은 브라우저 조작이 필요하고, Kaggle CLI(OAuth 인증, T4×2 이력)는 바로 사용할 수 있어 Kaggle script kernel을 쓰기로 함. 커널은 코드·데이터·config를 base64 zip으로 내장(`scripts/make_kernel.py`)하고, 실제 모델 엔진 테스트를 통과해야만 실험을 진행. 결과는 `kaggle kernels output`으로 받아 Drive에 mirror.
- 2026-12-18 07:08 — **정밀도 fp32**: probe 측정 결과 batch 64 한 step이 fp32 115 ms, fp16 82 ms(HF overhead 지배). 차이가 1.4배에 불과하므로 수치 불안정이라는 confound(실패 점검 10)를 없애려고 fp32로 통일. T4는 bf16을 native로 지원하지 않음.
- 2026-12-18 07:15 — **엔진 구조**: 모든 KV column마다 attention-mask/열 type/RoPE position을 명시적으로 관리. 끝난 row는 masked column으로 진행하고, latent window·expression 가리기는 2D attention mask로 구현(relative position 보존). 여러 K의 finalization은 하나의 궤적에서 snapshot→finalize→`DynamicCache.crop` 복원으로 처리(fresh run과의 일치는 테스트로 확인).
- 2026-12-18 07:15 — **표현 정의**: hook으로 decoder layer i의 출력 residual(`i`), final norm 입력(`pre`), 출력(`post`)을 캡처(transformers 버전에 따른 hidden_states 의미 차이를 피함). Qwen3-1.7B는 tied embedding이라 post-norm hidden이 embedding과 같은 공간에서 logit을 만든다는 점을 기록해 둠.
- 2026-12-18 07:35 — **Stage 1 관찰 → 설계 추가**: soft(T=1)는 유효 token 수 1.0~1.7, 최근접 embedding과의 cosine 0.96~1.0으로 사실상 discrete. concise explicit CoT는 평균 46 token으로 98.4%. 그래서 Phase G(concise CoT 안에서 일부 transition을 causal 규칙으로 연속 벡터로 대체)와 그 대조군(pause/random 대체)을 Stage 2에 추가.
- 2026-12-18 07:40 — **독립 리뷰 반영**(reviewer 1차, 결함 8건 모두 수용): 끝난 row가 dummy forward로 `post`/`cap`를 덮어쓰던 문제, non-thinking CoT의 EOS 이후 finalization과 비용 과다 계상, hybrid의 vocab projection 이중 계상, wrapped policy의 calibration source 오류, EOS 이후 token까지 파싱하던 문제, readout+final mask 조합(assert로 금지), stop 테스트가 실제로 검증하지 못하던 문제, path counter 미초기화. 동시에 finalizer를 `Answer:`(뒤 공백 없음)로 바꿔 음수의 ` -` token을 자연스럽게 생성하게 함. non-thinking CoT는 `Answer`+`:` marker에서 멈춘 뒤 같은 greedy 답 decoding으로 넘어감(hybrid에서 답 숫자가 latent로 대체되는 문제 방지). **Stage 1 결과는 수정 전 엔진으로 생성됐으므로 smoke 용도로만 쓰고 결정 근거로 사용하지 않음.**
