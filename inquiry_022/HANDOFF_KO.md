# H-B-INQUIRY-022 인계 및 후속 연구 제안서 (`HANDOFF_KO`)

- **인계 대상:** `H-B-INQUIRY-023` (*Autonomous Latent-State Formation & Recurrent Operator Discovery*)
- **기준 판정 (`022`):** `DEVELOPMENT_INCONCLUSIVE` (`P_S` PASS; `P_A`, `P_B`, `P_C` FAIL; `development-01` 및 `development-02` 원시 기록 완전 보존)
- **사전 고정 커밋 (`development-02`):** `3cc11583416a0ec5f1ca110609c70e41f2668a3a`
- **불변 경계:** `001`–`022` 원시 기록·계약·판정 무변경, `world_discovery_b/core.py` (LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`) 무변경, 공식 확증 시드 추출·실행 `0`건 유지, `v0.10.9` 및 `v0.10.10 HOLD` 유지.

---

## 1. 022에서 확정된 계승 자산과 정직한 반증

### 계승할 자산
1. **생성 시점 불변 계보 및 무캐시 강화 인과 개입 프레임워크:** 100% 생성 시점 계보 추적, 연산자·프로그램 양수준 비동치 검증(`100%`), 무캐시 독립 `inline`/`sham`/`restore` (`0.0` 오차), 학습/판독 차단 분리 및 고정모수/재적합 진단.
2. **비동형 순차 반례 국소 개정과 자율 과거 재호출:** 4/4 비동형 개정 성공(동예산 전체 재합성 대비 `+0.1490` LL), 잡음 가짜 반례(`c06`) `keep_existing` 무오개정, W1 스냅샷 고정 회귀 `0.00000` 및 무힌트 자율 재호출(`5/6` `v1_pinned`).
3. **강한 일반 조건분기 합성기와 깊은 다층 합성 재사용 분리:** 일반 `{not, and, if}` 조건분기 합성기가 얕은 비-XOR 규칙을 단독으로 해독함을 확인했고, 외부 XOR/OR 템플릿 없이도 깊은 다층 합성(`deep3`, `di22-dm01 +0.4349`)과 관측 가능 시계열(`t01, t03`: `0.3920` vs `0.5811`, `89.1%`)에서 경험 기반 연산 재사용의 실질적 이득을 확인함.
4. **안전성 확보:** `iid_null` 초과 `+0.00146`, 오승인 `0`, `struct_dom = 0`, `budget_hard_independent` 회귀 `-0.0157`.

### 다음 연구에서 반복하지 말아야 할 반증 항목
1. **소표본 내부 분할 기반 적응형 예산 배분:** 단순 50:50 균등 배분(`LIBRARY-BALANCED 0.4420`)보다 열세(`0.4789`). 복잡도 페널티·분할 비율 미세 조정에 머무르지 않는다.
2. **구문적 Plotkin anti-unification 단독 의존:** 의미 동치 연산이 서로 다른 구문으로 합성될 때 실패(`LIBRARY-NO-EXTRACTION 0.5149` vs `0.4576`). 후속 추상화는 **진리표/행동 동치 기반 의미적 정규화(semantic canonicalization)**가 필요하다.
3. **W4 재사용과 개정 전용 이득의 혼동 금지:** 항상 `ablate_revision_only`와 `ablate_all_library`를 분리 계측한다.

---

## 2. `H-B-INQUIRY-023` 준비 설계 (*Autonomous Latent-State Formation & Recurrent Operator Discovery*)

021(`di21-t02`: `0.6710`)과 022(`di22-t02`: `0.6933` vs 오라클 `0.2052`)에서 반복 확인된 **부분 관측 은닉 상태 전이 실패**를 독립 신규 연구 축으로 직접 검증한다.

1. **핵심 가설:** Core가 관측 이력만으로 기억 필요성을 스스로 판단하고, 일반 계산 기구(최소 내부 상태 레지스터 `state_r` — 정답 상태 전이나 정답 토글 연산 미제공!) 위에 상태 전이 프로그램 `z_{t+1} = F(z_t, x_t, a_t)` 및 출력 프로그램 `y_t = G(z_t, x_t)`를 경험에서 합성·검증하며, 초기 상태 및 잠재 상태 불확실성을 유지한 채 **한 단계 앞 예측 · 자유 실행 다단계 예측(open-loop rollout) · 실제 행동 개입(interventional action probe)**을 수행할 수 있는가?
2. **필수 6종 대조군 (Section 14 준수):**
   - `MEMORYLESS-PROGRAM` (무기억 프로그램)
   - `FIXED-WINDOW-SHORT` (고정 단기 이력 창)
   - `FIXED-WINDOW-LONG` (충분히 긴 이력 창)
   - `FIXED-STATE-LEARNER` (고정 상태 용량 학습기)
   - `EXPERIENCE-STATE-DISCOVERY` (경험 기반 잠재 상태 구조·순환 연산자 생성 Core)
   - `STRONG-RECURRENT-SSM-BASELINE` (강한 일반 순환·상태공간/HMM 학습기)
3. **강화 인과 개입 및 비식별성 한계 명시:**
   - 형성된 잠재 상태 레지스터·전이 연산자에 대한 차단, 비동치 전이 치환, 원본 복원, sham 검증.
   - 관측 이력만으로 식별 불가능한 잠재 상태의 정확한 라벨 복원을 강제하지 않으며, 행동 개입·다단계 예측·기억 불필요(무기억/IID Null) 환경에서의 불필요한 상태 생성 억제(오승인 `0`)를 함께 판정한다.
