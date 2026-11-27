# ProtoMind-OMEGA v2.5-RKI (`H-OMEGA-RKI-001`) — 실패·한계·열린 문제 및 차기 돌파 전략

- 작성자: **Neon** | 작성일: **2026-11-27 (KST)**
- 원칙: P13(실험적 정직성)에 따라 성공한 기전과 실패·미충족 지점을 엄격히 분리 보존한다.

---

## 1. 핵심 미해결 간극: 왜 `RKI_Unified`는 강한 내부 인과 이득(`+0.17~+0.19 nats`)에도 절대 AUC에서 `Monolithic`에 졌는가?

`rki001_dev1`은 v2.4의 `Frozen-Parent Cancellation Confound`를 100% 제거하고도 남아 있는 **더 근본적인 구조적 원인**을 드러냈다:

1. **기저 분담 효과 (Backbone Offloading Effect)**:
   - 생애 학습 중 `RKI_Unified`의 불변 인증 Revision들이 `E2`에서 `+0.758 nats`, `V2`에서 `+0.422 nats`의 설명력을 흡수했다.
   - 그 결과 `RKI_Unified`의 소형 공유 백본(`D=52`, `18k` params, `4.76 GFLOPs`)은 `Monolithic_Active` (`D=74`, `37.8k`, `8.37 GFLOPs`)나 `Monolithic_Max` (`D=88`, `52.7k`, `11.66 GFLOPs`)보다 적은 표현을 백본 내부에 압축했다.
   - 신규 프로브에서 `ParentOut_OFF`로 불변 Revision의 직접 출력을 끄면 `Blocked` 기준선이 `-0.205` (`V2`) / `-0.286` (`E2`)로 크게 내려가고, 읽기 전용 뱅크가 `+0.17~+0.19 nats`를 복구해 `-0.375` / `-0.437`에 도달하지만, **애초에 모든 용량이 단일 밀집 GRU(`37.8k~52.7k`, 2× FLOPs)에 집중된 Monolithic (`-0.470 ~ -0.549`)을 절대치에서 넘지 못했다!**
2. **조합 자식 Revision의 "생애 내 직접 소비" 부재**:
   - `rki001_dev1`에서 `StructuralReparamBank`는 **신규 프로브(`probe_mode_active=True`)에서만 활성화**되었고, 생애 Stage 2~4에서 신규 `SHADOW_HOLD` Revision 자체가 기존 `CERTIFIED` 뱅크를 입력으로 받아 **다층 합성 함수 $K_2 = F_2(\tilde{x}, K_1(\tilde{x}))$를 직접 형성하는 기능**은 아직 계보 기록(`parent_revs`) 수준에 머물렀다.
3. **`E3_counterexample_local` 온라인 공유 백본 흡수**:
   - `CERTIFIED` Revision은 불변이지만 공유 백본이 가소적이므로, 블록 18의 `M1` 부호 반전 시 백본이 반례를 즉시 상쇄해 `E3`에서 이산 강등/분기가 `0/4`로 발동하지 않았다(`V2` 장기 환경에서는 자연 분기 `2건`/`11건` 발동).
4. **자율 질문 목표의 반-수동 진단 스케줄**:
   - `RKI_Active_InquiryGoal`이 `NoGoal_Ablation` 대비 **`+0.1012 nats (4/4)`** 및 `Active_Monolithic` 대비 **`+0.0357 nats (3/4, 2.6× 저FLOPs)`**을 입증했으나, 4종 목표 전환 자체는 `block_count` 기반 휴리스틱에 일부 의존하며, 완전한 **기대 정보이득(Expected Information Gain) 기반 내생적 목표 생성**은 미도달이다.
5. **실행 범위 제한**: CUDA 검증, Dual-GPU 본실행, 독립 확증 집합(`62001..62012`, `72001..72012`, `82001..82012`)은 `NOT_EXECUTED`.

---

## 2. 차기(v2.6 / v3.0) 근본 돌파 방향

1. **동일 백본 폭 + 진정한 계층적 합성 Revision (`K_2(x) = f_2(x, K_1(x))`)**:
   - `RKI`의 공유 백본을 `Monolithic_Active`와 동일한 표현 폭(`D=72` 수준)으로 맞추고 불변 Revision을 소형화해 **기저 분담 페널티를 제거**함과 동시에, 신규 Revision $K_2$가 생애 학습 단계부터 불변 부모 $K_1$의 출력을 직접 입력으로 합성(`functional composition`)하도록 연결한다.
2. **능동 탐구 × 조합 지식 형성의 폐루프 결합 (Closed-Loop Scientific Method)**:
   - 지금까지 `F235`(수동 지식 형성)와 `F4`(능동 탐구)를 원인 분리를 위해 격리했다. 이제 입증된 `RKI_Active_InquiryGoal`(Yoked로 검증된 고정보 궤적 생성기)이 **스스로 반례·경계·가설 분기 실험을 설계해 불변 Revision을 직접 검증·분기시키는 폐루프**를 구축하되, 항상 `Yoked_to_Monolithic` 대조군을 유지한다.
3. **기대 정보이득(EIG) 기반 완전 내생적 탐구 목표 선택**:
   - 고정 블록 모듈로 스케줄을 제거하고, 각 탐구 목표(`DISAMBIGUATE`, `FALSIFY`, `BOUNDARY`, `DISCOVER`)의 예상 인식 불확실성 감소량으로 Core가 스스로 다음 실험 목표를 선택하도록 발전시킨다.
