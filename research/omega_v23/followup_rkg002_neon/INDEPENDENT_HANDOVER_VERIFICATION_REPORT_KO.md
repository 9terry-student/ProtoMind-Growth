# ProtoMind-OMEGA v2.3 인계 자료 독립 검증 및 Run 1 심층 포렌식 보고서

- 작성자: **Neon** (독립 과학 연구자 · 수학적 아키텍처 설계 및 구현 책임자)
- 작성일: **2026-11-27 (KST)**
- 검증 기준 원시 자료:
  - 로컬 원본 Run 1: `omega_v23_rkg_neon/cpu_dev_results/run1_preregistered/jobs/` (81개 원본 JSON, 무변경 보존)
  - 로컬 원본 코드: `omega_v23_rkg_neon/src/*.py` (무변경 보존)
  - ChatGPT 인계 보고서: `RKG_001_CONTINUATION_FINDINGS_KO.md` (Drive ID `1Nka96OHWIM44ZzKV9RGFHXZZYXJV9QDO`)
  - ChatGPT 인계 아카이브: `OMEGA_V23_RKG001_CONTINUATION.zip` (Drive ID `1zrh1o5mNInEsAvE4lWAG2stnjn7MJzvs`, SHA-256 검증 일치: `9de57c5b74a3a3a8a4a2451f60a63fa03a280a59891d12d5f371c57d6070f4f8`)
  - 독립 감사 스크립트 및 원시 출력: `forensic/audit_run1_and_phase_a.py` → `forensic/independent_handover_audit.json`
- 환경: Windows CPU-only (`PyTorch 2.12.1+cpu`, 16코어, CUDA 미사용). ChatGPT 복구 체크포인트(`PyTorch 2.10.0+cpu`)는 출처 분리 원칙에 따라 로컬 `2.12.1+cpu` 실행과 혼합하지 않았다.

---

## 1. ChatGPT 인계 주장별 독립 검증 판정

| 항목 | ChatGPT 주요 주장 | Neon 독립 재검증 결과 | 판정 |
|---|---|---|---|
| **H1. Run 1 수치 및 인계 상태** | 원본 81/88, Exp2 24+12, Exp3 24; B3 `0.218071`, C2 `0.242316`, B2/B4 `0.314974`, C3 `0.339297`, C0 `0.831729`; C3 HOLD 18/LIVE 0; B3 HOLD 41/LIVE 19; C6 강등 C3 3/4 vs B3 0/4 | 로컬 81개 JSON 전수 독립 재계산으로 소수점 6자리까지 100% 일치 확인 (`independent_handover_audit.json`). 확증 시드 `62001..62012` 접촉 0건 확인. | **`VERIFIED`** |
| **H2. E3 진단 IndexError** | `_probe_supercritical_domain`의 `tr['live_nus'][0][s.slot_id][0]`이 0-dim tensor에서 `IndexError` 발생 | `task-284` 원본 traceback과 코드 77행 직접 대조 확인. LIVE 보유 E3 생애 7건이 정확히 이 진단 호출 시점에서 중단됨. | **`VERIFIED`** |
| **H3. A1 무부모 Blocked 부작용** | 부모 LIVE=0일 때도 `_module_separated_momentum_step`에서 `amode != 'blocked'`가 `alpha_self`를 끔 | 독립 재현 결과 부모 0개, 동일 gradient에서 `max|Normal - Blocked| = 0.0003035` (1스텝) / ChatGPT 설정 `0.0037139` 확인. `Normal - Sham = 0.0`. C3의 `Blocked - Normal = 0.006885`는 인과적 지식 효과가 아니라 학습률 버그 산물. | **`VERIFIED`** |
| **H4. A2 `s_aug` 정보 누출** | Blocked에서도 `s_aug`의 `phi_live`, `dsum_live`가 HOLD의 `phi_k` 입력에 잔존 | 실제 `run_operator_single_v23(..., acq_mode='blocked')`에 부모 `s_aug` 슬라이스(`33..37, 57`)만 `+1.0` 섭동 시 `max|Δphi_k| = 0.249241`, `max|Δdz| = 0.027305` 변동 확인! Blocked가 `phi_k` 경로의 부모 정보를 차단하지 못했음. | **`VERIFIED`** |
| **H5. A3 고정 직교 회전 Sham 누출** | 고정 직교 회전+roll이 정보를 보존할 수 있음 | **독립 정량 반증**: 선형 표적 회귀에서 Normal test $R^2 = 1.0000$, 기존 고정 직교 Sham test **$R^2 = 1.0000$ (정보 파괴율 0%!!)**! 반면 시간 순열(time-shuffled) Sham은 test $R^2 = -0.0146$으로 완전 정보 파괴 확인. 기존 B3의 Sham 대비 차이는 정보 누출로 인해 과소추정되었거나 왜곡됨. | **`VERIFIED` (정량 확증)** |
| **H6. A4 구조·인프라 결함 7건** | B2/B4 설정 중복, C0 활성 용량/리플레이 비대칭, P17 digest 불완전, Stage1 평가 편향, v2.2/v2.3 명칭 혼동, Runner 불균등 재개/stage_probe 미저장 | 코드 전수 대조 완료: ① `make_arm_config('B2')`와 `('B4')`는 `arm_name` 외 모든 필드 동일; ② C0은 `use_inner_anchor_replay=False`라 리플레이 부재와 용량이 교란됨; ③ P17 digest는 `obs_end`만 해싱; ④ `rkg_3stage_curriculum` 평가가 `clock=0`(Stage1) 편향; ⑤ Runner 불균등 배치 재개 시 초기화 위험 및 `stage_probes` 미보존 확인. | **`VERIFIED`** |

---

## 2. ChatGPT 보고서를 넘어 Neon이 추가로 발견한 3대 근본 메커니즘

원시 Run 1 데이터를 슬롯·블록 단위까지 추적한 결과, 기존 연구의 세 가지 핵심 미스터리가 정확히 해명됐다.

### 발견 1. 왜 `C2_Replay_Only` (`0.2423`)가 `C3_CKP_EBRD` (`0.3393`)를 이겼는가? — **HOLD 공적응 절단(Amputation) 충격**
- `rkg_3stage_curriculum` root `51002`의 프로브 곡선 (`b0 → b1 → ... → b8`)을 대조하면 충격적인 사실이 드러난다:
  - `C2_Replay_Only`: `b0 = 0.1113` → `b1 = 0.2317` → ... → `b8 = -0.0940` (`AUC = 0.0288`)
  - `C3_CKP_EBRD`: **`b0 = 4.8400` (!!)** → **`b1 = 1.3649`** → `b2 = 0.1021` → ... (`AUC = 0.2769`)
  - `C3` root `51001`: `b0 = 0.6847` vs `C2` `b0 = -0.0936`!
- **원인**: `C3`의 `slot 0`은 블록 38~63 동안 **25블록 연속 `HOLD` 상태로 `L_obs`에 `w = 0.25~0.55` 비중으로 결합**돼 있었고(`mean_recent_b_gain = +1.7538`, `cred_p = 0.7456`; `B2` root `51002`는 `+2.8434`), 기저 모델 `f0/f1`이 이 미승격 `HOLD`에 강하게 공적응했다.
- 그런데 e-process 임계값 미달로 `LIVE` 승격을 못 한 상태에서 프로브 진입 직전 `rkg_interventions_v23.py`가 `HOLD`를 일괄 회수(`retire_slot_single_v23`)하자, **기저 모델에 `+4.84` NLL 규모의 절단 충격(amputation hole)**이 발생해 신규 학습 초반 2~3블록을 망가뜨렸다!
- **결론**: `HOLD`가 추론·학습 손실 `L_obs`에 비영 가중치로 결합된 채 장기 체류하면 ① 기저 공적응이 순수 반사실 이득 측정을 오염시키고, ② 미승격·퇴출 시 기저 예측을 파괴한다. **`HOLD`는 반드시 `w_infer = 0.0`의 순수 Shadow 후보여야 한다.**

### 발견 2. 왜 `C3`은 18개 HOLD에서 LIVE 승격 0건이었는가? — **4중 원인의 정량 분리 (Phase B2)**
- `C3`의 최종 HOLD 슬롯 원시 상태(`51001`: 34블록, `cred_p = 0.8418`, `gain = +0.653`, `log E = 2.759`; `51002`: 25블록, `cred_p = 0.7456`, `gain = +1.754`, `log E = 2.706`; `B2 51002`: 25블록, `log E = 3.417`)는 **후보의 품질 부재가 유일 원인이 아님**을 증명한다:
  1. **누적 `birth_rank` 알파 소진**: 초기 스테이지 전환(블록 20, 40)에서 조기 퇴출된 `HOLD`들이 `birth_rank`를 `3, 4, 5, 7`로 끌어올려 `log(m(m+1)/0.05) = 5.48 ~ 7.02`까지 임계값이 폭등했다.
  2. **단일 스칼라 블록 e-process의 극저 검정력**: `p = 0.80` 승률에서도 블록당 기대 로그 성장률은 `+0.15 ~ +0.18 nats/block`에 불과하여 `5.99` 도달에 **34~40 연속 블록**(한 커리큘럼 스테이지 20블록의 2배!)이 필요했다.
  3. **비정상 스테이지 전환과 고정 `HOLD` 체류 충돌**: 스테이지가 20블록마다 바뀌는데 인증에 35블록이 걸리니, Stage 1 지식이 Stage 2 진입 전에 결코 지식 버스에 올라갈 수 없었다.
  4. **선행 후보 0개 → 재귀 합성 0건**: 첫 번째 슬롯이 막히니 이후 모든 조합·능선 초기화·메타 가소성 경로(`ema_lp_with_prior = 0.0` 전 생애!)가 한 번도 가동되지 못했다.

### 발견 3. 왜 `B3`는 생애당 평균 `1,337초`(22분)가 걸렸는가? — **Depth-2 재귀 Lie-차분 호출 지수 폭발**
- `B3`에서 LIVE 슬롯이 5~6개 누적되자 `run_operator_single_v23`의 `max_depth = 2` 재귀 호출이 `slot 5 → 5 parents × 2 → 4 grandparents × 2`로 **스텝당 최대 50배 연산 폭발**을 일으켰다(`C3 81s` 대비 `16.4배` 느림!).
- 수학 명세 본래 의도대로 **직접 출력 $\Delta z_p^{\text{dir}}$에 대한 Depth-1 Lie-차분 호출**로 제한하면 표현력을 유지하면서 연산량을 ~10배 절감할 수 있다.

---

## 3. 남은 E3 2생애 처리 방침
- 로컬 원본 Run 1 (`81/88`, `PyTorch 2.12.1+cpu`)과 ChatGPT 복구 산출물 (`5/7` 완료 + `2/7` 56/64 체크포인트, `PyTorch 2.10.0+cpu`)은 서로 다른 PyTorch 마이너 버전에서 생성되었으므로 무검증 혼합하지 않고 출처별로 영구 분리 보존한다.
- 차기 Phase A~D 과학 연구를 지연시키지 않기 위해 기존 결함 엔진의 잔여 2생애 추가 복구 대신, **인과 대조군 결함과 아키텍처 근본 한계를 모두 교정한 후속 아키텍처(OMEGA v2.3-RPC)**의 설계·구현·개발 실험으로 즉시 진행한다.
