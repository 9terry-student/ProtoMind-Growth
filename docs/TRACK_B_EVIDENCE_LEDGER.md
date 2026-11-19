# ProtoMind Track B 실험 증거 원장

## Origin v0.6 · 2026-11-10 UTC

**TESTED / EXPERIMENTALLY SUPPORTED (예측·오용 제어·재검증 복원) / PARTIALLY SUPPORTED (다단계 계획 이득)** · 공식 v0.5 3시드(`157/8101`, `283/9301`, `409/10901`) 동결 체크포인트를 기반으로 6개 시나리오(`E5`, `E5-Null`, `E5-Shift`, `E5-Changed`, `E5->E5-Changed->E5`, `E5->E5-Null->E5`) × 3시드 × A/B/C/D 4개 조건 = **72회 연속 의사결정 루프 본 확인 실험** 완료. 전체 회귀 테스트 `55 passed, 7 skipped`(CUDA 전용 7개 제외 전수 통과), 시드 0의 24개 실행에 대한 프로세스 중간 종료(`--stop`) 및 복구(`--resume`) 비트 단위 일치 검증 `24/24 PASS`.

- **온라인 관계 모니터 및 상태 전이.** 환경 이름·물리식·하드코딩 간선 없이 에피소드 분리(`0::2` 선택 vs `1::2` 독립 확인, `independent()` 강제)만으로 `CANDIDATE`, `ACTIVE`, `SUSPENDED`, `PENDING_REVALIDATION` 4단계 상태 전이를 수행했다. 원본 v0.5 간선 가중치(`original_edge`)와 본체 모델(`model`)의 SHA-256 해시는 72/72 실행 모두 불변(`True`)으로 보존되었다.
- **정적 환경(`E5`, `E5-Null`, `E5-Shift`, `E5-Changed`).** `E5`에서는 오탐 중지 0건으로 B·C·D가 동일 성능(`succ 0.5648`, `err 0.2611`, `1-step MSE 0.007544`, Node-only A `0.015135`)을 유지했다. `E5-Changed`에서는 조건 D가 해로운 간선 `(1, 1)` 중지·도착 세포 일관성 마스킹(`coherent_target_masking`)·개정 간선 `(1, 2)` 재활성화를 통해 1-step MSE를 B `0.040353` → C `0.021608` → **D `0.016580`**($d = -5.137$ vs C)으로 낮추고, 최종 목표 오차도 C `0.4926` → **D `0.4513`**($d = -0.954$ vs C, 3시드 모두 D < C)으로 개선했다. `E5-Null`에서도 D의 1-step MSE(`0.008634`)와 오용 빈도(`0.0193`)가 C(`0.009716`, `0.0378`) 및 B(`0.011925`, `0.1127`)보다 낮았다.
- **다단계 온라인 레짐 전환(`E5->E5-Changed->E5`, `E5->E5-Null->E5`).** 초기 `E5` 워밍업 직후 1회만 검증하는 정적 조건 C는 이후 레짐 전환을 감지하지 못해 중지 0건(`susp = 0.0`)으로 B와 동일하게 퇴화했다. 반면 온라인 적응형 조건 D는 `ACTIVE -> SUSPENDED -> PENDING_REVALIDATION -> ACTIVE(개정 [1, 2]) -> SUSPENDED -> PENDING_REVALIDATION -> ACTIVE(원본 [1, 1] 복원)`의 전 주기를 수행하여, `E5->E5-Changed->E5`에서 1-step MSE(`0.019698 -> 0.015702`), 잘못된 관계 사용 빈도(`0.0435 -> 0.0227`, **47.8% 감소**, $d = -15.000$), 적응 필요 경험 수(`144.0 -> 72.0` 스텝, **50.0% 단축**, $d = -3.000$)를 모두 개선했다. `E5->E5-Null->E5`에서도 1-step MSE(`0.011486 -> 0.010453`), 최종 목표 오차(`0.2825 -> 0.2812`), 적응 경험 수(`192.0 -> 136.0` 스텝), 오용 빈도(`0.0796 -> 0.0537`)를 모두 개선했다.
- **계획 성공률과의 분리 및 한계 보존.** `E5->E5-Changed->E5`에서 조건 D는 시드 0과 시드 2에서 B/C보다 낮은 최종 목표 오차를 보였으나, 시드 1의 레짐 전환 과도기(중지 후 독립 확인 완료 전 구간)에서 2개 에피소드 성공 차이(`33/60 vs 31/60`)가 발생하여 3시드 평균 성공률이 `0.5389`(A `0.5333` 대비 우위, B/C `0.5500` 대비 `-0.0111`)를 기록했다. 1-step 예측 개선과 다단계 이산 목표 달성률의 차이를 숨기지 않고 분리 보고한다.

[Source ZIP](https://drive.google.com/file/d/10Dn9RpwApT7uiP7o0uR-lpKt_CU-YeVT/view) · [Results ZIP](https://drive.google.com/file/d/1ZVA_RJPhWwnZKBh2UJ2PhJ7J-xtr3_eK/view) · [검증 상세](TRACK_B_V0_6_VERIFIED_REPORT.md) · [구현 패키지](../track_b_v06/README.md) · [확인 실험 요약](../results/v06_confirm/v06_comparison_summary.json) · [시드별 결과 CSV](../results/v06_confirm/per_seed_comparison.csv)

## Origin v0.5 · 2026-11-06 KST

**TESTED** · E2/E5/E5-Null × 3개 시드 CPU 및 실제 Tesla T4×2 각각 9/9 완료. CPU 34 passed·CUDA 7 skipped, T4 워커당 41 passed. v0.4 소스 64개 파일을 그대로 포함했고, v0.4 E4-Negative의 원형 오인 승인 2/10과 독립 감사 잔존 1건을 CPU에서 재현했다.

- **관계 발견.** CPU A2 82개 승인, CUDA 82개 승인. CPU E5의 설계된 0→2 쌍 3/3 승인. E5-Null CPU 27개·GPU 27개 승인으로 잔차 기반 Hold의 특이성 한계를 확인했다. 개념 계보, 경험 출처, 실행 간선은 서로 독립된 구조로 보존했다.
- **예측과 행동.** CPU E5 Node-only→Graph 최종 1-step MSE 0.011715→0.009280. 실제 계획 CPU 46→50/90, CUDA 46→50/90. CPU 고정 전문가는 50/90. CPU 단일 간선 제거로 64/870의 첫 행동이 바뀌었고, 사전 기록 검산 870/870이 일치했다.
- **전이.** CPU E4 원본 간선 26개 중 2개, E4-Negative 원본 간선은 0개 재검증을 통과했다. 노드 승인만으로 관계 유효성을 보장하기 어려웠다.
- **재현성.** Kaggle CPU shadow↔CUDA 경험 해시 9/9, ID 독립 후보 96/96, 공통 후보 판정 96/96, 승인 간선 82/82. 본체 학습·라우팅은 CUDA에서 실행했고 간선의 Ridge 적합은 CPU에서 실행했다.
- **실패 보존.** 평가 초기 상태가 공유된 첫 CPU 계획 결과를 폐기했다. Kaggle v1·v2 CUDA 초기화 실패 로그를 보존했다. v3에서 CUDA 실행과 계획 검산을 다시 확인했다. Notebook Drive 자동 업로드 상태는 `KAGGLE_SECRET_UNAVAILABLE`. 공식 파일은 Drive 이름·부모·크기·MD5를 재확인했다.

[Source](https://drive.google.com/file/d/1aupn0Q-1Hn-61vsbPb5Xynbbf0W7yH83/view?usp=drivesdk) · [CPU](https://drive.google.com/file/d/1qh_DsT_OKZ2sGFLGSo7BtjEVTp3OTjLb/view?usp=drivesdk) · [GPU](https://drive.google.com/file/d/12svl7HcGwdDsX5EghDOsnRzfjNxTo6Mu/view?usp=drivesdk) · [노트북](https://drive.google.com/file/d/1ntuh5LScy4VRKDX9qAOP0GuIp2UM8otF/view?usp=drivesdk) · [검증](https://drive.google.com/file/d/1hRb56jAzpRF-0Nauy2BgPLEuYQnH8fIP/view?usp=drivesdk) · [검증 상세](TRACK_B_V0_5_VERIFIED_REPORT.md) · [Kaggle v3](https://www.kaggle.com/code/terryterry9/protomind-track-b-origin-v05-t4x2/versions/3)

## Origin v0.4 · 2026-11-06 KST

**EVIDENCE.** CPU 및 Kaggle Tesla T4×2에서 각각 12/12 확인 실험 완료. CPU 30 passed·CUDA 6 skipped, T4 워커 각각 36/36. 두 장치별 워커에서 독립 프로세스 중단·복원과 CPU↔CUDA Adam 상태 소유권 검증을 통과했다. v0.3의 공식 9개 산출물 해시 및 ZIP 무결성을 재확인했고, 보존 체크포인트로 Full 결정 323건과 손실을 일치 재생했다.

- **구조 재현성.** Kaggle CPU shadow ↔ CUDA에서 온라인 경험 12/12, 유형별 변경 건수 9/12, 모든 승인 사건과 ID 독립 계보 3/12 일치. 로컬 CPU ↔ CUDA에서는 유형별 9/12, 모든 승인 사건 및 계보 6/12. v0.3 유형별 5/12와 비교해 숫자는 개선됐지만 잔차 Final MSE 최대 절대차는 약 .009478로 같은 규모다. 동결 후보 321개 모두 인코더에서 처음 수치 차이가 났고 승인 차이는 0건. 가중치 교차 21/648 승인 변화, 평가 장치만 교체 시 0/648. 독립 학습의 첫 구조 분기는 후보 집합 8건, 검증 손실 1건.
- **정체성.** CPU 현재 본체에서 최초 잔차 세포 손상 19/30, Anchored 4/52, Action-Effect 9/50. CUDA에서도 잔차 17/24, Anchored 7/50, Action-Effect 7/48. 관측은 세포×분포이며, 생존과 지지 영역이 다르다. 동결 본체는 동일 세포의 평가 개입이다.
- **정렬.** E4 원형 재승인·독립 감사 CPU와 CUDA 각각 10/10, CPU Final MSE 직접 .119991 → 자율 정렬 .006328. E4-Negative 양 장치에서 2/10 오인 승인, 독립 감사에서 CPU 1건·CUDA 0건 잔존. 이 오인식은 후속 대조에 유지한다.
- **검증 예산.** 같은 활성 수집 정책의 CPU 순차 검증은 추가 행동 35.7% 절감, 거짓 승인 12→10, 유용 미승인 54→56. CUDA는 36.4% 절감, 거짓 승인 11→9, 유용 미승인 58→57, 감사 미결 승인 1→2. 순차 검증의 장치 간 판정 일치는 공통 후보 232/249로 고정 235/249보다 낮았다.
- **P17.** CPU에서 최종 예측 검산 192개 경로의 오차 0. 세포를 차단하면 768개 평가자 개입 상태 중 31개에서 행동이 바뀌었다. E4에서 정렬 교란은 151/192 행동을 바꾸고, 세포 차단은 6/192 행동을 바꿨다. 경로 설명과 기능적 동일성 검증을 분리했다.

공식 근거 · [Source ZIP](https://drive.google.com/file/d/1ShPrEruTRHZOur1h8KX2Kj8p8x4X1WbK/view?usp=drivesdk) · [CPU Results](https://drive.google.com/file/d/1LVRcbLQIqNOvJgX-rCQoRhy1TBS55fhD/view?usp=drivesdk) · [GPU Results](https://drive.google.com/file/d/19xEHC2L6qbnQArT99o06krvCWmosAHLO/view?usp=drivesdk) · [Validation](https://drive.google.com/file/d/1kSozUWwh79d3bQUmg8qQ8Ray6zSs9Ds5/view?usp=drivesdk) · [Structural Stability](https://drive.google.com/file/d/1ukZJqi05WtTbVjiKADDaQiY8mAd0PBHm/view?usp=drivesdk) · [Concept Identity](https://drive.google.com/file/d/111W2SsxbBtw4v6RmQFcz-0Gp7y_aQTJ8/view?usp=drivesdk) · [Autonomous Alignment](https://drive.google.com/file/d/1fPAiEceyHCn8CUdLKuYOHrs70ylwWqAp/view?usp=drivesdk) · [Adaptive Validation](https://drive.google.com/file/d/13xcvc_-_2GFH4VaY4LK80mDSIbsePToE/view?usp=drivesdk)

GPU ZIP SHA-256 `70e18b18e60acd763bee6c7ed9ab0f1375c10a413136857d76e10bc04a9655e2`. Kaggle 자동 업로드는 `KAGGLE_SECRET_UNAVAILABLE`. 인증된 Drive API로 GPU ZIP을 별도 보존했고 릴리스 10개 파일의 이름·크기·부모·MD5를 확인했다. [Kaggle 실제 실행](https://www.kaggle.com/code/terryterry9/protomind-track-b-origin-v04-t4x2/versions/1)

## Origin v0.3 · 2026-11-06 KST

**EVIDENCE — CPU/GPU 실제 확인 완료, 단 구조·전이 가설은 혼합 결과.** 기존 v0.2 48회 독립 정책 실험과 달리, v0.3은 E0/E1/E2/E3 네 환경 × 시드 3쌍 = **CPU 12회, GPU T4×2 12회 확인 실험**이며 각 실행의 **12개 구조 비교군은 공통 Random 온라인 행동 스트림·본체 배치를 공유**한다. v0.2와 직접 승률 비교나 독립 관측 144회라고 해석하지 않는다.

- 검증서 [Origin v0.3 Validation](https://drive.google.com/file/d/1cU8w6wBT9JxFCE696FrDoNV2fZKmo3y7/view): CPU 24 passed, CUDA 5 skipped, 프로세스 중단/재개. GPU Kaggle v2 두 Tesla T4 워커는 **29 tests passed each**, 확인 실험 12/12, GPU ZIP 내부 `gpu_execution_status.json` `experiment=PASS`, 2워커 exit 0, initial cells 0·pretrained weights 0. GPU v1 첫 실행에는 Adam 상태 소유권 공유로 장치 이동 테스트 실패, **수정된 v2에서 재검증 PASS**. 원본 실패 로그는 CPU 결과 보존으로 보고됨. Kaggle Secret `KAGGLE_SECRET_UNAVAILABLE`은 업로드 문제로 실험 실패 아님. 별도 인증 Drive API로 업로드·검증.
- 공식 원본 ZIP 독립 확인: [Source ZIP](https://drive.google.com/file/d/1d_u_-8987nYm6nQY99T5BLtmtCvcxEdD/view) 91,894 B, SHA-256 `5560cf0f7cbebabee1dc8ac45bc1ac082862a878bbfef58fe5a8a30306ac5d8b`, 51개 멤버 CRC PASS; [GPU ZIP](https://drive.google.com/file/d/1Ijdsw7EEv_wWoyv4bO-Jz2f048520Riv/view) 70,667,802 B, SHA-256 `3a29cef17ba2a281abab55f65e699a0335a93c0cef5c886262e04a120b85ede8`, 2,765개 멤버 CRC PASS. GPU ZIP 12개의 `/confirm/.../result.json`과 worker logs를 읽어 확인했다. 9개 v0.3 산출물의 Drive 존재를 직접 확인; Drive MD5 재조회·CPU ZIP 전체 원시 파일 재계산까지 했다는 뜻은 아님.
- [Concept Lifecycle](https://drive.google.com/file/d/1QjT3ZfzapB77fcNqzX9VF9n8AowHm5kd/view): v0.2 Live 64개를 과거/현재 본체, 최초/현재 계수, 옛/새 라우팅에 교차 적용. 동일 옛 적합 데이터로 현재 본체에 다시 적합 시 Final 39/64, gain 변경 40/64 개선. 최초 계수의 한계 기여가 초기 본체에서 더 큰 경우 Final 38/64; 지원 반경 축소로 Final 26/64 개선. 따라서 **본체 갱신에 따른 잔차 노화는 부분 지지되나 모든 원인이 단독 식별된 것은 아님**.
- CPU 모든 수정군: 신규 셀 15, Refit 54, Revision 6, Hold 248. 별도 구조 변경군: **Split 11, Merge 10, Retire 3**. 독립 *사후 재감사*에서 Refit 53/54, Revision 6/6, Split **8/11** (실패 3건), Merge 10/10, Retire 3/3 승인 기준 통과. 부모·자식·과거 Snapshot 계보 및 보호된 회수 차단 구현. Split의 최초 gate 통과와 후속 독립 감사 성공은 다른 상태.
- [교차 검증](https://drive.google.com/file/d/1cU8w6wBT9JxFCE696FrDoNV2fZKmo3y7/view): 동일 후보 69개, 조합 36개에서 수집 정책×강건성 분포×16/32/64행×gate 변형. 32행에서 Active·동일 Robust 승인 42/69, 거짓 승인 8/42; Active·변형 Robust 35/69, 거짓 승인 4/35. Self·변형 Robust 25/69, 거짓 승인 2/25. 무조건 탐색 표본 확대가 승인 안정성을 보장하지 않았고, 유용 후보의 거절도 증가하는 tradeoff 확인.
- [Cross-Environment Transfer](https://drive.google.com/file/d/1h2W92I8ZoX3hyByzNTk3ygiItl_O0Mb8/view): E2는 E0와 일부 행동-좌표 전이 성분을 공유, E3는 E1의 일부 잠재 동역학을 공유하도록 환경 설계. **평가자만 공통 성분을 알고 Core에는 숨김**. E0→E2 공유에서는 세포 제거 대비 원형 재사용 전체 MSE 0.05893→0.05821로 제한적 이득, 반전에서는 악화. E1→E3 공유 원형 사용은 0.03639→0.04029로 악화. 적응 후 원형 재사용 검증 **0/48 승인**. 이는 일반적인 새 환경 가족 간 개념 전이 성공의 증거가 아님.
- E2 순서가 필요한 2-step 숫자 목표: CPU 공유에서 Random 3/113, 1-step greedy 3/113, 비세포 2-step 91/113, Live 세포 2-step 100/113. 그러나 첫 Live 셀 제거는 **102/113**으로 더 나았고, GPU 공유에서는 세포 91/113 vs 비세포 93/113. **다단계 계획의 유용성은 지지되나 세포/관계의 고유 이득은 확립되지 않음**.
- [Interpretability](https://drive.google.com/file/d/1AwY5c5hkyq3RKwHW2eNhXfjwsUJY3Dad/view): 기계적 출력 재구성 최대 절대 오차 E0~E3 약 2.98e-8~1.79e-7(CPU); 기능적 환경 결과 예측은 훨씬 부정확하고 **CPU E1 행동 변경 시 역할 설명 MSE가 변화 0 기준보다 악화**. 관계 후보는 두 셀의 동시 제거와 엉켜 있고 독립 edge 효과는 검증하지 않음. 개념 ID와 생애·근거·실패 사례를 read-only 조회 가능.
- trace 원본 50,420,602 B → gzip 5,806,961 B (**동일 v0.3 기록에서 손실 없는 압축 8.68배**), 별도 ID 인덱스 15,648,610 B. v0.2 48개의 trace 총량과 v0.3 12개의 로그 총량을 직비교해 구조적 압축 효과로 주장하지 않음.
- **핵심 재현 경고:** GPU/CPU 온라인 행동·관찰의 공통 바이트는 12/12 일치, 하지만 Full 변경 유형별 집계가 같은 시드는 **5/12**뿐; Final MSE 최대 절대 차이 약 **0.00948**. 수치 차이에 의한 구조 분기가 해석 재현성의 새 연구 문제다.

**상태 판단:** v0.3의 구현·CPU·GPU 수행 및 Drive 보존은 완료. 다만 일반적 자율 개념/언어 없는 보편 지능/환경 간 불변성의 발견은 증명되지 않았다. 다음 가설은 backbone drift에 견디는 개념 표현, 필요한 경우만 검증 예산 확대하는 순차 gate, 환경 간 개념 정렬·독립 relation edge 효과, 장치별 구조 결정 안정성.

[공식 Track B 폴더](https://drive.google.com/drive/folders/1h26OEu_xXRcRhk0FsQLwY2xrhwGu8PQ6) · [CPU Results](https://drive.google.com/file/d/1kTBD25bR8Yn5BuOq2L0IeFM8bAV93myB/view) · [v0.2→v0.3](https://drive.google.com/file/d/1MLFhRxLYDRIKffcD_mI96zQRHdhcld0u/view)

## Origin v0.2 · 2026-11-06 KST

**EVIDENCE** · E0/E1, 8개 arm, 독립 모델·환경 시드 3쌍. CPU 48/48 및 Kaggle Tesla T4×2 48/48, 장치별 온라인 행동 49,152회. CPU 회귀 17 통과·CUDA 전용 4 건너뜀, T4 워커당 21 통과. v0.1 원본은 별도 CPU/GPU 48/48 재현했고 v0.1 CPU 원본의 경험 해시·곡선·평가·Live·활성화가 48/48 일치했다. v0.2는 CPU와 GPU의 경험 해시가 32/48 일치했고 Final MSE 최대 절대 차이가 .00424였다. step 181에서 별도 프로세스로 학습을 재개했다. [검증서](https://drive.google.com/file/d/1Xhj1bOJNUboVTyzRUGmwTME1IC4OmptZ/view?usp=drivesdk) · [CPU 원시 결과](https://drive.google.com/file/d/12vYA-WRdKO_sW604_iEPR7u-VvrbjL0g/view?usp=drivesdk) · [GPU 원시 결과](https://drive.google.com/file/d/1wMmZ6C7d2KARYNJW12sGfZVmYcGizkg2/view?usp=drivesdk) · [Kaggle 실행](https://www.kaggle.com/code/terryterry9/protomind-track-b-origin-v02-t4x2/versions/1)

- **자율 검증** · 후보 적합·훈련·Hold·보호·프로브는 에피소드별로 분리했다. Self/Active는 각각 2,304개 승인 근거를 모두 실제 정책 행동에서 수집했다. CPU 신규 승인/Revision/독립 감사 손상은 External 9/6/1, Self 10/3/0, Active 10/2/2다. GPU는 10/6/1, 10/3/0, 8/3/1이다. Active는 768회에 걸쳐 승인용 시험 행동을 골랐다. CPU 근거리 라우팅 표본은 562개로 Self 182개보다 많았고, Active E0의 두 승인이 보호 감사에서 손상으로 분류됐다. [자율 검증](https://drive.google.com/file/d/1nG1qDDSyUoGK4WA0CydlJG18uZbWdhml/view?usp=drivesdk)
- **학습 진전과 행동 효율** · 외부 고정 프로브를 정책과 격리하고 같은 과거·현재 모델을 두 방문 블록에 교차 적용했다. E1 Active CPU의 이동 블록은 .00159 악화됐고 고정 프로브는 .00882 개선됐다. E1에서 자기 프로브 대비 강건 프로브의 잡음 행동은 CPU 91회, GPU 89회 적었다. E0 Transfer는 두 장치에서 Random이 강건 프로브보다 낮았다. [v0.1과 v0.2 비교](https://drive.google.com/file/d/1yP5bXeYqzjUcc4FozIc40m_oFA4xe7qW/view?usp=drivesdk)
- **구조와 비용** · 공통 스트림·훈련 배치·fit 상한과 4,304개 조정 계수 상한을 통제했다. 실현된 활성 수·검색·라우팅 비용은 달랐다. E0 동적·고정 전문가 순위는 장치에 따라 바뀌었다. E1에서는 CPU/GPU 모두 용량 상한 일치 비세포가 더 낮은 Final MSE를 보였다. E1 Hold 생략은 동적 Hold보다 악화됐다. CPU 확인 trace는 187.85 MB, checkpoint는 67.85 MB, GPU allocator 최대는 68.76 MB다. [비교와 비용](https://drive.google.com/file/d/1yP5bXeYqzjUcc4FozIc40m_oFA4xe7qW/view?usp=drivesdk)
- **P17 개입** · CPU에서 제거/교체 출력의 사전 등록 최대 오차는 2.38e−7, greedy 행동 예측은 3,997/3,997 일치했다. 실제 관찰 변화는 더 큰 오차를 보였다. Final에서 제거 이득 16/64, gain 변경 Transfer 11/64다. 반례는 경계, 대체 라우팅, 현재 본체 기준 재적합 및 과거 Snapshot으로 조사했다. 3-step 수치 목표에서 세포 개입이 행동열을 바꿨고 성공률의 일관된 증가를 입증하지 못했다. [개념·개입·계획](https://drive.google.com/file/d/13Vj6iX7gGSy1iHwj-wxnJeO-qcEAaMsT/view?usp=drivesdk)

**범위** · 수치 잔차 표현·지원·승인 기준을 제공했다. 두 합성 환경과 gain 변형에서의 기능을 기록했다. 해석의 정확한 경로 검산과 새로운 상황의 실제 효과 예측은 구분한다. Track A 직접 코드 재사용 0개이며 Snapshot/Live 및 Hold 원리를 Track B 독립 수치 구현에서 계승했다.

[소스 ZIP](https://drive.google.com/file/d/1QOAAmi6y7QNeiCd_uQcmAG9ov-fh2Ott/view?usp=drivesdk) · [코드 셀 전용 노트북](https://drive.google.com/file/d/166jv-Ir65ky-g41zdxKjnN-DOBZLmmqY/view?usp=drivesdk) · [공식 Track B 산출물](https://drive.google.com/drive/folders/1h26OEu_xXRcRhk0FsQLwY2xrhwGu8PQ6)

## Origin v0.1 · 2026-11-06 KST

**EVIDENCE** · 독립 Track B 패키지는 E0 결정론 및 E1 비선형·부분 관측 환경에서 수치 관찰과 정수 행동으로 온라인 경험을 수집했다. 제공한 구조는 이력 MLP, 관찰 분포 예측, replay, 탐색 규칙, 수치 거리 라우팅과 국소 잔차 셀이다. Track A의 승인 witness나 정답 ID는 사용하지 않았다. [실험 소스](https://drive.google.com/file/d/1p2RWk5yuL9AgTh_LlaO61GplBVsfjXie/view?usp=drivesdk)

- CPU 회귀 10 통과·2 CUDA 건너뜀. 등록 실험 48/48 완료. 모델/환경 시드 137/2101, 271/3301, 389/4901. 매 실행 1,024개 온라인 전이, 합계 49,152개, 외부 라벨 0개. 48개 재실행에서 경험 해시·학습 곡선·Final/Transfer·Live 세포·활성화 집계가 일치했다. step 181에서 실제 프로세스 중단·복구도 수행했다. [CPU 원시 결과](https://drive.google.com/file/d/1MQfio6XAQzMOf5pVImqRHNTYAU5Blss0/view?usp=drivesdk)
- 세포 0개로 시작. 제안 142건 중 신규 승인 44건, Revision 승인 32건, 거절 66건. 실제 행동 예측에 쓰인 세포 41개, 활성화 5,218건. 행동 경로 49,152/49,152, 세포별 근거 연결 6,117/6,117. [Concept Formation Trace 분석](https://drive.google.com/file/d/1MNaCM_sghUJkYVaExqGm3Htu2f1RzdAM/view?usp=drivesdk)
- 셀 제거로 실제 다음 행동과 관찰이 바뀐 셀×상태 비교 192/1,205건. 라우팅 강제 변경으로 E0에서 2건. Final에서 제거하면 오차가 커진 셀 33/44개, 계수 변경 Transfer에서 38/44개. 나머지에서는 제거가 유리했다. 0계수 교체 시 로그가 예측한 본체 출력과 최대 절대 차이 0. 계산 경로에 대한 검증이다.
- E1 비세포에서 Prediction Error 탐색의 잡음 행동 비중 69.8%, Learning Progress 14.5%, Random 19.9%. Final MSE는 .07267, .06183, .06126. E0 동일 경험의 세포 우회에서 세포 실험군 평균 MSE는 모두 악화됐다. E1 Learning Progress 세포군의 평균 MSE는 세포 우회 시 개선됐다. [연구 분석](https://drive.google.com/file/d/1zu8pqUW3_C6Y9qzls7aanPABDnwA6eop/view?usp=drivesdk)
- Kaggle Tesla T4×2, 실험 48/48 완료, 워커당 회귀 12 통과, step 181 복원 확인. GPU 온라인 전이 49,152개. 노트북 자동 업로드는 `KAGGLE_SECRET_UNAVAILABLE`. 인증 Drive API로 별도 보존 후 이름·크기·부모·MD5 확인. SHA-256 `83c84e56a63ddb8101eee46661630ec4bc6011615e25d65ed6c3518fc9b0a74f`. [GPU 결과](https://drive.google.com/file/d/1J2wQZVF2-cvh0pmRLZodg7U2fH2LQ5vu/view?usp=drivesdk) · [Kaggle 실행](https://www.kaggle.com/code/terryterry9/protomind-track-b-origin-v01-t4x2/versions/2)

**범위** · 세포는 행동 조건부 잔차 보정 가설이다. 개입의 범위는 단일 스텝, 두 합성 환경 가족, 세 시드와 변형 계수다. 세포의 활성화·전이·선택 민감도와 일반 의미 개념 형성 및 장기 행동 이득은 별도 평가 대상이다. Hold별 고정 중심 대조는 적합 계수와 행 수를 맞췄다. 전체 학습 중 고정 전문가와의 용량·계산 일치 비교는 후속 실험이다.

**다음 가설** · 탐색 정책의 이동 창 진전 추정치를 고정 독립 프로브와 비교한다. 경로 지원·용량·계산을 통제한 고정 전문가와 동적 세포를 독립 환경 변화에서 비교한다.

[공식 Track B 산출물](https://drive.google.com/drive/folders/1h26OEu_xXRcRhk0FsQLwY2xrhwGu8PQ6) · [검증 보고서](https://drive.google.com/file/d/1ob-qRedmB1U703NBloBmnqAUV4cFW-Dx/view?usp=drivesdk)

## 공식 자율 연구 C15~C21 · 2026-11-19 증거 색인

| 기록 | 보존된 결과와 적용 범위 |
| --- | --- |
| C15 V1 | R4 식별 불가능성과 반례 기억 효과의 인과적 혼동으로 SCIENTIFIC_HOLD. 원본 슬롯과 영수증을 유지한다. |
| C15 V2 | 합성 진단 Track 1에서 R4 표현 재사용의 긍정적 개발 증거. Track 2에서 직접·합성 예측의 괴리, 레짐 혼합과 갱신 승인 문제를 확인했다. 자율 지식 재사용과 재구성의 선행 증거로 기록한다. |
| C18 · ag-c475b793092854c5 | 독립 개발 검증 20승·4무·0패/24쌍. 외부 Director가 설계한 합성 세계와 탐색 정책을 검증했다. |
| C19 · ag-f193b65195fe4639 | H-P18-C19-THRESHOLD-MASS-VS-MINIMAX-SINGLE-PROBE-V1. 개발 16시드, threshold_mass 대 minimax 13승·3무·0패. 최소 12승, 단측 정확 이항 p=0.0106353759765625. Reviewer VERIFIED_RESEARCH, 시드별 원시 결과 일치, Supervisor와 Critic 검증 완료. 역할 실행 0.00498250초와 Supervisor 검증 0.01279540초를 합한 영수증은 0.01777790초/20초다. Codex 역할 응답 시간은 별도다. |
| C20 · ag-bc7fdd3d01eb46d8 | 개발 24쌍에서 21승. 독립 Reviewer VERIFIED_RESEARCH. 고정 fixture에서 성공 버킷의 세분화가 outcome_count 순위를 바꾸는 조건을 외부 문제에서 검증했다. |
| C21 · ag-94d8efa143414624 | VALIDATE_PROPOSAL에서 WAIT_PROTOCOL. 사전등록은 대립 승률 0.8을 가정했다. 연속 후보 배치의 첫 선택 패스 집합 6~19, 둘째 14~19를 대조하면 두 행동 레이블 회전 모두 엄격한 승리는 ID 6~13의 8/20이다. 24쌍 중 17승 기준의 실제 fixture 검정력은 약 0.002204이다. 원래 제안과 슬롯을 남기고 신규 설계에만 새 사전등록을 적용한다. |

C18~C20은 외부 지정 탐구 성과다. C15 V2는 별도의 합성 진단이다. Core의 자체 질문, 검증된 신규 원리, 사람에게 알려지지 않은 발견은 이 결과에서 승인하지 않았다. 원본 증거는 [공식 사이클 스냅샷](../research_snapshots/antigravity/cycles)과 [휴대 원장](../research_snapshots/antigravity/registry/events_snapshot.jsonl)에 연결한다.

회귀에서 보존할 과거 결함에는 JSON 내부 이스케이프, 종료 이벤트 불완전 및 UNKNOWN_OUTCOME, 24개와 3개 시드의 불일치, 발급 전 검증 누락, 세계 매핑 누락, Executor 검증 전 false와 Supervisor 사후 검증의 혼동, Reviewer Contracts.port_id 구현 문장 노출, 거부 판정의 사후 승인, 고정 해시 전용 재현의 한계, 역할 종료·복구·백업의 중복 실행 위험이 포함된다. partition v1의 선언형 범위와 상태 구분은 [운영 기록](CODEX_AUTOMATION_RUNBOOK_KO.md)을 따른다.
