# PM-ASTRA Research 006 Q1 · SRPD V3 혼합 런타임 최종 개발 판정

2026-11-30 KST · 64개 전향 DEV 환경 · 독립 증거 감사 PASS

**AMD-1 판정은 `TARGET_IMPROVEMENT_NOT_DEMONSTRATED + REFUTED_VS_A_frozen`이다.** GR04 legacy의 통합 분류도 같다. B는 사전 등록된 Sham 대비 위험 개선과 낮은 유해 승인율을 입증했다. A frozen보다 위험이 높았으며 Fixed 대비 개선은 미입증이다. 적절한 유보의 기준을 통과하지 못했고, W2에서 정보가 충분한 기여 환경이 1개여서 유용 승인 기준은 AMD-1에서 판정할 수 없었다. `UPDATE_VALUE_CLAIM`은 `NOT_SUPPORTED`다.

## 증거 완전성

| 원본 | W1 | W2 | 유효 | ZIP member |
|---|---:|---:|---:|---:|
| Kaggle BASE28 | 28 | 0 | 28 | 257 |
| Kaggle DELTA | 4 | 16 | 20 | 185 |
| Colab1 DELTA | 0 | 8 | 8 | 75 |
| Colab2 DELTA | 0 | 8 | 8 | 75 |
| 전체 | 32 | 32 | 64 | 592 |

누락 0, 최종 무결성 실패 0, 중복 환경 0, ZIP 중복 경로 및 CRC 실패 0이다. 처음 Kaggle에서 완료된 28개 checkpoint와 marker의 SHA256이 `base_completed`와 28/28 일치했다. 분할 당시 시작만 했던 W1 환경 4개(`409982`, `468503`, `521301`, `961221`)는 Kaggle DELTA에서 완료됐다. 두 실패 trace 파일은 서로 다른 환경·시각의 경로에 있고 내용 SHA가 동일하다. 두 환경 모두 이후 완전 검증됐다. 전체 원장은 786,752 레코드와 393,216개 서명 사실을 담고 있다. UPDATE/DECISION/TEST의 확인 수는 98,304/98,304/196,608이며 world reissue와 tail repair는 각각 0건이다.

7개 정책 `B`, `A_frozen`, `Sham`, `Fixed`(W1 `Mix`, W2 `K2`), `BL1`, `Shadow`(UPDATE 차단), `noCV`(통제변량 제거)가 196,608 TEST 행 전부에 있다. `K1`, `K2`, `Mix`의 추가 열은 후보별 평가용이다. B의 배포 결정은 실제 UPDATE 신용을 사용한다. A는 동결 SR-DEV-1 contextual stack이다. Sham은 관측 결과 대신 사전 BL1 수준을 사용하며 행동 정보와 통제변량을 제거한다. Shadow는 전 셀에서 근거 부족으로 BL1을 사용했다.

## 동결 통계 판정

환경이 독립 단위다. W1과 W2 각각 32개, 결측 0이다. H1–H3의 지지 검정은 `L(B) − r·L(대조)`의 평균이 낮아야 하고, 반증에는 `r=1` 평균이 높아야 한다. 방향별 Holm 단측 α=.05를 적용했다. 아래 경계는 Welch-t와 9,999회 family 내 환경 재표집 bootstrap-t 중 보수적인 값이다. 표의 효과와 경계 단위는 ×10⁻³이다. [동결 통계 계약](https://drive.google.com/file/d/1LbZpPAcFfhDEVdMGLScaVY9bJi0FoRNd/view) · [V3 공식 계약](../srpd-v3/SRPD_V3_OFFICIAL_CONTRACT_KO.md)

| 가설 / 대조 | r | 평균 B−대조 | 지지 평균 D / 상한 (α) | 반증 하한 (α) | 판정 |
|---|---:|---:|---:|---:|---|
| PD-H1 / A frozen | .95 | +6.123 | +6.846 / +7.429 (.05) | +5.368 (.01667) | **REFUTED** |
| PD-H2 / Sham | .98 | −4.274 | −3.777 / −2.656 (.01667) | −5.386 (.05) | **SUPPORTED** |
| PD-H3 / Fixed | 1.00 | +0.974 | +0.974 / +1.904 (.025) | −0.046 (.025) | **NOT_DEMONSTRATED** |

H3 반증 방향에서 Welch-t 하한은 +0.0446×10⁻³이고 bootstrap-t 하한은 −0.0462×10⁻³이다. 동결 규칙이 선택한 하한은 0 아래여서 Fixed 대비 열세도 확정되지 않았다. 표준오차, Welch 자유도, 관측 t, 개별 방법 경계는 `ANALYSIS.json`에 있다.

**PD-H4는 AMD-1과 GR04 모두 `NOT_DEMONSTRATED`다.** 아래는 채점 가능한 384개 결정 cell의 결과다. 각 기준은 환경의 aᵢ − R₀nᵢ를 가족 동일 가중으로 분석했다. 98.75% 단측 경계는 선형화 효과 단위다. 보고용 비율은 family 동일 가중 분자를 동일 가중 분모로 나눈 값이다.

| PD-H4 기준 | W1 분자/분모 · 기여 환경 | W2 분자/분모 · 기여 환경 | 균형 비율 · 기준 | AMD-1 지지 / 반증 경계 | AMD-1 | GR04 |
|---|---|---|---|---|---|---|
| (b) 유해 승인 | 1/68 · 32 | 1/19 · 15 | 2.30% · <10% | 상한 −0.00430 / 하한 −0.15644 | **PASS** | PASS |
| (c) 유용 승인 | 58/58 · 32 | 0/1 · 1 | 98.31% · >50% | — | **NOT_EVALUABLE** | PASS |
| (d) 정보 불충분에서 유보 | 124/134 · 32 | 172/191 · 32 | 91.08% · >90% | 하한 −0.16670 / 상한 +0.24118 | **NOT_PASSED** | NOT_PASSED |

(c)의 GR04 지지 하한은 +0.37508다. W2의 한 환경만으로 두 family에서 유용한 재사용을 선별했다는 결론을 내릴 수 없다. AMD-1은 이 기준의 지지와 반증을 모두 보류한다. .7/.9 검출력 민감도에서도 W2 기여 환경은 각각 1/0이다. (b)의 비율은 승인에 조건부인 관측 위해율이다. Rademacher 대칭 귀무 진단의 환경 평균 승인율은 1.82%였으며 판정에는 사용하지 않았다.

**UPDATE_VALUE_CLAIM은 AMD-1 및 GR04 모두 `NOT_SUPPORTED`다.** H2는 지지됐고 Sham의 유용 승인율 0%는 B의 22.14%보다 낮았다. H4 지지 조건은 충족하지 못했다. H2는 결과 Y, 행동 정보, 통제변량을 함께 바꾸므로 세 효과를 개별적으로 식별할 수 없다.

## W1, W2와 런타임 민감도

각 행은 환경 평균의 B−대조 TEST 위험이다. 단위는 ×10⁻³이며 음수는 B의 위험이 더 낮음을 뜻한다. 아래 표와 그림은 탐색적이다. `Kaggle 전체` 행의 평균은 48개 환경을 동일 가중했고, 별도 Kaggle-only 계약 재계산은 W1/W2를 동일 가중했다.

| 집단 | n | B−A frozen | B−Sham | B−Fixed | B−noCV |
|---|---:|---:|---:|---:|---:|
| 전체 | 64 | +6.123 | −4.274 | +0.974 | −2.199 |
| W1 Kaggle | 32 | +1.905 | −6.413 | −1.815 | −4.108 |
| W2 전체 | 32 | +10.340 | −2.135 | +3.764 | −0.291 |
| W2 Kaggle | 16 | +9.863 | −2.109 | +3.207 | −0.689 |
| W2 Colab1 | 8 | +11.728 | −1.503 | +5.343 | +0.441 |
| W2 Colab2 | 8 | +9.905 | −2.820 | +3.297 | −0.226 |
| W2 Colab 통합 | 16 | +10.817 | −2.162 | +4.320 | +0.107 |
| Kaggle 전체 | 48 | +4.558 | −4.979 | −0.141 | −2.968 |

![W1 및 W2 런타임별 TEST 위험 차이와 환경 단위 구간](SRPD_V3_MIXED_RUNTIME_CONTRASTS.png)

W2는 세 실행 분기 모두 B가 Sham보다 낮고 A frozen과 Fixed보다 높았다. W2에서 Colab 통합과 Kaggle의 B−Fixed 차이는 +1.113×10⁻³ (비보정 95% Welch 구간 [−2.357, +4.583]×10⁻³)이다. 같은 Kaggle에서도 W1과 W2의 B−Fixed 방향이 반대였다. Kaggle-only 48개에 동결 규칙을 탐색적으로 적용한 결과 H1–H4 및 AMD-1 분류는 전체와 같았다. 이 subset에서는 GR04의 H4(c)도 W2 분모 0으로 `NOT_EVALUABLE`이다. W1은 Kaggle에만 있고 W2의 16/8/8 배정은 순서에 따른 비무작위 분할이다. 특히 각 Colab은 n=8이다. 분기 차이에서 CPU의 인과 효과를 분리하거나 수치 동등성을 검정할 수 없다.

Kaggle fingerprint는 자격 기록과 같은 `b42baab84d910c408a13c42e799191922c3002dd8b504fb739b81cc49c2ee0c5`다. Colab1/2는 서로 같은 `794c602da55a241c31cedd7f01e43ed777581b50ad148a91eb5631cd807954ee`이며, 자격 기록과 CPU flags/논리 CPU 수, 커널 및 NumPy와 PyTorch의 버전·빌드가 다르다. 원래 공개된 runtime policy는 `USER_APPROVED_MIXED_RUNTIME_UNQUALIFIED_COLAB`이다. 본 판정의 범위는 사용자 승인 혼합 런타임 전향 DEV다.

## 기존 NSKE 대비 과학적 발견과 한계

1. **B와 Fixed는 실제로 다른 재사용 정책을 실행했다.** 초기 R4 Connection 1.2 진단에서는 W1의 Mix 및 W2의 K2가 B와 Fixed에서 같았고 W2 K2 위해가 관찰됐다. 이번에는 384개 결정 cell 중 같은 후보를 배포한 경우가 34개, 전체 TEST 행에서는 22,524/196,608(11.46%)이었다. 환경을 넓혀도 Fixed를 이긴다는 H3는 지지되지 않았다. 다만 W1 평균은 Fixed보다 낮고 W2 평균은 더 높았다. [R4 Connection 1.2 기존 원시 감사](../golden-release-r4/GR_R4_CONNECTION12_INDEPENDENT_RAW_AUDIT_KO.md)
2. **실제 경험을 쓰는 절차는 Sham보다 개선됐고, 위해 승인 제어에는 지지가 있다.** 평균 TEST 위험은 B .020597, Sham·BL1·Shadow .024872, Fixed .019623, A frozen .014475, noCV .022797이다. B의 Sham 대비 위험은 약 17.2% 낮았고 A frozen 대비 약 42.3% 높았다. W1의 B−noCV는 −4.108×10⁻³, W2는 −0.291×10⁻³였다. 이 보조 대비의 패턴은 통제변량의 역할을 조사할 근거이며, 정보량이나 인과 메커니즘을 단독으로 식별하지 않는다.
3. **유보는 안전성과 기회 손실을 함께 보였다.** 87개 승인 중 유용 85, 유해 2, 중립 0이다. 297개 유보 중 277개는 정밀도 부족, 20개는 상대 이득 미확인이었다. 평가자 기준으로 유보 135개는 유용 기회가 없었고, 161개는 기회가 있었으나 검출력이 .8에 미치지 못했다. W2 Colab1의 유보 1개는 정보 충분 기회에서 발생했다. 정보 불충분으로 분류된 325개 중 승인 29개에서도 유용 27개가 관찰됐다. 따라서 평가자 검출력 분류와 사건별 배포 가치가 일대일 대응하지 않는다.
4. **W2의 제약은 행 수 하한보다 신용의 정밀도와 일치한다.** W1은 유용 기회 96개 중 58개, W2는 152개 중 1개만 정보 충분이었다. 어느 기회 cell도 UPDATE 16행 미만은 아니었다. UPDATE와 TEST의 최저 위험 후보가 서로 다른 cell은 W1 27/192, W2 46/192였다. TEST 최선 후보의 UPDATE 추정치가 유용성 경계 −δ에 도달하지 못한 기회는 W1 4/96, W2 31/152였다. 사전 정의 DECISION(TEST-0)에서도 B−Fixed 방향은 W1 음수, W2 양수였다. W2 TEST에서 IN은 B가 Fixed보다 낮고 OOD는 더 높았다. 이런 패턴은 불확실성과 실현 가치 불일치의 근거다. UPDATE의 실현 평가자 위험이 없으므로 표본 변동, 경험 대비와 평가값 사이 편차, 단계 간 효용 이동을 분해할 수 없다.
5. **내부 판단의 증거 범위는 동결 후보의 선택·유보다.** Core가 형성한 것은 환경·G·bin별 경험 신용, 후보 순서와 결정이다. 후보 K1/K2/Mix, 라이브러리·임계값·세계와 행동 스케줄은 연구자가 정의했다. TEST에서 GL256으로 구한 θ, 정보 충분성, 효과크기는 외부 평가자 값이다. 이번 실증은 예측 경로의 선택을 기록했으며, 자유 행동 조절이나 새 개념·과학 이론 형성을 입증하지 않았다. P17에는 경험과 결정의 경로를 관찰한 증거가 추가됐다. P18의 자율 가설 형성·개입·반례 갱신은 여전히 열린 질문이다. [연구 헌장](https://drive.google.com/file/d/1u1a_04Op3pdXovUbcjeN4U3ntdZnZyIk/view)

## 자원 및 실패 계정

| 구간 | Charged CPU h | Charged wall h | CPU 초/완료 환경 | worker group 최대 RSS |
|---|---:|---:|---:|---:|
| 원래 Kaggle | 17.5275 | 5.1197 | 2,253.5 | 2.901 GiB |
| Kaggle 분할 누적 | 9.3937 | 3.2189 | 1,690.9 | 2.888 GiB |
| Colab1 | 2.9570 | 2.1215 | 1,330.7 | 2.849 GiB |
| Colab2 | 3.0541 | 2.2446 | 1,374.3 | 2.849 GiB |
| 필수 감사 reserve 포함 합계 | **34.9322** | **9.3386** | — | — |

CPU 실행 charge 합계는 32.9322h, 병렬 임계경로의 wall charge는 원래 5.1197h + 분기 최대 3.2189h = 8.3386h다. 감사 reserve CPU 2h/wall 1h를 한 번 더한 뒤에도 한도 48h/12h를 충족했다. 잔여는 13.0678 CPU-h 및 2.6614 wall-h다. 실행 charge에서 원래 18.7168 CPU-h 예상보다 14.2154h가 더 들었다(1.76배). 네 구간의 charge에는 계약상 패키징 reserve가 포함되어 있다. 원래 Kaggle 종료분은 CPU 1,800s/wall 1,200s, 각 분할 종료는 각각 900s다. Kaggle 첫 분할 세션에도 동일 charge가 코드 경로상 포함된다. 이 reserve는 실제 ZIP 작업 시간의 측정값과 구별한다.

원래 실행은 `SESSION_INTERRUPTED`였고 이후 Kaggle 첫 분할도 539.162초 뒤 `SESSION_INTERRUPTED`로 기록됐다. `521301` 및 `961221`의 원본 오류 파일에는 world child 연결 재설정이 기록됐다. 원인으로 인계된 `SRPD_PKG` 누락은 이후 SPAWN_FIX가 main bootstrap에서 import 전 환경을 설치하도록 처리했다. 전달 ZIP에는 원래 자식 stderr의 `KeyError` 행이나 첫 분할 종료 직후의 worker별 CPU 스냅샷이 없다. 최종 분할 charge 33,817.172초에서 마지막 worker 4개와 마지막 패키징 charge를 뺀 2,563.577초에는 첫 세션, 그 패키징 charge, 감독·입력 검사가 섞여 있다. 초기 실패 CPU는 이 누적값에 들어 있지만 독립 수치는 식별할 수 없다. 실패 trace는 원본 ZIP에 있으며 분석 산출물에는 경로·해시·오류 종류가 있다.

환경의 완료 호출에서 측정한 `run_env` 평균 wall은 W1 1,590.7초, W2 893.9초였다. 같은 Kaggle DELTA 안에서도 W1 1,595.0초(n=4), W2 889.5초(n=16)였다. 이 타이머는 store 생성 모델 추론과 마지막 완전성 검사를 제외하며, 세계·선택기·평가·원장·I/O를 한꺼번에 센다. worker별 실제 CPU/RSS, 분기별 비용, 구간별 범위는 `RESOURCE_ACCOUNTING.json`에 있다. 환경당 charge는 감독·resume·reserve를 포함한 비율이다. 원 실험 기록에는 세부 작업 비용을 분리할 계측이 없다. 성공한 오프라인 감사와 분석 프로세스는 합계 CPU 약 1,166초, wall 약 444초였으며 원본 회수·문서 작성·게시 및 초기 오프라인 점검 시도는 이 계측에 들어 있지 않다.

## 후속 우선순위

Q2는 P/R/X/C/D의 경험량을 맞춰 부모 지식의 실제 인과 경로를 확인한다. Q3는 식별 가능한 변화와 관측상 구별 불가 조건을 두고, 모델 오류와 세계 변화 및 국소 갱신과 전체 초기화를 비교한다. OMEGA v4.2 RPI의 상태 제거·복원 실증은 후보 접점이다. ASTRA 통합의 효과와 비용은 미검증이다. [Q2·Q3 및 OMEGA 검토](SRPD_V3_MIXED_NEXT_RESEARCH_KO.md)

## 근거 회수와 무결성의 범위

원본 결과 폴더의 Drive 목록과 마운트된 Drive에서 스트리밍 복사한 바이트를 대조했다. ZIP 파일을 메모리에 올리지 않았다. `INTEGRITY.json`에 모든 member의 경로·크기·CRC32, 중복 경로 검사, 환경별 세 해시 및 검증 결과를 기록했다. 파일명과 Drive ID는 아래와 같다. [원본 Drive 폴더](https://drive.google.com/drive/folders/1X3mFBi9zX0dO50d7DLu1R0n87FeaJnFv)

| 원본 ZIP | Drive ID | 바이트 | SHA256 |
|---|---|---:|---|
| `SRPD_KAGGLE_BASE28.zip` | `1dwAyRJ6wKcbrwkgJewoXg2fRWkAYBij6` | 3,030,404,274 | `e94a2eea56189935862c0d5a85da3005a7c455a2d0fbbd5bcc4badc87b3a656c` |
| `SRPD_KAGGLE_DELTA.zip` | `12j21K2nyALYuG_CM2Cj17DA9ptMZzl5A` | 2,165,363,703 | `6afd135c781615bc9b04e3c29d1c4091a3c826125ccdd75dd9bc5b3987cde1f5` |
| `SRPD_COLAB1_DELTA.zip` | `1QWlR_D6hsyeuNlOTLFR3n_T3dP-HIt5O` | 866,513,388 | `8546c27cfaa45fb1ec1e67c5169b74b3bf0c71f4d7baea1715f6ab79e593d6be` |
| `SRPD_COLAB2_DELTA.zip` | `1E5kKeyPSVLwHVxrJgBtAyUCD4jI-Zmvf` | 866,337,321 | `fb44829b3426434951aa5a2f6d979e5aae12d9745ff82b85cfdae79ceaa29d8f` |

| 입력 | Drive ID | SHA256 |
|---|---|---|
| `SRPD_SPLIT_PLAN.json` | `1hgzUP19YWpWYx2NW2kx4wHAzueh6--DD` | `d1773fe28bf0e5154b1be7e88c209dc9533cd7191a976f2af345824dfb4ed2d2` |
| `SRPD_V3_SPLIT_RUNNER_MIXED.py` | `1VrZDyukVR0Eki62Eesk_lezHKtEac4LE` | `497722d0607bbc11e5ad9f62f3f5bc280272f40cb3283ab347d9c03d1ff84103` |
| `SRPD_KAGGLE_SPLIT_MIXED_SPAWN_FIX_ONE_CELL.py` | `17alhffbucTcquuwW2jhJlEpo3a2YlZqD` | `5fe2d4e90fc7a0bd9e5d172af832a3fb3587a0771891c3c9f1c8f6bf41d04578` |
| `PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip` | `1qoQBYZODay-6XOwET79TMV1vp4JVR9iJ` | `0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e` |
| `SRPD_EXECUTION_PACKAGE_V3.zip` | `13LTYFR8iZV-8m0D8wx7hxA_oEnueuNdV` | `12949f26247f4da736e8acd2b702b9fa560f1a7a97b4be34820927c8b1c06690` |

등록 파일 digest `8d99af53f1a173cc0eda8444b6cdc3bed2f4d24858af53daa49ee590d7e7a948`과 등록 109개 파일을 확인했다. R41 전체 ZIP의 SHA를 다시 읽고 동결 소스와 대조했다. 두 승인 원본, 상속 기록, 독립 감사 문서, 채택된 AMD-1, Golden 단일 Kaggle 지문 및 QUALIFY 11/11의 결합을 기존 게이트로 검증했다. 추출 TAU 48개 전달 동등성은 기존 독립 감사 범위로 계승했다. 이 증거의 QUALIFY 상태는 `QUALIFIED_EXTRACTED_TAU_PENDING_AUDIT`이며 TAU 원본 컨테이너의 검증 기록은 없다. SPAWN_FIX에 내장된 split runner의 바이트는 인계본과 같았다. 동결 계산 패키지와 승인된 분석 코드의 SHA를 유지했다. [V3 배포 커밋](https://github.com/9terry-student/ProtoMind-Growth/commit/fd4ea2ed921a424bfc16ff5e0ceb1ff68c7d1212) · [독립 감사 002](https://github.com/9terry-student/ProtoMind-Growth/commit/13d976234cb10d9f60b05aeddfca04563d0688e2)

ROOT·split plan의 HMAC과 승인에 결합된 기존 root 도출을 대조했다. BASE28의 원래 RUN/BUDGET/SHARD/ROOT와 각 checkpoint·marker SHA를 확인했다. DELTA는 branch 배정, 시작·검증 목록, 원래 BASE marker 재참조, 예산 원장, 기록된 실제 지문 및 branch 상태를 대조했다. 환경마다 복사본에서 `verify_complete()` 및 그 내부 `verify_env()`를 실행하고 모든 환경에서 ledger SHA 사슬·head, 결과 본문 SHA, 토큰·단계별 수, store SHA·sidecar, world issue/reveal·oracle query binding을 확인했다. 독립 교차 대조는 서명된 ticket과 사실의 commit·prediction 결합, 정확한 masked query와 세계 사건 identity, seal digest, DECISION/TEST 잠금 상태, Shadow/Fixed/Sham 및 B·noCV 실제 사용 arm을 검증했다. A frozen은 패키지·genesis·결과에 결합된 상태 SHA와 commit에 포함된 예측 수준으로 검증했다.

위 검증은 전달된 기록의 자기 일관성과 승인·해시 결합을 뒷받침한다. 원장 레코드는 SHA 사슬이고 reveal 영수증에 별도의 HMAC이 있다. 공개 결과 ZIP이 private ledger key를 제외하므로 그 영수증 HMAC은 독립 검산하지 못했다. Ed25519 ticket/fact 서명은 genesis 공개키와 승인된 환경 namespace로 확인했다. 세계 서명 키는 실행 정의상 결정론적이며 journal에 복구용 값이 있으므로, 서명에서 독립적인 제3자 인증이나 변조 불가능성을 추론할 수 없다. 외부 접근 부재나 모든 위험의 산술 재현을 새 모델·세계 실행으로 재검증하지 않았다. 원시 파일에 접근할 수 있는 신뢰 경계를 유지한다.

## 재실행 범위와 계측 개선

새 root/환경·모델 추론·훈련·optimizer·Golden·TAU 및 교차 런타임 qualification 재실행은 0회다. 오프라인 검증과 통계만 실행했다. 다음 실행에서는 store 생성·추론, 경험 처리, GL256 평가, 원장과 파일 I/O, 검증, 패키징을 별도 CPU/경과로 기록한다. 세션별 worker CPU/RSS 스냅샷을 append-only로 남기고, 완료 marker와 알려진 파일 해시를 재사용해 동일 환경의 중복 검증·대형 파일 읽기를 줄인다. 원시 기록을 새로 수집하는 후속 연구의 권고는 별도 문서에 있다. [Q2·Q3 권고](SRPD_V3_MIXED_NEXT_RESEARCH_KO.md)
