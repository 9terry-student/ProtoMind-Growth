# Unified Rev 4 단일 동결 DEV 계약

보완 명세 및 unified.py를 구현 대상으로 한다. 종전 Rev4 문서의 단계별 실행 조건을 이 계약으로 교체한다. 공식 R4-0 통과까지 R4-1 및 R4-2는 HOLD다.

## 1. Root 및 정보 경계

| 등록 | 지위 |
|---|---|
| 270001,270002 | 관측 완료 공학 Smoke 전용. 기존 270001..270008 범위는 신규 평가로 재사용하지 않음 |
| 271001..271008 | Rev2.1 및 Rev3 관측 완료 DEV. 기존 확인 목록에 잘못 포함한 범위를 철회 |
| 271009..271024 | 기존 격리 표기에 포함된 나머지 범위. 열람·실행 및 신규 확인 등록 없음 |
| 272001..272008 | Rev31 W1/W2 관측 완료 DEV |
| 275001..275004 | Research 005 PoC 관측 완료 DEV |
| 276001..276008 | 신규 Rev4 DEV 전용. 이번 검증에서 생성·접근 0 |
| 확인 | R4-2 이후 별도 계약에서 미공개 신규 집합을 등록 |

모델과 옵티마이저의 입력은 [B,T,3] 사실 전이뿐이다. 세계 ID, 참 법칙, 숨은 상태, 구적 값, 평가 개입 결과는 평가자에 격리한다. 평가자 전용 대체 사실 궤적은 동결 체크포인트의 개입 경로에서만 사용한다. Pair=0, 특권 추가 전이=0, 초기 K0는 비어 있다.

환경은 Rev31 Stage B의 생성기를 사용한다. 16 laws/root와 32 probes/law. 모든 양성 환경의 지원 행동은 U[−.85,.85]이며 훈련 질의는 지원 구간 및 OOD [|a|=.85..1] 교번. 평가에는 독립 4-step 사실 과거와 동일 과거 위 마지막 행동쌍을 사용한다. 16개 지원 내 쌍과 16개 지원 외 쌍이다. W2 주 타깃은 관측 이력 조건부 기대효과, G64/G128 evaluator RMS<1e-6. W1·W2의 세대2 계보는 aligned 8개 및 opposite 8개다. W_IND, W_TABLE, W_NULL의 법칙은 Stage B와 동일하다.

## 2. 작업 목록과 순서

U=Rev4_LCEBOF, B=U_Blocked, K1=U_K1Only, K2=U_K2Only, O=U_OpenLoop, S=U_NoSmooth, R=N1_Rev31_EBOF, D=B006_Delta_NLL, C=Copy_Init. K2Only도 자기 분지의 계승을 켠다. B는 두 분지의 전달을 끈 채 독립 훈련한다. O는 U와 동일 훈련 후 OpenLoop로 평가하며 동일 사실/RNG 조건에서 훈련 θ 비트 일치를 확인한다. D/C/R은 원본 Stage B와 단일 AdamW lr=.005를 적용한다.

| 단계 | 환경과 정확한 암 | 작업 및 노출 |
|---|---|---|
| R4-0 | (W1,W2,W_NULL) × (270001,270002) × (U,B,K1,K2,O,S) | 36 jobs, 4 windows×B2×3×48=1,152/job, 합계 41,472 |
| R4-1 | (W1,W2) × 신규 DEV 8 × (U,B,K1,K2,O,S,R,D,C) | 144 jobs, 80 windows×B4×3×48=46,080/job, 합계 6,635,520 |
| R4-2 | (W_IND,W_TABLE,W_NULL) × DEV 8 × (U,B,K1,K2,S) | 120 jobs, 5,529,600 사실 전이. C6a·NovelFreq 신규 훈련 0 |

R4-0의 K1Only 대 R 비트 패리티는 동일 입력 및 RNG에 대한 별도 기제 검사다. D/C 경로는 고정 카나리와 Stage B 소스 readback으로 확인한다. 모든 36 job의 clone-resume bit parity, 전체 크기 FP64 게이지, 엄격한 Null/zero-parent/Parent-OFF/Restore, 평가자 구적 RMS, 파라미터 3,600 이하 및 API 정보 경계를 확인한다. C4a는 실제 학습 체크포인트에서 G2/G3, −2.5 및 추가 양·음 스케일, K1 단독·K2 단독·공동을 기록한다. 근접 동률 및 유한 정밀도 표준화 경계를 감사한다. R4-0에서 하나라도 실패하면 R4-1 HOLD다.

R4-1은 W1·W2 모든 양성 게이트와 W1 비열등성 및 W2 절제를 통과해야 R4-2 평가 후보가 된다. 러너 및 공식 R4-0은 독립 감사 후 동결한다. 기준이나 분할을 바꾼 실행은 새 계약으로 등록한다.

## 3. 지표 계산

오차는 (예측 조건부 행동 효과−평가자 기대효과)²다. Probe 평균 후 법칙과 root에 동일 가중을 둔다. All/In-Support/OOD를 모두 저장한다. 각 T=(4,8,12,16,24)의 MSE E를 다음처럼 적분한다.

    AUC = (2 E4 + 4 E8 + 4 E12 + 6 E16 + 4 E24)/20.

T24 ZeroRatio는 같은 집계 단위에서 MSE 평균을 Zero-Contrast MSE 평균으로 나눈다. C1 W2의 조건별 비율은 한 root·세대 안에서 계산한다. root별 비율 평균과 전체 분자/분모 비율을 모두 남긴다. Zero denominator 0은 Null 계약의 MSE 항목만 적용한다. 승은 엄격한 음수 차이만 인정한다. C3 CI는 root 8개의 쌍 차이에서 100,000회 paired bootstrap (NumPy PCG64 seed 20261127, percentile [2.5%,97.5%])으로 고정한다. W1 비열등성은 같은 재표집의 95th quantile을 사용한다.

## 4. C1–C5, W1 비열등성 및 W2 절제

| 항목 | 비교 및 판정 |
|---|---|
| C1 W1 | U,B 각 암의 전체 root 평균 T24 MSE가 세대마다 Zero의 ≤.50이고 대응 D보다 작다. root별 결과도 모두 저장 |
| C1 W2 | U,B 각 암의 모든 root·세대 T24 MSE가 Zero의 <.50이고 대응 D보다 작다. 종전 U의 8/8을 B에도 적용 |
| C2 기제·경계 | 신설 과학 게이트 없음. 인과 입력 경계, 평가자 격리, 원장 무결성 및 K1 parity는 R4-0 기술 조건 |
| C3 | G2 U 대 독립 훈련 B. 환경별 aligned/opposite 각각 최소 6/8 및 paired 95% CI 상단 <0. G3 별도 보고 |
| C4a | G2/G3 동일 U 체크포인트 Related 대 게이지 등가. 효과 raw 최대 절대 차, AUC 차, 로그밀도 차 각각 <1e-12 FP64. Restore 및 Parent-OFF 직렬화 차 정확히 0. 영 부모 vs None 효과 및 로그밀도 <1e-12. K2 strict-null 변형 조건부 이력 및 효과 차 0 |
| C4b W1 | 같은 U의 G2 Related가 Blocked, Wrong, Unrelated, Sham, Sham_OrthRot 및 독립 훈련 C에 대해 각각 paired 평균 우위. 8개 root별 승수도 기록 |
| C4b W2 | 동일 6개 대비 각각 paired 평균 우위 및 ≥6/8 승. Unrelated를 주 게이트로 유지 |
| C4c | 분지별 가상 잔차 MSE, 기저 참여비 랭크, held-out 교사/봉인 불일치 MSE. 랭크>1.50은 종전 진단 목표로 보고 |
| C5 | G3 Related-child가 G2-Blocked-child, 비게이지 형제, 경험 없는 G1 복사, 부모 없음 네 조건 각각 paired 평균 우위. W1 ≥7/8, W2 ≥6/8. 스케일 형제 별도 진단 |
| W1 비열등성 | U−R의 All 정규화 AUC per-gen root 쌍대 평균 단측 95% 상한 <+.001, G1–G3 모두. .001은 과거 .0276/.0141/.0207의 약 4–7% 및 비전이 한계 .005의 1/5. 이번 계약의 신규 사전 고정 마진 |
| W2 절제 | U가 K1 및 O 각 암을 G1–G3 All AUC에서 세대별 8/8 및 쌍대 평균 우위. S와 K2 단독은 진단으로 전수 보고 |

C4의 비교는 기준 U 체크포인트의 세대1 부모 순서쌍 P₁ 전체를 교체한다. Wrong/Unrelated는 같은 느린 모델과 동일 전이 예산으로 대체 사실 support에서 두 분지 모두 다시 학습한다. 관련 원본과의 기능적 cos²을 분지별 가상 입력에서 기록한다. Natural-Opposite는 보조다. Restore는 변환 전 두 부모를 비트 복사한다. Sham에는 기존 Stage B Gram 고유벡터 좌표의 교번 부호 반사를 적용해 가중치 노름 및 가상 RMS를 보존한다. 동일 RMS로 재조정하는 OrthRot은 Stage B 구현대로 로컬 RNG=310004 후보 512의 첫 유효 기능 cos²<.25, 양의 에너지 후보를 고른다. K2는 이 알고리즘을 dimension=17과 32×17 설계에 적용한다. w_inline만 교체한다. 영 연산자에는 동일 값을 두고 퇴화로 표시한다. 비영 행에 유효 후보가 없으면 그 통제를 미완료 처리하고 공동 통과를 인정하지 않는다. 양 분지 조작이 주 대비고 각 분지 단독을 함께 기록한다.

C4c의 held-out은 별도 사실 접두어에서 K1 compositional 대 봉인 효과를 계산한다. K2는 동일 T와 같은 접두어에 대해 지원에서 고정한 비봉인 교사 신호 및 봉인 신호를 각각 필터·예측에 사용한다. 모형별 가중치는 지원 로그 가중치로 고정하고 구조를 다시 선택하지 않는다. 교사 β원본은 진단 경로에만 둔다.

C5의 Related-child는 P₁ 순서쌍과 관련 세대2 지원에서 P₂를 구성한다. Blocked-child는 P₁ 없이 같은 세대2 지원, NonGauge-child와 scale-child는 같은 P₁에 각각 실제 alternate swap/scale 세대2 지원을 준다. Unexperienced_Copy_K1의 K1은 역사적 명칭의 세대1이며 실험에서는 P₁ 순서쌍을 세대3에 바로 전달한다. 두 분지 중 하나만 교환하는 실험은 보조다. G3에는 G1 참조와 원시 경험을 두지 않는다. 각 길이 T에서 같은 G3 지원 및 타깃을 쓰며 다음 세대 부모는 항상 T24에서 봉인한다.

## 5. R4-2와 원시 관리

W_IND 및 W_TABLE의 G2 U−B All 평균 정규화 AUC 각각 ≤+.005. G3과 All/In/OOD를 보존한다. W_NULL 자체 훈련 U에서 각 세대의 root 균등 평균 효과 MSE가 T24≤.030 및 strict T8>T16>T24이고 전체 지원 사후확률 π(N_K2)가 strict T8<T16<T24이어야 한다. 개별 root와 다른 암 및 W1 제로샷도 각각 기록한다.

C6a는 동결 느린 θ만 W1↔W2의 신선한 K0=∅에 이식하여 동일 시드 Scratch와 Gen1 초기 AUC를 비교한다. C6_NovelFreq는 W_IND Gen2를 새 Gen1처럼 시작하고 W1 donor, W2 donor, Scratch의 U/K1/K2 All/In/OOD와 기저 진단을 기록한다. 두 실험의 신규 훈련은 0이다.

체크포인트·옵티마이저·RNG, source/eval SHA, 전이 원장, w0/w20/w40/w80 raw·theta, 계산 시간/메모리, K2 d,m,γ,ω와 flip row(a=−.8,0,+.8), 구간별 및 모든 개입 원시 결과를 보존한다. 조건 미달과 무효를 각각 상태로 기록한다. R4-2 이후에도 독립 확증은 별도 시드 등록과 승인 단계다.
