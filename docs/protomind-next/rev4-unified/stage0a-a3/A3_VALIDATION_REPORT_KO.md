# Stage 0a A3 검증 결과

전체 Stage 0a는 STAGE0A_NOT_EXECUTED다. 관측 완료 root 276001의 W1/W2 로컬 FP64 카나리가 통과했다. Kaggle 환경 및 나머지 14개 작업은 실행하지 않았다. optimizer.step은 0이며 신규 DEV와 확인 시드에 접근하지 않았다.

## 실행한 검증

| 항목 | 결과 |
|---|---:|
| A2 자체검증 ST1–ST5 | 통과 |
| 합성 공학 검사 | 19/19 |
| 노트북 내장 ZIP의 바이트 일치 및 두 코드 셀 컴파일 | 통과 |
| 로컬 노트북 입력 누락 및 실제 verify 하위 프로세스 실패 | 2/2, ZIP과 HOLD 보존 |
| 합성 완전 자료의 과학적 실패 및 수집 후 JSON 훼손 | 과학적 FAIL과 판정 거부 구분 |
| 카나리 K32 원장 / K48 원장 | 30 / 30 |
| 보관 효과 재생 최대 절대 차 | 5.154273452490088e-9 |
| 보관 타깃 재생 최대 절대 차 | 2.220446049250313e-16 |
| K32/K48 최대 적분 차 / Z2 | 5.2089588997944725e-6 |
| K32 미래 관측 변화 최대 | 0 |
| K32 부모 게이지 최대 | 7.49400541621981e-15 |
| K48 미래 관측 변화 / 게이지 최대 | 0 / 7.549516567451064e-15 |
| 반복 계산 및 실제 후보 역순 개입 | 모든 비교 항목 정확 일치 |

로컬 Linux/WSL2에서 Python 3.13.18, torch 2.10.0+cpu, NumPy 2.1.3, SciPy 1.16.3으로 실행했다. 세 분할 입력의 스트리밍 해시와 원래 ZIP의 결합 SHA-256을 대조했다. 처음 원본 ZIP으로 실행했을 때 A3 초기 코드가 등재 파일 수를 29로 기대해 카나리 수집에서 HOLD했다. 원본 매니페스트의 28개 파일과 매니페스트 자체를 구분한 뒤 새 실행에서 카나리가 통과했다. P1/P2/P8 수치 기준, 신경망과 과학 점수는 두 시도에서 동일했다. 최초 실패의 종료 코드, 부분 결과와 실패 로그를 보존했다.

## 재현 자료

Git에는 소스, 노트북, 실행 계약, 합성 시험, 두 시도의 원시 JSON과 매니페스트를 보존했다. 두 시도의 전체 파생 NPZ·로그 ZIP은 다음 Drive 파일에 보존하며 원본 실험 ZIP과 체크포인트는 포함하지 않았다.

- 통과 카나리 SHA-256 729f248051063b33956d9f4887ea1b8a1729d77900e8cffbe6a51d55b8950c8c. [로컬 카나리 원시 ZIP](https://drive.google.com/file/d/13O90y0Q7L9zkCneBCNTJVBbKh224N0e5/view)
- 최초 HOLD SHA-256 4c8f3589fc9ef77ddce4bfd5f5a577a236ceef45c1a1368b925ef6b656d747ef. [최초 HOLD 부분 원시 ZIP](https://drive.google.com/file/d/1y-EmnRSsSZa_6mRLzFMpvjd1DjvviNYT/view)
- A3 소스 ZIP SHA-256 9e9b134fd21aecb9182cd7c7f8ad467c826e61ebbb1286c01c75afc6fbfa91b9. [소스 ZIP](https://drive.google.com/file/d/1-jtRXDHlFROKWLeW8FWLaP_M_aclrlYQ/view)
- A3 노트북 SHA-256 b484602c229eec3051a5bf829da931e2f24592cf5e3ba75452c8b6f81f35d7da. [Kaggle 노트북](https://drive.google.com/file/d/1ojA9mY1uiXcaqo_szJpKHVgEecUGfvMF/view)

모든 Drive 파일은 다운로드 readback에서 SHA-256이 일치했다. 로컬 원본 A2 ZIP 및 노트북도 사용자 제공 SHA-256과 일치했고 A2 노트북 내장 ZIP은 A2 독립 ZIP과 바이트 단위로 같았다.
