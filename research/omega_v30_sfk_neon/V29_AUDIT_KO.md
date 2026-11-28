# v2.9 KRO 추가 감사와 연구 계보 복구

2026-11-28 KST · Neon

## 원본과 해시

Drive의 매니페스트 36개 외부 파일과 원시 CPU ZIP의 283개 구성원이 일치했다. 기존 통합 체크포인트 ZIP은 별도 파일이나 원본 구성원 인덱스로 확인할 수 없었다. 6개 분할 ZIP의 외부·내부 해시를 각각 검증했고, 총 69개 구성원을 v2.9 본실험 원시 JSON의 출생 체크포인트 영수증에 파일명과 SHA-256으로 일대일 연결했다. 전체 합집합의 별도 해시도 보존했다. 이 인덱스는 통합 ZIP 자체의 압축 바이트 해시를 대체하지 않는다. [v2.9 자료 폴더](https://drive.google.com/drive/folders/1uebPlzeNrUdrkfTDjt8ElOhD1MTSADCg), [원본 SHA-256](https://drive.google.com/file/d/146WgRr9PDpeuLN9GvwUdIJjdqxjk4S-D/view)

기존 README 불일치는 원시 바이트에서 재현했다. Drive SHA-256은 `bc34caa7…`, Windows Git 체크아웃은 `c64e7ed5…`였다. Git 쪽 줄바꿈을 LF로 정규화한 내용의 해시는 Drive 원본과 같았다. 두 해시와 정규화 결과를 정정 인덱스에 넣고 기존 파일과 매니페스트를 유지했다.

Git 연구 파일의 패치는 그대로 적용했다. 마스터플랜 문맥이 일치하지 않아 원본 패치에서 추가한 19절만 기존 v2.8 하단에 덧붙였다. 적용 이전 원격 기준은 `59f47d78`, 원본 패치 헤더의 커밋은 `a7680dc7d34def0147165582b8027b547750cc11`, 복구 커밋은 `c2da9f7`이다. [v2.9 원본 패치](https://drive.google.com/file/d/1yZJxWknx94NVP5CYKRMIa1Vx0_Zff_Gg/view)

## CPU PyTorch 대 NumPy float64

공통 가중치와 입력에서 순전파 최대 절대차는 \(4.45\times10^{-16}\), 한 스텝 NLL gradient \(5.56\times10^{-17}\), Adam 1회 뒤 파라미터 \(2.29\times10^{-16}\)다. 28블록 matched-lifetime에서 6개의 출생과 3개의 인증이 같은 identity와 시점에서 발생했고 마지막 부모 선택도 일치했다. 누적 최대 백본 파라미터 차이는 \(1.34\times10^{-6}\), 인증 evidence 차이는 \(1.92\times10^{-7}\)이었다.

동일하게 초기화한 자식의 고정 백본 대조에서 부모 호출 효과는 NumPy +0.00120070944252915, PyTorch +0.00120070944252909 nats였다. 감사는 PyTorch의 초기 가중치·후보 RNG를 NumPy와 맞췄고, 옛 PyTorch 생애의 float32 BCE 표적을 float64 입력과 일치시키는 감사 전용 변환을 적용했다. 작은 표본의 대응 확인이다. v2.9의 270개 작업과 v3.0의 실험을 합산하지 않았다.

## v3.0에 이어진 과학적 제약

v2.9 부모와 자식은 같은 18차원 trace를 받는다. 같은 입력의 함수라는 점은 정보를 추가하지 않는다는 제약이며, 계산 재사용 및 표본 효율에는 여전히 이득이 있을 수 있다. 효용 게이트의 시험 후보 초기화 키는 `kro_gate_probe`, 실제 출생의 키는 `kro_revision`이다. 시험 상태와 Adam의 그대로 계승이 빠져 있고 새 시험과 lifecycle 인증의 독립 자료 경계도 별도로 검증해야 한다.

`K1X_null`은 M1~M4와 결정적 결합을 보존한 채 잡음을 더한다. 전체 인증을 오인증으로 분류할 근거가 없다. v3.0은 IID strict Null과 부분 예측 가능한 mixed 조건을 별도로 운영했다. 또한 Track A가 고정 입력 표현의 성과와 자율 구조 발견을 구분한 점, Track B가 경로 재구성·기능적 개입·독립 edge를 구분한 점을 계승했다. [Track A 원장](../../docs/TRACK_A_EVIDENCE_LEDGER.md), [Track B 원장](../../docs/TRACK_B_EVIDENCE_LEDGER.md)
