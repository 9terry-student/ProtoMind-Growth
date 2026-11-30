# NOUS-JEPA R009 — 01 모델과 수학 원리 (NOUS-CPS / CPS-0)

상태: DEV (독립 확증 아님). 브랜치 `research/nous-jepa-f009-nextgen`. R008 코드는 읽기 전용 import만 사용.

## 1. 지식 = 표현식 어휘

Core가 보유하는 지식은 **표현식 어휘** V 이다. 표현식은 공개 관측/행동 위의 결정적 연산 트리다.

| 노드 | 의미 |
|---|---|
| `("ch", i)` | 관측 채널 i 의 현재 값 x_i(t) |
| `("act", b)` | 행동 one-hot 1[a(t)=b] |
| `("prod", e1, e2)` | 곱 e1(t)·e2(t) |
| `("leak", p, e)` | IIR 누적 m(t) = p·m(t−1) + e(t) (현재 값 포함), p∈(0,1] |
| 연산 단위 U(args; P) | 템플릿: `("arg",k)` 와 `("P",k)` 슬롯을 갖는 트리. 후보 생성 시 전개 |

후보 문법 G(V, units): V 의 원소(=items)와 채널·행동을 재료로 최대 2개 연산(generic), 3개 연산(generic3), V10 템플릿(tailored), 그리고 각 단위 U에 대해 U(args), prod(U, ch), leak(U) 를 생성. 키(key)로 중복 제거.

**어휘 재귀**: 형성된 구조의 모든 하위 표현식이 V 에 items 로 추가된다 → 다음 sweep 에서 깊이가 "얕은 문법 × 반복"으로 증가. 깊이는 문법이 아니라 어휘가 만든다(X2-0 `nok` 에서 검증: 재귀를 끄면 gen2–4 0/10).

## 2. 승인 원리: 2부 부호 길이 (MDL/BIC)

목표 y_j (채널 j 의 다음 값, per-target) 에 대해 기본 열 B = [1, x_j] 와 승인된 특징 F 로 최소제곱. 후보 c 의 부호 길이 이득

```
ΔL(c) = (n/2)·log(RSS_F / RSS_{F∪c})  −  ½·log n  −  log|C|
```

- 첫 항: 데이터 부호 길이 감소 (가우시안 잔차)
- ½·log n: 계수 1개 비용
- log|C|: 후보 인덱스 비용 (후보 공간이 커질수록 승인 문턱이 올라감 → 문법 확장의 비용이 자동 반영)

ΔL > 0 인 최대 후보를 전진 승인. 벡터화: 현재 잔차 r 과 QR 로 직교화된 후보 열 c⊥ 에 대해 RSS 감소 = (r·c⊥)²/‖c⊥‖² 를 한 번의 행렬곱으로 계산 (청크 1500).

이후
1. **swap/delete**: 승인 집합의 각 원소를 제거/교체했을 때 ΔL 이 개선되면 수행
2. **극(pole) 정제**: leak 의 p 를 golden-section 으로 [0.3, 1] 에서 RSS 최소화 (메뉴 의존 제거)
3. **revisit sweep**: 최종 어휘로 전 채널 재형성

## 3. 연산 단위 발견 (CPS-3 시작점)

승인된 구조들을 일반화(채널 인덱스 → arg 슬롯, 극 → P 슬롯)한 뒤 모든 부분 템플릿의 출현 횟수를 센다. 압축 이득

```
gain(T) = count(T)·(size(T) − 1) − size(T)
```

(size = 연산 노드 수). 이득 상위 2개를 단위로 등록. 이는 "명명(renaming)" 이 아니라 **후보 공간의 형태를 바꾸는** 조작이므로, 실제 능력 향상인지 여부는 (a) 무작위 동일 크기 템플릿(shuf) 대조, (b) 구체 items 이월 대조, (c) 인간이 넓힌 문법(g3), (d) V10 맞춤 문법(tailored)과 비교해 판정한다 (X2-1).

## 4. 정보 경계

- Core(`code/cps/*`)는 세계·평가자 코드를 import 하지 않는다.
- 형성 판정은 EVALUATOR_ONLY: R008 `kcd.worlds7.structure_match(to_tree(s), target)`. 행동 포함 구조는 파서 제약으로 판정 풀에서 제외(D9-01).
- X3 의 질문은 Core 자신의 승인/차순위 후보로만 구성, 평가자 정답 미사용.

## 5. 통계 라벨

`code/scripts_r009/stats9.py` (pre-research 001 에서 복사, R008 규칙). 쌍별 로그비의 평균과 t-CI 를 지수화. 판정 순서: SUPPORT (ratio ≤ 0.8 이고 hi < 1) → SUPERIOR_SMALL (hi < 1) → INFERIOR (lo > 1) → NONINFERIOR (hi < 1.10) → UNRESOLVED. 비율 < 1 이 개선 (NMSE·위험·CPU).

## 6. 의도적으로 하지 않은 것

- gradient 학습(CPS-1, OMEGA history_gru)은 별도 승인 사항이므로 미실행.
- R008 코드 수정 없음. 보호 시드 미사용 (972001–974999, 충돌 검사 PASS).
