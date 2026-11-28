# ChatGPT 인계 · Research 006 독립 원시 감사와 기제 진단

원본 기록은 R41_GATE_FAILED_HOLD_R42다. R4-2, 확인 시드 및 새 DEV는 열지 않는다. 276001..276008은 관측 완료 DEV이며 독립 확증이 아니다. FKC의 목표는 새로운 상황에서 기존 지식 사용 여부와 새 설명의 필요성을 경험으로 판단하는 것이다.

## 입력 복구·재현

- 원본 PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip, 세 조각과 R41_DEV_PARTS_MANIFEST.json을 같은 디렉터리에 두고 원본 SHA-256 0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e를 확인한다. 원본이 없으면 조각을 번호순 바이너리 결합한다. 1.05GB 원본을 이번 새 Drive 패키지에 포함하지 않았다.
- 승인 notebook과 원본 ZIP을 verify_release.py에 넘긴다. 이 검증기는 AST literal만 읽는다. source/ 하위 파일은 검증된 ZIP에서 임시 경로로 추출한다. 변경 시 소스 해시와 검사 수에 새 버전을 부여한다. [승인 원장](https://github.com/9terry-student/ProtoMind-Growth/blob/1b99ae0e60ba7507081e5ec2769065a75aeb97c3d/docs/protomind-next/rev4-unified/PM_ASTRA_NEXT_REV4_R41_OFFICIAL_DEV_APPROVAL_KO.md)
- Linux CPU, NumPy 2.1.3/SciPy 1.16.3에서 아래를 사용한다. 로컬 Torch 버전·환경을 결과와 함께 보존한다.

        python verify_release.py --raw RESULTS.zip --notebook APPROVED.ipynb --out release_audit.json
        python audit_raw.py --raw RESULTS.zip --parts R41_DEV_PARTS_MANIFEST.json --source source --out raw_audit.json
        python diagnose_branches.py --raw RESULTS.zip --source source --out branches
        python diagnose_gradients.py --raw RESULTS.zip --source source --out gradient_diagnostics.json
        python blocked_readout.py --raw RESULTS.zip --source source --out blocked_readout.json
        python factual_score.py --raw RESULTS.zip --branch-dir branches --out factual_score.json
        python summarize_006.py --branch-dir branches --gradient gradient_diagnostics.json --out branch_summary.json

분지 원시 .npz의 축은 [G,T,법칙,프로브,모형]이며 각 JSON의 methods 키가 효과 열의 정확한 순서를 정의한다. logp의 세 열은 내부 K1, 내부 K2, 전체 Unified다. 지원 및 prefix log odds는 K1 대 그 외이며 현 y의 누출이 없다. latent_entropy는 K2 모형 중 분지 조건부 weight로 평균한다. 모든 공식 판정은 새 혼합 후보와 별도로 원본 raw에서 계산한다.

## 독립 구현 요청

1. 고정 체크포인트에서 모형 내부 latent posterior가 그대로인지 먼저 고정한다. Reweighting 변경 전후에 후보별 log score와 효과 차분이 같아야 한다.
2. 초안의 score를 구현하기 전 antisymmetry, factual/ghost 분포 동일성, 시간별 y 누출 방지, 정확한 가중 평균을 작은 인공 환경에서 확인한다. 특히 샘플링이 한 쪽만 바뀌면 위 식의 불편성이 깨지는 반례를 보존한다.
3. 관측 완료 root에서 독립 검토·개발만 한다. All/In-Support/OOD 및 C3/C4b/C5, W1 보호 기준을 모두 보고한다. θ 동일 개입과 독립 학습 사이의 인과 강도를 구분한다. 새 후보가 우수하더라도 공식 R4-1 실패나 기존 R42/확증 상태는 소급 수정하지 않는다.
4. 공식 확증·새 DEV·R4-2로 확대하는 실행은 별도 요청으로 돌아온다. 새 설명을 만드는 실험은 성공한 readout 선택의 이름만 바꿔 보고하지 않는다.
