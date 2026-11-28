# ChatGPT 독립 결과 감사 인계

대상은 Research 006 Stage 0a A3 관측 완료 DEV 진단이다. 실행 기준은 커밋 bbca7ea46109d093598b620667311f2acbf717e2와 소스 ZIP SHA-256 9e9b134fd21aecb9182cd7c7f8ad467c826e61ebbb1286c01c75afc6fbfa91b9이다. [독립 사전 감사 원장](https://github.com/9terry-student/ProtoMind-Growth/blob/bf28274c5a52b346da0ee80ea815cc84662b106b/docs/protomind-next/rev4-unified/PM_ASTRA_RESEARCH_006_STAGE0A_A3_PREEXECUTION_AUDIT_KO.md)

1. 보존 원장에서 Drive 링크와 파일 SHA-256을 확인한다. 결과 ZIP을 별도로 다운로드하여 SHA-256을 계산하고 내부 RESULTS_MANIFEST.json에 기록된 바이트 수와 개별 SHA-256을 전수 확인한다. 결과 ZIP이 분할 보관된 경우 파일 번호 순서로 바이트를 결합하고 원본 해시를 비교한다.
2. run_context.json의 실제 소스·환경·입력 해시와 steps.json 및 종료값을 대조한다. K32 family/root 16개, K48의 root 276001 두 family, 각 G1–G3 × T4/8/12/16/24 조합 및 NPZ/JSON identity 결속을 점검한다. 카나리와 최종 meta.json의 공통 8개 작업 산출물 쌍의 해시 원장이 같은지 확인한다. 여기서 8쌍은 2개 family × 2개 K × 예측 및 타깃이다.
3. P1 원시 재생·타깃·적분, P2 정보 경계, P8 K32 게이지·순열과 비교마다의 개수를 원시 원장에서 확인한다. K48 동일 위치 검사값은 별도 진단이다. 판정이 존재하면 P3a 3개 및 P3b 18개 구간을 동일한 root 순서와 NumPy PCG64 seed 20261127의 100,000회 8-root 복원표집으로 별도 재계산한다. 표본 마진을 포함한 원래 동결 비교, P4 동률 제외·세대별 일치 수, P5 law 표준오차 및 root 중앙값을 대조한다.
4. 파생 점수·bootstrap ZIP은 스코어 원시 배열과 AUC, root 입력 및 부트스트랩 통계량을 확인하기 위한 자료다. 공식 판정은 원시 실행 ZIP의 STAGE0A_STATUS.json과 STAGE0A_VERDICT.json에서 가져온다. export_evidence.py는 완료 자료를 읽는 보존용 코드다.
5. 관측 완료 DEV 선별 결과와 독립 확증을 구분한다. 타깃 E1/E2·Z 위험은 평가자 전용이다. P5는 law 집계의 검정력이며 에피소드별 효과 선택의 검정력이 아니다. 과학 실패는 공학 HOLD와 구분한다. 임계값, 시드 및 실행 원장을 수정하지 않는다. 독립 감사 전 Stage 0b를 진행하지 않는다. R4-1 공동 실패, R4-2 HOLD, 독립 확증 NOT_EXECUTED, Stage 1a/1b 미승인 상태를 적용한다.
