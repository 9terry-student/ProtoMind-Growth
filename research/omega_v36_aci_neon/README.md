# OMEGA v3.6 ACI

[결과](RESULTS_KO.md) · [SRI 감사](V35_AUDIT_KO.md) · [수학](MATH_KO.md) · [연구 원장](RESEARCH_LEDGER_KO.md) · [사전 등록](OMEGA_V36_ACI_DEV_CONTRACT.json)

독립 DEV의 matched 세계 비교 및 순차 탐구. 기존 SRI/CSI/BKU의 CPU NumPy 도구를 상위 연구 복원 커밋에서 가져온다. 아래 명령은 루트에서 사용하며 이미 있는 실행 ID는 새 경로로 지정해야 한다. 후속 두 실행은 고정 계약 ID를 사용하므로 검증된 원본 연구 자료와 다른 새 checkout에서 실행한다.

```powershell
python research/omega_v36_aci_neon/src/run_context.py replication aciContextExample001
python research/omega_v36_aci_neon/src/analyze_aci.py aciContextExample001 --verify
python research/omega_v36_aci_neon/src/run_inquiry.py aciInquiryExample001
python research/omega_v36_aci_neon/src/analyze_inquiry_aci.py aciInquiryExample001
```

실행 후 저장되는 raw의 루트 디렉터리는 runs다. 실제 전체 자료는 Drive 원본 묶음에 보존한다. ZIP은 서로 독립이고 각각의 멤버 인덱스와 파일 해시를 SHA256_MANIFEST.json에서 확인할 수 있다. Linux SRI와 Windows ACI 시간을 합산하지 않았다. [Drive 연구 폴더](https://drive.google.com/drive/folders/1q5OO5CC_En_MfNOcVLk9Bo-rYfBB8B8s)
