# ProtoMind v0.8 전체 자료 복원

Drive 커넥터의 파일당 100 MiB 제한 때문에 전체 자료를 세 개의 독립 ZIP으로 제공한다. 다음 세 파일을 모두 다운로드해 **같은 빈 폴더**에 압축 해제한다. 파일 경로는 서로 겹치지 않으며 바이너리를 합칠 필요가 없다.

1. [전체 소스·원시 데이터·보고서·원래 모델](https://drive.google.com/file/d/1IanlUTpCj2r6vQe0dbEtSAWf8S4FfK-B/view?usp=drivesdk)
2. [개발 실험 체크포인트 198개](https://drive.google.com/file/d/1Kum0qsMzXsWQRJXLoCFK-g03MyqXlT0H/view?usp=drivesdk)
3. [확인 실험 체크포인트 198개](https://drive.google.com/file/d/1yT9BOjakdw4QFqe00kU-ct9u6W4sGVTR/view?usp=drivesdk)

[한국어 보고서](https://drive.google.com/file/d/10gAiuEY7C0iWIAfo_lP2UEztaMmAspQ1/view?usp=drivesdk) · [파일별 SHA-256 목록](https://drive.google.com/file/d/1UJnE-gPGBmB5lm91HTClWQV8QsKJmGz9/view?usp=drivesdk) · [세 ZIP의 무결성 목록](https://drive.google.com/file/d/1xaSOArCaSQG15Jns2F0ft8dPuO4608Fm/view?usp=drivesdk)

복원한 폴더에서 다음 명령을 실행한다. Git 없는 아카이브에서도 동작한다. 이 경우 Git diff 검사는 수행하지 않았다고 표시하며, 고정된 runtime SHA-256과 원본 v0.7.1 runtime SHA-256, 전체 실행·체크포인트·CSV 검사는 계속 수행한다. 기존 소스의 Git diff 보존 확인은 연구 원본 저장소에서 완료해 결과에 보존했다.

```powershell
python -m tools.v08_verify
python -m tools.v08_parallel --stage development --out results/v08_development
python -m tools.v08_parallel --stage confirmation --out results/v08_confirmation
```

위 병렬 명령은 이미 완성된 396개 실행을 재계산하지 않고 재사용한다. 실제 새 실험을 재현하려면 다른 `--out` 디렉터리를 지정한다. 정확한 Python/NumPy/torch 버전은 `results/v08_environment.json`, 패키지 목록은 `track_b_v08/requirements.txt`, 나머지 재현 명령은 `docs/TRACK_B_V0_8_REPORT_KO.md`에 있다.

각 공식 단계의 온라인 행동·관측 CSV는 `results/v08_development/transitions.csv.gz`, `results/v08_confirmation/transitions.csv.gz`다. 세 보존 모델, 공식 체크포인트 396개 및 별도 연결/복구 검사 체크포인트도 전달물에 포함한다. 종전 구현·테스트·개발 ZIP은 단계별 백업이므로 최종 복원에는 위 세 ZIP만 있으면 된다.
