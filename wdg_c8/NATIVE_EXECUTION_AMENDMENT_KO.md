
# Native 실행 어댑터 복구

고정된 12개 root의 첫 Primary 및 Replay는 각각 데이터 잠금 전에 중단됐다. 격리 worker가 기존 guard의 psutil을 불러오는 read-only venv 검색 경로를 누락했다. 원시 실패 및 빈 prefix를 보존한다.

이미 F3에 마운트된 같은 read-only 런타임 경로를 native worker의 import 검색 경로에 등록한다. 고정 Inquiry-016 블롭, 실험군, 시드, 평가 지표와 판정 문턱은 유지한다. 원래 잡음 실험은 성공했으므로 재실행하지 않는다.
