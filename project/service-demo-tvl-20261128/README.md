# OCR + Qwen + 5필드 해설 연결기 데모 (포트 8771, 127.0.0.1 전용)
- 기존 데모(service-demo-20261128, 8770)는 수정하지 않음.
- 실행: `python build_demo_tvl.py [--qwen r1/epoch2] [--trust-fh-bh]` → demo_tvl_data.json, 그 다음 `python demo_tvl_server.py`
- 화면의 OCR·Qwen·해설은 모두 **저장 결과**. 실시간은 POST /api/bridge(CPU 규칙 문장+점검)뿐.
- 데이터: TennisVL 검증 340(Qwen 저장 예측, OCR 미실행) + 그랜드슬램 OCR 개발 22쌍(RapidOCR v4 cell, 실험적, Qwen 미실행 → 해설 보류).
- 공식 테스트 380·AF 122·독립 38쌍은 포함하지 않음. 정답은 표시용 채점에만 사용.
- r1/epoch2 는 검증에서 백핸드를 예측하지 않았으므로 기본값으로 마지막 타구 포/백을 불확실 처리(해설에서 제외).
- TennisVL 클립은 학술 연구 전용 라이선스 — 외부 공개·재배포 금지(로컬 전용).
  - (공개본 주석, 2026-11-29) 위 라이선스 문구의 근거 문서는 확인되지 않았다. 원 데이터 제공자의 이용 조건을 직접 확인할 것. `docs/limitations.md` 참조.
