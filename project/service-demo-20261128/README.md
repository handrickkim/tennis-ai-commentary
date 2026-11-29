# service-demo-20261128 — 테니스 AI 자동 해설 데모 서비스 (발표 시연용)

## 실행
```bash
cd $TENNIS_WORKSPACE/tennis-commentary/service-demo-20261128
$TENNIS_WORKSPACE/tennis-vlm-env/bin/python -I -B demo_server.py --port 8770
```
VSCode Remote-SSH '포트' 탭에서 8770 을 전달하고 브라우저로 http://127.0.0.1:8770/ 을 연다(서버는 127.0.0.1 전용).

## 무엇이 실시간이고 무엇이 저장 결과인가
| 기능 | 화면 표시 | 실제 |
|---|---|---|
| 영상 재생 | 원본 세트 MP4 에서 포인트 구간 재생 | 실시간(브라우저) |
| Qwen3-VL-4B v3 영상 이벤트 | ① | **저장 결과**(GPU 추론 없음) |
| 점수판 표시등 이름 매핑 | ② | **저장 결과** |
| 해설 A/B/C/D | ③ | **저장 결과** |
| 규칙 해설 + 사실 점검기 | ④ | **실시간 CPU 실행**(입력·문장을 바꿔 점검 가능) |
| 영상 업로드·새 영상 추론 | — | **미구현** |

## 파일
- `build_demo_data.py` → `demo_data.json`(ZA 2세트 50 + AF 122, 저장 결과만, 원본 파일 해시 기록)
- `make_cases.py` → `cases.json`(정답을 보고 고른 시연용 사례 5개 — 전체 성능 대표 아님)
- `demo_server.py`, `static/` — 표준 라이브러리 서버 + 단일 페이지(기존 semiauto `byte_range` 재사용)
- `verify_service.py` → `verify_result.json`: 172 포인트 상세·실시간 점검 재계산(저장 D 와 172/172 일치)·영상 Range 4개 확인
- `PRESENTATION.md` — 발표자료 구성·수치·사례
