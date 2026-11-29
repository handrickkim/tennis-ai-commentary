테니스 이벤트 기반 반자동 중계 — 실행 안내

이 시스템은 JSONL의 경기 이벤트를 읽어 규칙 템플릿으로 한국어 해설을 만드는 로컬 앱입니다.
영상에서 이벤트를 자동 인식하지 않으며, 새 GPU 추론·학습을 실행하지 않습니다.

실행 명령(프로젝트 어디에서 실행해도 됨):
$TENNIS_WORKSPACE/tennis-vlm-env/bin/python -B $TENNIS_WORKSPACE/tennis-commentary/semiauto-commentary/server.py --port 8765

VSCode Remote-SSH에서:
1. 하단 '포트(Ports)' 탭에서 8765를 전달합니다.
2. 표시되는 로컬 주소를 Windows 브라우저에서 엽니다. 보통 http://127.0.0.1:8765/ 입니다.
3. 18개 목록에서 포인트를 선택하고 영상을 재생하거나 탐색합니다.
4. 입력 이벤트/타구 순서와 검수 상태를 확인합니다.
5. 템플릿 해설 생성·복사 버튼을 사용합니다.
6. 저장된 Qwen 결과가 있는 M03_P04/M04_P02/M04_P03에서 A/B를 바꾸며 비교합니다.

서버는 127.0.0.1에만 바인딩됩니다. 외부 공개용 주소나 배포 기능은 없습니다.
이미 실행 중이면 같은 포트를 중복 실행하지 마세요. 직접 시작한 서버는 Ctrl+C로 종료합니다.
다른 포트가 필요하면 --port 8766처럼 바꾸고 해당 포트만 전달하면 됩니다.

미리보기 영상:
원본 MP4의 FMP4 코덱/컨테이너는 현재 HTTP 디코더와 브라우저 재생 호환성에 문제가 있었습니다.
원본을 수정하지 않고 기존 OpenCV로 VP8/WebM 미리보기를 previews/에 만들었습니다.
전체 프레임 수·FPS를 유지하며 최대 변1280px로 맞춘 영상 전용 미리보기입니다.
새 오디오는 만들지 않으며 원본의 오디오를 이 미리보기로 옮기지 않습니다.
원본 MP4 받기 링크로 원본 파일을 확인할 수 있습니다.

previews/가 없는 새 복사본에서만 먼저 실행:
$TENNIS_WORKSPACE/tennis-vlm-env/bin/python -B $TENNIS_WORKSPACE/tennis-commentary/semiauto-commentary/prepare_previews.py
기존 미리보기가 유효하면 재사용합니다. 원본/정답/실험 결과를 덮어쓰지 않습니다.
미리보기 생성은 CPU와 이미 설치된 OpenCV를 사용하며 추가 설치나 모델 추론이 아닙니다.

데이터·검수 정책:
- 기본 원본: datasets/gold-final-20261121-b49eab7142/tennis_commentary_gold_final.jsonl
- commentary_reviewed=true 11개: '검수 완료 데이터'
- false 7개: '미검수·초안'. 복사문에도 [미검수 초안]을 포함합니다.
- 원본 이벤트/원본 해설의 검수 상태와 새 템플릿 문장의 사람 검수 여부는 다릅니다.
- source JSONL은 읽기 전용이며 상태 변경/저장 API가 없습니다.
- 최종 해설은 항상 규칙 템플릿입니다. Qwen 원문은 자동 채택하지 않습니다.
- Qwen은 기존 Oracle 실험6개만 표시합니다. 정답 이벤트를 준 조건이며 영상-only 성능이 아닙니다.
- 원본 commentary 문장을 그대로 복사해 쓰지 않고 shot_sequence/득점/종료로 생성합니다.
- 두 서브 폴트는 일반 랠리 타구가 아닙니다. 더블폴트는 '랠리 없이' 처리합니다.
- 확인된 shot_count가10 이상인 정상 포인트에만 '긴 랠리 끝에'를 씁니다.
- 위너는 최종 타구 선수/득점 선수 일치, 아웃·네트 실수는 실수 주체/득점 주체 구분을 검사합니다.
- 정보가 없으면 확인 불가를 밝히고, 명시적 모순이면 확정 해설 대신 이벤트 확인 요청을 냅니다.

구조:
domain.py               이벤트 검증·규칙 기반 문장·검수 상태·저장 Qwen 원문 읽기
server.py               로컬 HTTP API·정적 UI·영상 Range/HEAD·원본 다운로드
static/                  HTML/CSS/JavaScript UI
prepare_previews.py      기존 라이브러리로 브라우저용 파생 영상 생성
previews/                파생 WebM과 원본/미리보기 해시·프레임 수 manifest
artifacts/               실제 검증 결과·예시·원본 보존 확인

검증 재실행:
$TENNIS_WORKSPACE/tennis-vlm-env/bin/python -B $TENNIS_WORKSPACE/tennis-commentary/semiauto-commentary/tests/test_app.py
서버 실행 후 실제 HTTP 영상 디코딩:
$TENNIS_WORKSPACE/tennis-vlm-env/bin/python -B $TENNIS_WORKSPACE/tennis-commentary/semiauto-commentary/tests/check_video_streams.py
JS검사는 이미 설치된 VSCode Node로 수행했습니다. tests/ui_dom_test.cjs는 DOM 테스트 더블과 실제 API를 사용하며,
실제 브라우저 레이아웃·클립보드 권한·브라우저 네이티브 영상 렌더링 검사를 대신하지는 않습니다.
서버에 브라우저 실행기가 없어 육안 UI 검수는 수행하지 않았습니다.
브라우저에서 자동복사가 제한되면 선택된 문장을 Ctrl+C로 복사할 수 있습니다.

────────────────────────────────────────
시연용 서버 관리 (demo_server.sh, 2026-11-21 추가)
────────────────────────────────────────
127.0.0.1:8765, 기존 환경 $TENNIS_WORKSPACE/tennis-vlm-env 그대로 사용합니다.
서버는 setsid+nohup으로 VSCode/터미널과 분리되어 실행되므로 창을 닫아도 유지됩니다.
새 로그는 run/server-8765.log 에 기록합니다(기존 artifacts/server.log는 건드리지 않음).

  cd $TENNIS_WORKSPACE/tennis-commentary/semiauto-commentary
  ./demo_server.sh status    # 실행 여부 + /api/health + 영상 Range(206) 확인
  ./demo_server.sh start     # 이미 8765가 떠 있으면 새로 띄우지 않음(중복 방지)
  ./demo_server.sh stop      # 이 앱의 server.py일 때만 종료
  ./demo_server.sh restart   # stop 후 start

status 종료코드: 0 정상 / 1 HTTP 이상 / 2 다른 프로그램이 8765 사용 / 3 중지됨

Windows VSCode Remote-SSH 접속 절차:
1. VSCode에서 서버에 Remote-SSH로 연결합니다.
2. 터미널에서 ./demo_server.sh status 가 '결과: 정상'인지 확인합니다.
3. 하단 패널의 '포트(Ports)' 탭 → '포트 전달(Forward a Port)' → 8765 입력.
   (이미 목록에 8765가 있으면 그대로 사용합니다.)
4. '전달된 주소(Forwarded Address)'에 표시된 주소를 Windows 브라우저에서 엽니다.
   보통 http://127.0.0.1:8765/ 또는 localhost:8765 입니다.
   로컬 PC에서 8765가 이미 사용 중이면 VSCode가 다른 로컬 포트를 배정하므로 표시된 주소를 그대로 씁니다.
5. 첫 화면에 '검수 완료 11 · 미검수 7'과 18개 목록이 보이는지, 영상이 재생되는지 확인합니다.

시연 중 서버가 멈췄을 때(화면이 '불러오기 오류' 또는 영상 재생 실패):
1. 터미널에서 ./demo_server.sh status
2. '중지됨'이면 ./demo_server.sh start  (1초 이내 기동)
   '결과: 이상'이면 ./demo_server.sh restart
3. 브라우저 새로고침(F5). 주소의 ?clip=M03_P04 처럼 선택한 포인트가 유지됩니다.
4. 그래도 안 되면 Ports 탭에서 8765 전달을 제거 후 다시 추가합니다.
5. 시작 실패 시 tail -20 run/server-8765.log 로 원인을 확인합니다.
   '미리보기 해시/원본 영상이 바뀌어' 오류는 previews/ 또는 원본 MP4가 바뀐 경우이며,
   backups/ 의 복사본과 비교해 확인합니다.

────────────────────────────────────────
해설 수정 · 미검수 7개 검수 · 내보내기 (2026-11-21 추가)
────────────────────────────────────────
원본 JSONL은 여전히 읽기 전용입니다. 사용자가 저장한 내용은 아래 별도 JSON에만 기록됩니다.
  review_data/commentary_edits.json  사용자 수정 해설 (clip_id별)
  review_data/review_status.json     미검수 7개의 체크리스트·검수자·의견·완료 상태
  review_data/event_issues.json      경기 정보 불일치/수정 제안 (원본에 적용하지 않음)
  review_data/history.jsonl          저장·검수·내보내기 이력(추가 기록만)
각 JSON은 임시 파일 → fsync → 원자적 교체(os.replace)로 저장합니다.
JSON이 손상되었거나 다른 원본 데이터셋용이면 서버가 시작을 거부합니다(파일을 지우지 말고 확인).

해설 수정: 해설 칸에서 직접 고친 뒤 '수정 내용 저장'. 1000자 이하, 공백만은 불가.
  '템플릿으로 되돌리기'는 저장된 수정본을 지웁니다. 복사 시 [미검수 초안] 등 상태 표시는 자동으로 붙습니다.
  저장하지 않은 수정이 있으면 포인트 이동·새로고침 시 경고합니다.
  해설 저장은 검수 상태를 바꾸지 않습니다.
검수(미검수 7개: M01_P01~M01_P05, M02_P01, M02_P02):
  영상 옆 '영상 대조 검수'에서 5개 항목 체크 + 검수자 이름 → '검수 완료'.
  체크 누락, 이름 없음, 미해결 불일치, 저장 안 된 해설 수정이 있으면 완료 버튼이 비활성입니다.
  '검수 완료 취소'로 되돌릴 수 있습니다. 원본 검수 11개는 상태를 바꾸지 않습니다.
불일치 기록: 영상과 이벤트가 다르면 항목·수정 제안·설명을 기록합니다.
  미해결 기록이 있으면 검수 완료 불가(완료 후 기록하면 자동으로 '검수 중'으로 돌아감).
  '원본이 맞음 · 해결'은 메모와 함께 해결 처리합니다. 실제 이벤트 수정은 별도 데이터 개정 작업입니다.
내보내기: 왼쪽 '새 버전으로 내보내기' 버튼 또는
  $TENNIS_WORKSPACE/tennis-vlm-env/bin/python -B export_review.py
  → datasets/gold-reviewed-<날짜-시각>-<해시>/ 에 새 폴더 생성(기존 폴더는 덮어쓰지 않음)
     tennis_commentary_reviewed.jsonl  18개 전체, 원본 필드 + final_commentary/review/event_issues/provenance
     review_export.xlsx                검수결과·타구순서·불일치기록·요약 시트 (기존 실험의 xlsx_utils.py 재사용)
     review_export.csv                 Excel용 UTF-8(BOM) CSV
     manifest.json                     원본 sha256, 진행률, 저장 상태 스냅샷
  앱 검수 완료 항목만 commentary_reviewed=true로 바뀌고, 나머지 7개 중 미완료는 초안으로 표시됩니다.
테스트(임시 폴더만 사용, 실제 review_data/datasets 변경 없음):
  cd semiauto-commentary && $TENNIS_WORKSPACE/tennis-vlm-env/bin/python -B -m unittest discover -s tests -p 'test_*.py'
  DOM: 임시 서버(--port 8766 --state-dir <임시> --export-root <임시>) 실행 후
       <VSCode node> tests/ui_dom_test.cjs http://127.0.0.1:8766 <결과 json 경로>

────────────────────────────────────────
승인된 경기 이벤트 수정 (2026-11-21 추가)
────────────────────────────────────────
review_data/event_overrides.json  clip_id별 이벤트 오버라이드(수정 차수, 바뀐 필드, 변경 전·후 이력)
원본 JSONL은 그대로이며, 화면·템플릿·내보내기는 "원본 + 승인된 오버라이드"를 사용합니다.
사용 순서:
 1. 미검수 7개 포인트에서 불일치를 기록합니다(기존 기능).
 2. 미해결 기록의 '수정 적용 · 해결' → 이벤트 수정 칸에서 서브/득점/종료/타구별 선수·종류를 고칩니다.
    타구 수는 샷 순서 길이로 자동 계산됩니다. 더블폴트↔일반 랠리 전환은 지원하지 않습니다.
 3. '변경 확인' → 변경 전→후, 현재/수정 후 템플릿 해설, 모순 목록을 확인합니다(이때는 저장 안 됨).
 4. 승인자 이름 + 확인 근거(영상 시점) + "영상을 직접 재확인했으며 승인" 체크 → '수정 적용 · 해결'.
    변경 확인 이후 값을 다시 고치면 적용 버튼이 꺼지고 재확인이 필요합니다.
적용하면: 오버라이드 저장 → 해당 불일치만 '해결(수정 적용 rN)' → 템플릿 자동 재생성 →
  검수 체크리스트 초기화(다시 검수 필요). 저장된 사용자 수정 해설은 덮어쓰지 않고 '재확인 필요'로 표시되며,
  사라진 표현(예: 앵글샷)이 남아 있으면 알려 줍니다. 다시 저장하거나 템플릿으로 되돌려야 검수 완료 가능.
검증(모순이면 적용 불가): 기존 validate_events(첫 서브 주체, 타구 수, 위너=마지막 타구 선수,
  실수 주체≠득점 선수, 더블폴트 구조) + 선수 교대, 리시브=서브 반대편, 위너 표시는 마지막 타구에만,
  아웃/네트 실수의 마지막 타구에 위너 금지, 랠리 중 서브 금지. 원본 18개는 모두 이 규칙을 통과합니다.
원본 검수 완료 11개는 이 화면에서 이벤트를 수정하지 않습니다(불일치 기록·원본 확인만 가능).
수정을 되돌리려면 새 불일치를 기록하고 원래 값으로 다시 '수정 적용'합니다(이력은 남음).
서버 시작 시 저장된 오버라이드도 다시 검증하며, 모순이 있으면 시작을 거부합니다.
내보내기: 상위 필드에 수정된 이벤트 반영, event_override(이력)·event_changes_vs_original·
  provenance.original_events(원본 값) 포함. Excel '이벤트수정이력' 시트, 타구순서 시트 '원본 대비',
  CSV '이벤트 수정'·'원본 대비 이벤트 변경' 열.

백업: $TENNIS_WORKSPACE/tennis-commentary/backups/semiauto-commentary-20261121-054524/
      $TENNIS_WORKSPACE/tennis-commentary/backups/semiauto-commentary-20261121-205446-pre-event-override/
      $TENNIS_WORKSPACE/tennis-commentary/backups/review_data-20261121-205446/ (이벤트 수정 기능 추가 직전 실제 검수 데이터)
      (이 앱 폴더 전체 56개 파일·205MiB. 원본 MP4·실험 결과는 포함하지 않음)

────────────────────────────────────────
추가 영상 28개 검수 (2026-11-21 추가)
────────────────────────────────────────
화면: http://127.0.0.1:8765/additional  (기존 화면 왼쪽 목록 아래 '추가 영상 … 검수 →' 링크도 같은 곳)
영상: $TENNIS_WORKSPACE/tennis-commentary/additional-videos-20261121/ (읽기 전용, 원본 MP4를 그대로 재생)
  - H.264 Main + AAC라 브라우저가 바로 재생하므로 WebM 미리보기를 만들지 않았습니다(소리 포함).
  - 서버 시작 시 28개 파일의 크기·SHA-256을 upload-verification JSON과 대조하고, 다르면 시작을 거부합니다.
ID: ADD_01~ADD_28 (NET1~7 → ADD_01~07, OUT1~7 → 08~14, Serve_ace1~6 → 15~20, WINNER1~4 → 21~24, 더블폴트1~4 → 25~28)
  처음 시작할 때 additional_review_data/registry.json 에 한 번 기록하고, 이후에는 바뀌지 않았는지만 확인합니다.
파일명 종료 유형은 '후보'로만 표시합니다. 입력 칸을 미리 채우지 않으며, 다른 값을 고르면 검수 의견(근거)이 필요합니다.

입력 항목: 서브 선수 / 종료 방식(위너·네트 실수·아웃·더블폴트·서브 에이스·서비스 위너) / 득점 선수 /
  타구 수 / 샷 종류와 순서(랠리 포인트) / 몇 번째 서브(에이스·서비스 위너) / 한국어 해설 / 체크리스트 5개 / 검수자 / 검수 의견
종료 방식별 규칙(검수 완료 조건):
  위너·네트 실수·아웃 : 2구 이상, 1구=서브 선수의 '서브', 선수 교대, 타구 수=샷 개수,
                        위너는 마지막 타구에 '위너' 포함 + 마지막 타구 선수가 득점,
                        아웃·네트 실수는 마지막 타구(실수) 선수가 아닌 쪽이 득점 (기존 이벤트 수정 규칙 재사용)
  더블폴트            : 1·2차 서브 모두 폴트로 기록, 타구 수 0(랠리 없음), 득점 = 리시브 선수 (기존 M04_P03 형식)
  서브 에이스         : 서브 한 번으로 끝남, 타구 수 1, 득점 = 서브 선수, 첫/두 번째 서브 선택
  서비스 위너         : 에이스와 같은 구조, 리시버가 공을 건드렸지만 제대로 못 받아낸 경우(에이스와 구분)
저장 방식:
  '진행 상황 저장'  → 미완성·모순 입력도 저장(상태: 입력 중). 형식이 틀린 값(허용 외 종료 방식 등)은 거부.
  '검수 완료'       → 이벤트 모순 없음 + 해설 + 검수자 + 체크리스트 5개(+ 후보와 다르면 의견)일 때만. 완료 후 잠김.
  '검수 완료 취소'  → 다시 입력 중 상태로.
  다른 창에서 먼저 저장했으면(revision 불일치) 저장을 거부합니다.
  저장 위치: additional_review_data/annotations.json (원자적 교체) + history.jsonl. 기존 review_data/와 분리.

합본 내보내기(추가 화면 왼쪽 아래 '합본 새 버전으로 내보내기'):
  datasets/gold-combined-<시각>-<해시>/ 새 폴더 (기존 폴더 덮어쓰기 없음)
    tennis_commentary_combined_reviewed.jsonl  ← 학습·평가용: 검수 완료 행만(기존 18개 중 검수 완료 + 추가 영상 중 검수 완료)
    unreviewed_excluded.jsonl                  ← 미검수 행(학습·평가에 쓰지 않음)
    combined_review_export.xlsx / .csv         ← 전체 46행과 포함 여부
    manifest.json                              ← 개수, 파일 해시, 영상 SHA-256, 검수 기록 스냅샷
  28개 모두 검수 완료되면 학습·평가 JSONL이 46행이 됩니다.
  추가 영상은 경기(세션) 정보가 없어 session_id=null 입니다. 세션 단위 교차검증 전에 확인이 필요합니다.

테스트(모두 임시 폴더 사용, 실제 review_data/·additional_review_data/에 쓰지 않음):
  $TENNIS_WORKSPACE/tennis-vlm-env/bin/python -I -B tests/test_additional.py
  임시 서버(--state-dir/--export-root/--additional-state 를 임시 폴더로) 실행 후:
    node tests/ui_additional_test.cjs http://127.0.0.1:<임시포트>
    $TENNIS_WORKSPACE/tennis-vlm-env/bin/python -I -B tests/check_additional_streams.py http://127.0.0.1:<임시포트>
서버 수정: 응답 후 연결을 닫을 때 'Connection: close' 헤더를 보냅니다(HTTP/1.1 규칙).
  이 헤더가 없으면 FFmpeg가 닫힌 연결을 다시 쓰려다 영상 중간(뒤로 탐색 시점)에서 끊겼습니다.
백업: $TENNIS_WORKSPACE/tennis-commentary/backups/semiauto-commentary-20261121-232605-pre-additional28/
      (미리보기 WebM 제외 — 변경 없음, 이전 백업 2개에 있음)

==== 2026-11-23 추가: 원본 경기 포인트 검수 (/match) ====
주소: http://127.0.0.1:8765/match   (메인 화면 왼쪽의 '경기 포인트 검수 →' 링크)
대상: 즈베레프–알카라스 1·2세트(session_id zverev_alcaraz_match_01)에서 자동 분할된 포인트
  - 자동 확정 80개: 입력·검수 가능
  - 검수 필요 4개(ZA_S1_P01, S1_P02, S1_P12, S2_P51): 재생·확인만 가능, 입력·내보내기 포함 불가
읽기 전용 입력: full-match-videos/zverev-alcaraz/*.mp4 (원본 세트 영상, 잘라낸 파일 없음),
              experiments/fullmatch-zverev-alcaraz-20261123/results (자동 분할·AI 예측·점수판 판정, stage1_frozen.sha 확인)
저장: match_review_data/zverev_alcaraz_match_01/{registry.json, annotations.json, history.jsonl}  (기존 18개·추가 28개와 분리)
화면:
  - 구간 재생: '포인트 처음부터'(경기 구간 끝에서 자동 정지) / '종료 후 장면까지' / '끝 3초 다시' / 속도 0.25·0.5·1배 / 구간 반복 / 이전·다음
  - 'AI 예측 · 미검증' 카드: 가변 프레임(주)·8프레임(비교) 예측과 어댑터 4개 중 일치 수, 마지막 타구 참고값(신뢰도 낮음)
  - '점수판 보조 판정' 카드: 시작·갱신 점수, 득점 선수, 영상 예측과의 일치 여부
  - 입력란은 비어 있는 상태로 시작한다. 'AI 예측을 입력란에 넣기'를 누르면 그 사실이 기록된다(ai_reference_used)
  - 득점 선수가 점수판 판정과 다르면 검수 의견(근거)을 적어야 검수 완료할 수 있다
내보내기: '새 버전으로 내보내기' → datasets/gold-match-zverev-alcaraz-<시각>-<해시>/
  match_points_reviewed.jsonl(검수 완료만) · match_points_excluded.jsonl · .xlsx · .csv · manifest.json
  각 행: clip_id, session_id, split_group(=session_id, 1·2세트를 학습/평가에 나누지 말 것), set_id, video_path,
        clip_start/end_seconds, 이벤트(server/winner/finish/shot_sequence/shot_count), commentary,
        provenance.ai_prediction_not_label / scoreboard_aux_not_label (라벨 아님)
테스트: python -I -B tests/test_match.py / node tests/ui_match_test.cjs http://127.0.0.1:<임시포트>

==== 2026-11-24 추가: 마지막 타구 사람 검수 (/lastshot) ====
주소: http://127.0.0.1:8765/lastshot   (로컬 전용, 포트 포워딩으로 접속)
대상: experiments/lastshot-feasibility-20261124/review/ 의 24포인트(labels_template_v2.csv 순서)
읽기 전용: review/<point>.avi, review/labels_template_v2.csv. 자동 탐지 결과(results/, audio-20261124/results/)는 읽지 않으며 화면에 표시하지 않는다.
재생: 처음 요청 때 실험 폴더의 ffmpeg(imageio-ffmpeg 번들)로 AVI → H.264 MP4(30fps, 프레임 수 보존 확인) 변환, lastshot_review_data/mp4/ 에 캐시.
      영상 프레임 k = 원본 프레임 video_first_frame + k (tests/check_lastshot_videos.py 로 24개 모두 확인)
저장: experiments/lastshot-feasibility-20261124/labels_human.csv (양식과 같은 13컬럼·24행, 원자적 저장)
      덮어쓰기 전 직전 파일 → lastshot_review_data/backups/, 저장 이력 → lastshot_review_data/history.jsonl, revision → meta.json
      화면 밖에서 CSV 가 바뀌면 저장을 거부한다(서버 재시작 후 최신 내용을 불러옴)
검증: 확실 = 프레임·타구 선수 필수 / 불확실 = 프레임 비움, 후보 범위(시작-끝) 선택 / 판단불가 = 프레임·후보 비움 / 모든 프레임은 영상 범위 안
테스트: python -I -B tests/test_lastshot.py · python -I -B tests/check_lastshot_videos.py
        node tests/ui_lastshot_test.cjs http://127.0.0.1:<임시포트>   (임시 서버: --lastshot-state/--lastshot-labels 를 임시 경로로)
백업: backups/server.py.pre-lastshot-*, style.css.pre-lastshot-*, README.txt.pre-lastshot-*
