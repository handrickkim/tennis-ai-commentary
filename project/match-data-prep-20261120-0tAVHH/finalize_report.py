from pathlib import Path
import json,csv
from collections import Counter
O=Path(__file__).resolve().parent
# Add concrete visual-review notes without changing the original inventory.
p=O/'existing_134_final_audit.csv'
with p.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f));fields=list(rows[0])+['current_visual_evidence','current_review_basis']
for r in rows:
 sid=int(r['id'][1:])
 if r['existing_overview']:
  basis='기존 overview의 12표본 중 0/2/4/7/9/11번 6표본 재검토'
  if sid in list(range(1,6))+[60,63]:note='야간 코트 가까운 선수의 준비/스윙/대기 변화; 실제 경기 포인트 맥락과 동일 공 교환 미확정'
  elif sid in list(range(30,52))+[66,128]:note='가까운 선수 자세/반복 스윙/대기가 중심. 먼쪽 인물 작음; 경기 포인트 시작/끝 미확정'
  elif sid in [61,62,64,65,67,68,69]:note='세로 캔버스 속 작은 가로 코트 영상; 먼 선수/공 판독 어려움, 경기 포인트 증거 미확정'
  elif sid==134:note='단일 선수 자세 중심 측면 영상, 양쪽 경기 진행을 관찰할 수 없음'
  else:note='기존 연습 교환/중복 가능 세션의 반복 스윙. 실제 경기 포인트라고 확정할 추가 근거 없음'
 else:basis='기존 전체 디코딩/메타데이터/단일 타구·파생 클립 조사 결과 재사용; 이번 신규 시각 판독 없음';note='5초 미만 87개 중 하나. 실제 경기 유래 여부를 부정하는 판정은 아님'
 r.update(current_visual_evidence=note,current_review_basis=basis)
with p.open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
prior=json.loads((O/'protected_before.json').read_text());changes=[];filecount=0
for root,old in prior.items():
 now={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in Path(root).rglob('*') if p.is_file()};filecount+=len(old)
 for path in old.keys()|now.keys():
  if old.get(path)!=now.get(path):changes.append(dict(path=path,before=old.get(path),after=now.get(path)))
(O/'preservation_validation.json').write_text(json.dumps(dict(method='file-list, size and mtime_ns comparison; not a new full-content hash of 134 sources',protected_roots=list(prior),protected_file_entries=filecount,changes=changes),ensure_ascii=False,indent=2));assert not changes
sc=json.loads((O/'selfcheck_results.json').read_text());scan=json.loads((O/'source_folder_scan.json').read_text());audit=json.loads((O/'existing_audit_summary.json').read_text());assert not scan['new_paths'] and not scan['missing_paths'];assert len(rows)==134
assert (O/'gold_unsplit.jsonl').stat().st_size==0 and (O/'sft_unsplit.jsonl').stat().st_size==0
assert not list((O/'runs').rglob('*.mp4')) and not list((O/'runs').rglob('*.jsonl'))
report=f'''# 테니스 자동 중계 — 실제 경기 데이터 확보 준비

2026-11-20 / Asia/Seoul. 제출 기한: 2026-11-28 19:00 KST.
저장 위치: `{O}`

## 최종 점검 결과

**확인된 실제 경기 포인트는 0개로 유지합니다.** 현재 자료를 실제 경기 데이터로 재분류할 근거를 새로 찾지 못했습니다. 기존 연습 랠리 후보 11개와 기본/개선 프롬프트의 동일 영상 5개 비교 결과를 그대로 보존했습니다. 이들은 실제 경기 정답 해설로 자동 전환되지 않습니다.

| 기존 대상 폴더 | 현재 영상 수 |
|---|---:|
| $TENNIS_WORKSPACE/tennis-datasets/legacy/ | 22 |
| $TENNIS_WORKSPACE/tennis-datasets/player_videos/ | 7 |
| $TENNIS_WORKSPACE/tennis-datasets/other/ | 102 |
| $TENNIS_WORKSPACE/LLM/Tennis_VLM_Final/videos/ | 3 |
| 합계 | 134 |

현재 폴더의 영상 목록은 기존 134개와 같고 추가/누락 경로는 0개입니다. 134개 모두 존재/읽기 가능하며 크기·수정시각은 최초 2026-11-19 디코딩 감사 기록과 일치합니다. 이전 전체 디코딩은 134/134개 성공이었습니다. **이번에 134개 전체를 다시 디코딩하거나 전부 다시 해싱하지 않았습니다.** 파일 크기/수정시각 검사는 새로운 바이트 단위 무결성 증명과 구분합니다.

기존 5초 이상 47개 영상의 12표본 개요 이미지와 분류를 재사용했습니다. 이번에는 각 개요에서 6표본씩 재배열한 8장 모음(총 282개 시간 표본)을 직접 확인했습니다. 대표 이미지 재배열은 기존 JPG만 읽었으며 원본 영상은 디코딩하지 않았습니다. `triage/`에 그 근거를 보관했습니다. 87개 5초 미만 자료는 기존 단일 타구/파생 클립 조사 결과를 재사용했습니다.

기존 분류는 연습·피딩·짧은 교환 혼재 31개, 연습 교환 원본 후보 6개, 중복 가능 촬영본 2개, 세로 재녹화 7개, 단일 선수 1개, 5초 미만 87개입니다. 가까운 선수의 준비·스윙·대기 변화는 보이지만 경기 포인트의 시작→같은 공 반복 교환→종료를 입증할 새 근거는 없습니다. **134개 안에 어떤 경기 장면도 없음을 프레임 단위로 증명한 것은 아닙니다.** 표본 사이 구간과 짧은 클립의 경기 유래 여부는 미확정이며, 사람에게 알려진 경기 파일/시각이 있으면 그 구간만 다시 확인할 수 있습니다. 영상별 근거: [existing_134_final_audit.csv](existing_134_final_audit.csv).

## 확보할 영상의 조건

같은 코트 양쪽 두 선수의 타구·이동이 보이고, 같은 공이 여러 번 반환되며, 실제 포인트 진행 맥락이 확인되는 원본을 우선합니다. 가능하면 준비/서브 또는 첫 반환부터 마지막 플레이와 이후 회복까지 포함합니다. 5~15초를 우선하되 완결된 포인트를 자르지 않도록 길이를 늘릴 수 있습니다. 결과는 관찰 가능한 중단/종료와 승자·득점을 구분합니다. 점수판/실명은 필수가 아니며 보이지 않는 승자나 점수를 만들지 않습니다.

우선 서로 다른 실제 포인트 3~5개를 확인하고, 가능하면 경기/세션 다양성을 갖춘 20~30개로 확대하는 것이 다음 목표입니다. 동일 연습의 여러 발췌나 재녹화본을 독립된 포인트로 세지 않습니다. 상세 선정 조건과 A/B/보류/제외 기준: [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md).

## 준비한 최소 작업 흐름

`workflow.py`에 오프라인 명령 3개를 준비했습니다. 실행 예시는 [WORKFLOW.md](WORKFLOW.md)에 있습니다.

1. **register**: 사용자가 제공한 새 원본을 읽어 SHA-256·원본 경로·크기·수정시각·FPS·해상도·길이 추정·세션 그룹을 기록하고 12표본 개요와 빈 구간 CSV를 생성합니다. 원본은 이동/복사/변경하지 않습니다. 기존 134개 및 이 도구의 등록 원본과 같은 바이트는 중복 등록을 거부합니다.
2. **extract**: 사람이 작성한 시작/종료 구간만 선택하여 MP4, 12프레임 모음, 실제 원본 PTS 매핑, 검수표를 새 batch에 생성합니다. 중복 ID/겹치는 구간/잘못된 시간을 거부합니다. 원본의 선택 구간 부근으로 seek하고 출력 MP4만 전체 디코딩 검사합니다. 포인트 자동 탐지/확정 기능은 없습니다.
3. **export**: 사람이 승인한 경기 해설만 JSONL로 내보냅니다. 미검수·거절 후보는 제외하고, 해시/시간/세션 불일치, 관찰 근거 없는 승인, 보이지 않은 결과 기입을 거부합니다. 검수 완료 자료가 없으면 0행입니다. split은 null을 유지하며 학습은 실행하지 않습니다.

기존 OpenCV 추출의 시간 매핑/MP4/대표 이미지/검증 방식을 참고해 준비 폴더에만 작성했습니다. 기존 프로젝트 build_forehand_sft.py의 messages/videos 형식과 forehand_vlm.py의 load_records 파서를 재사용했습니다. 포핸드 전용 고정 샘플 수와 12/5/3 분할 규칙은 적용하지 않았습니다. 새로운 라이브러리, ffmpeg, 모델은 설치/다운로드하지 않았고 기존 tennis-vlm-env의 OpenCV/Pillow와 표준 라이브러리만 사용했습니다.

출력은 이 준비 폴더의 runs/ 아래에서만 생성됩니다. 기존 파일 덮어쓰기 없이 새 원본 ID/새 batch/새 export 폴더를 사용합니다. 원본 재인코딩·다른 화질·같은 내용 재녹화는 바이트 해시만으로 판별할 수 없으므로 같은 경기/세션 그룹은 사람이 지정해야 합니다. VFR의 실제 프레임 PTS를 보존하며 타임스탬프가 없거나 역행하면 추측 대신 실패를 기록합니다. 원본 길이는 frame_count/fps 추정이므로 마지막 구간과 재표본화 오차는 실제 새 영상에서 확인해야 합니다.

## 사람 검수표와 JSONL

빈 양식은 templates/human_review.csv, templates/observations.csv, templates/segments.csv입니다. 모두 UTF-8 BOM CSV여서 Excel에서 열고 CSV로 저장할 수 있습니다. 관찰 샷·선수 위치·결과와 불확실 정보, 두 선수 가시성, 같은 공 교환, 시작/종료, 경기 근거, 검수자·시각·최종 사용 여부를 분리했습니다. 사건별 클립 기준 초, 관찰/불확실 구분과 최종 해설 문장 연결도 기록합니다. 필드 설명: [review_field_guide.csv](templates/review_field_guide.csv).

학습 정답은 한 클립당 JSON 한 줄입니다. `messages`의 user에는 `<video>`와 지시, assistant에는 사람 검수 정답을 넣고 `videos`에는 MP4 경로 1개를 둡니다. 근거가 포함된 원장과 messages/videos만 가진 학습기 입력용 형식을 분리했습니다. 원본/클립 해시·시간·세션·관찰 사실·불확실성·사람 승인 이력을 보존하고 **split=null**로 유지합니다. 형식 설명: [JSONL_FORMAT.md](JSONL_FORMAT.md), 승인용 스키마: [gold_record.schema.json](templates/gold_record.schema.json), 미작성 템플릿: [gold_record.template.json](templates/gold_record.template.json).

현재 실제 경기 정답이 없으므로 gold_unsplit.jsonl과 sft_unsplit.jsonl은 모두 **0행**입니다. 임의 해설·가짜 시각을 정답으로 채우지 않았습니다. 모델 출력이 정답으로 복사되는 경로도 없습니다. 구조 검사는 사실 판별기가 아니며 사람이 모든 해설 주장을 영상과 대조해야 합니다. 검수된 부분 경기 장면은 설명용으로 내보낼 수 있지만, complete_point/fully_observed_point 표식으로 시작·종료와 결과가 모두 보이는 완결 구간과 구분합니다.

## 검증과 보존

실제 테니스 자료 대신 임시 합성 도형 영상으로 {len(sc['checks'])}개 검사를 수행했습니다. 등록, 90프레임 구간 추출과 대표 이미지/PTS 생성, 중복/시간 겹침/음수 시간/출력 위치 제한, 미승인 정답 0행, 근거 없는 승인·출처 변조·관찰 안 된 결과·클립 변조 차단, split 미지정, 부분 구간 표식, 기존 load_records 파서 호환성을 확인했습니다. 합성 파일과 합성 정답은 임시 폴더 종료 시 제거했습니다. 검사 결과: [selfcheck_results.json](selfcheck_results.json). 실제 새 경기 영상에서의 코덱/가변 프레임 특성 및 학습기 실행은 아직 검증하지 않았습니다.

기존 결과·비교 결과·프로젝트·tennis-datasets의 파일 목록/크기/수정시각 {filecount}개 항목을 전후 대조해 변경 0개를 확인했습니다. [preservation_validation.json](preservation_validation.json). 이번에 생성한 실제 경기 영상/클립/정답은 0개입니다. 새 영상 다운로드, 기존 연구 자료 수정, 모델 로딩/추론, 분할 확정, LoRA 학습은 하지 않았습니다.

## 앞으로 필요한 사용자 작업

- 실제 경기 포인트가 들어 있는 원본을 서버에 업로드하고 **절대 경로, 같은 경기/촬영 세션 구분, 출처 설명**을 제공하세요. 우선 3~5개 포인트가 보이는 원본이면 됩니다.
- 원속도/저속 재생으로 같은 공 교환·대기 인물·포인트 시작/종료를 확인하고 원본 기준 구간을 선택하세요. 확정하기 어려운 구간은 보류하세요.
- 사람 검수표와 사건별 근거를 작성하고, 보이는 샷·위치·관찰 가능한 결과만 한국어 정답으로 승인하세요. 현재 기본 모델의 반복/동작 오인식 출력은 정답으로 사용하지 마세요.
- 다음 단계에서 확보 수와 품질을 확인한 뒤 기본 모델 비교를 확장할 수 있습니다. 분할·학습은 별도 작업이며 이번 준비에 포함하지 않았습니다.
'''
(O/'report.md').write_text(report)
summary=dict(existing_files=134,folder_counts=scan['folder_counts'],confirmed_competitive_match_points=0,previous_practice_candidates_preserved=11,previous_comparison_videos_preserved=5,existing_source_redecodes=0,current_visual_sample_count=282,current_triage_sheets=8,new_actual_sources=0,new_actual_clips=0,approved_gold_records=0,workflow_commands=['register','extract','export'],selfchecks_passed=len(sc['checks']),protected_metadata_changes=len(changes),split=None,new_downloads=False,training_started=False)
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
