from pathlib import Path
import json,csv
import workflow as w
O=Path(__file__).resolve().parent;T=O/'templates';T.mkdir(exist_ok=True)
w.csvwrite(T/'segments.csv',w.SEGMENTS);w.csvwrite(T/'human_review.csv',w.REVIEW);w.csvwrite(T/'observations.csv',w.OBS)
# Empty files intentionally represent zero approved examples, not invented reference commentary.
(O/'gold_unsplit.jsonl').touch(exist_ok=False);(O/'sft_unsplit.jsonl').touch(exist_ok=False)
meta_types={k:{'type':'string'} for k in ['source_id','source_path','source_sha256','clip_sha256','session_group','reviewer','reviewed_at','observed_shots','observed_positions','uncertain_information','quality_limitations']}
for k in ['source_sha256','clip_sha256']:meta_types[k]={'type':'string','pattern':'^[0-9a-f]{64}$'}
for k in ['start_seconds','end_seconds']:meta_types[k]={'type':'number','minimum':0}
meta_types.update(split={'type':'null'},review_status={'const':'human_approved'},target_origin={'const':'human'},complete_point={'type':'boolean'},fully_observed_point={'type':'boolean'},result_visibility={'enum':['visible','not_visible','unknown']},observed_result={'type':['string','null']},observations={'type':'array','minItems':2,'items':{'type':'object','required':['clip_id','start_seconds','end_seconds','kind','certainty','observed_fact','commentary_sentence'],'properties':{'start_seconds':{'type':'number','minimum':0},'end_seconds':{'type':'number','minimum':0},'kind':{'enum':['shot','position','outcome','other']},'certainty':{'enum':['observed','uncertain']}}}})
schema={'$schema':'http://json-schema.org/draft-07/schema#','title':'Human-reviewed tennis commentary, unsplit canonical record','type':'object','additionalProperties':False,'required':['schema_version','id','messages','videos','metadata'],'properties':{'schema_version':{'const':'1.0'},'id':{'type':'string','minLength':1},'videos':{'type':'array','minItems':1,'maxItems':1,'items':{'type':'string','minLength':1}},'messages':{'type':'array','minItems':2,'maxItems':2,'items':[{'type':'object','required':['role','content'],'properties':{'role':{'const':'user'},'content':{'type':'string','pattern':'^<video>'}}},{'type':'object','required':['role','content'],'properties':{'role':{'const':'assistant'},'content':{'type':'string','minLength':1}}}]},'metadata':{'type':'object','required':list(meta_types),'properties':meta_types}}}
(T/'gold_record.schema.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2))
template=dict(schema_version='1.0',id='<clip_id>',messages=[dict(role='user',content=w.PROMPT),dict(role='assistant',content='')],videos=['<absolute_clip_path>'],metadata=dict(source_id='<source_id>',source_path='<absolute_source_path>',source_sha256='<sha256>',clip_sha256='<sha256>',start_seconds=None,end_seconds=None,session_group='<same_match_session_group>',split=None,review_status='pending',target_origin=None,reviewer='',reviewed_at='',complete_point=False,fully_observed_point=False,observed_shots='',observed_positions='',result_visibility='unknown',observed_result=None,uncertain_information='',quality_limitations='',observations=[]))
(T/'gold_record.template.json').write_text(json.dumps(template,ensure_ascii=False,indent=2));(T/'commentary_prompt.txt').write_text(w.PROMPT)
# Human-readable meanings for all editable fields, with explicit uncertainty vocabularies.
desc={
'clip_id':'자동 생성 추출 기록과 같은 ID. 수정하지 않음','source_id':'등록 원본 ID. 수정하지 않음','source_path':'원본 절대 경로. 수정하지 않음','source_sha256':'원본 해시. 수정하지 않음','session_group':'동일 경기/촬영 세션 그룹. 등록 시 지정, 재인코딩본도 같은 그룹','clip_path':'추출 MP4 절대 경로. 수정하지 않음','clip_sha256':'클립 해시. 수정하지 않음','start_seconds':'원본 기준 시작 초. 수정하지 않음','end_seconds':'원본 기준 종료 초. 수정하지 않음','duration_seconds':'실제 출력 프레임 수/30. 수정하지 않음','split':'미지정 유지. JSONL은 null','review_status':'사람 검수 필요 또는 검수 완료','reviewer':'검수자 식별자','reviewed_at':'검수 시각, ISO 8601 권장','target_origin':'human: 사람이 작성/영상 대조 교정한 정답. 모델 원문을 자동 정답으로 사용하지 않음','match_confirmed':'yes/no/unknown. 실제 포인트 진행 근거가 있어야 yes','match_evidence':'서브/리턴→연속 교환→플레이 종료 등 관찰한 경기 흐름. 파일명/자막만으로 경기 확정 금지','two_players_visible':'yes/no/unknown. 대기자/옆 코트 인물 제외','same_ball_exchange':'yes/no/unknown. 같은 공이 양쪽에서 반복 반환되는지','rally_start_included':'yes/no/unknown. 서브 또는 첫 교환을 직접 확인했는지','rally_end_included':'yes/no/unknown. 마지막 플레이와 멈춤을 확인했는지','observed_shots':'실제 본 샷만 시간 순서로 기록. 샷 종류 불명은 종류 미확인','observed_positions':'화면 가까운/먼쪽 인물 및 코트 선을 근거로 위치 기록. 코트 교대 시 화면 위치는 신원과 다름','result_visibility':'visible/not_visible/unknown. visible은 최소한 실제 중단/종료 근거가 보이는 경우','observed_result':'직접 보이는 종료만. 예: 랠리 중단. 승자/인아웃/득점 근거 없으면 쓰지 않음; 결과 불명은 빈칸','result_evidence_start':'결과 근거 시작 초, 클립 기준','result_evidence_end':'결과 근거 종료 초, 클립 기준','uncertain_information':'공 궤적/샷 종류/승자 등 확인 못한 항목을 관찰 사실과 분리','quality_limitations':'작은 공, 먼 선수, 흐림, 컷 전환, 화면 이탈, 자막, 시간 재표본화 등','approved_commentary':'사람이 영상과 대조한 최종 한국어 1~3문장. 관찰 한계도 필요 시 포함','final_use':'pending/approved/rejected','review_notes':'사용 제외 사유/재검토 사항'}
w.csvwrite(T/'review_field_guide.csv',['field','meaning'],[dict(field=k,meaning=desc[k]) for k in w.REVIEW])
(O/'DATA_REQUIREMENTS.md').write_text('''# 실제 경기 데이터 확보 기준

현재 확인된 실제 경기 포인트는 0개입니다. 연습 교환과 경기 포인트를 별도로 관리합니다. 파일명, 유명 선수 이름, 관중, 점수 자막 하나만으로 경기라고 판정하지 않습니다.

| 항목 | 우선 확보 조건 | 불충족·불명일 때 |
|---|---|---|
| 두 선수 | 같은 코트 네트 양쪽 선수의 준비·이동·타구가 대부분 보임 | 대기자/옆 코트와 혼동되면 미확인 |
| 여러 번의 타구 | 같은 공의 양쪽 반복 반환. 예를 들어 4회 이상 타구가 분명한 구간을 우선 선택 | 정확한 타구 수가 안 보이면 수를 쓰지 않음; 피딩/일방 반복 타구는 별도 |
| 경기 맥락 | 서비스/리턴 등 포인트 시작, 연속 플레이, 종료와 다음 준비의 흐름 | 경기 여부가 불명하면 연습/미확인으로 보류 |
| 시작·종료 | 첫 타구 전 준비와 마지막 플레이 후 1초 안팎 여유를 원본에 포함 | 5~15초는 목표 길이일 뿐. 긴 포인트는 전체 동작을 우선 보존 |
| 결과 | 공의 마지막 이동과 선수의 플레이 종료가 보임 | 중단은 보이지만 승자는 불명일 수 있음. 승자·득점·인아웃은 별도 근거 없으면 미확인 |
| 화질·구도 | 가로 전체 코트, 네트와 기준선 식별, 흔들림·가림·컷 전환이 적음. 가능하면 720p 이상/약 30fps | 수치보다 실제 공/먼 선수 판독 가능성이 중요. 높은 해상도도 작은 공의 식별을 보장하지 않음 |
| 원본 정보 | 원본 파일·획득 출처 설명·촬영/경기 세션을 제공 | 같은 경기의 재녹화/다른 화질도 같은 세션 그룹으로 묶음 |

이는 이 프로젝트의 우선 선정 기준이며 테니스 경기의 법적/공식 정의나 정답 판별 알고리즘이 아닙니다. 점수판과 선수 실명은 필수 조건이 아닙니다. 이름/점수 없이 화면 기준 지칭으로 중계할 수 있습니다.

첫 단계는 실제 경기 포인트 3~5개를 사람이 확인하는 것입니다. 여유가 생기면 서로 다른 경기/세션을 포함해 20~30개로 늘립니다. 20~30개는 소규모 과제의 확보 목표이며 학습 성능을 보장하는 수량이 아닙니다. 세션별 중복과 미완결 구간을 독립 포인트 수로 부풀리지 않습니다.

등급: A=실제 경기·연속 교환·시작/종료 및 관찰 가능한 결과가 확인됨, B=실제 경기 교환은 확인되나 경계 또는 결과가 불명(부분 설명/한계 표시용), 보류=경기/같은 공 교환 미확정, 제외=피딩·단순 스윙·분석용 자세 영상. 결과 visible이라도 승자는 미확인일 수 있습니다.
''')
(O/'JSONL_FORMAT.md').write_text('''# 학습용 정답 해설 JSONL 설계

한 줄에 한 클립의 JSON 객체를 UTF-8로 저장합니다. 기존 프로젝트 build_forehand_sft.py의 messages/videos 구조와 forehand_vlm.py의 load_records 형식을 재사용합니다. 포핸드 전용 라벨과 12/5/3 분할 검사는 재사용하지 않습니다.

- gold_unsplit.jsonl: messages, videos, metadata를 가진 정답 원장. 영상·원본 해시, 시간, 세션, 관찰 사건과 검수 근거를 포함합니다.
- sft_unsplit.jsonl: 같은 원장에서 messages/videos만 남긴 입출력 형식. videos에는 실제 MP4 절대 경로 1개, user.content에는 <video>가 처음에 정확히 1개, assistant.content에는 사람이 검수한 한국어 정답을 저장합니다.
- metadata.split=null 유지. train/validation/test 파일을 만들거나 배정하지 않습니다. 향후 분할은 같은 경기/세션/내용 중복 그룹이 섞이지 않도록 별도 결정해야 합니다.

구조 템플릿: templates/gold_record.template.json. 승인 레코드용 JSON Schema: templates/gold_record.schema.json. 템플릿의 빈 해설·가짜 경로·pending 상태는 의도적으로 승인 스키마를 만족하지 않으며 학습 예제가 아닙니다. 현재 두 JSONL은 모두 0행입니다. 승인된 실제 경기 정답이 아직 없으므로 해설이나 시각을 만들어 채우지 않았습니다.

metadata.observations는 클립 기준 초(start_seconds/end_seconds), 종류(kind=shot/position/outcome/other), 화면 인물, 샷 후보, 코트 위치, 관찰 사실, 확실성(certainty=observed/uncertain), 정답 문장과의 연결(commentary_sentence), 한계를 보존합니다. 원본 기준 시간은 metadata.start_seconds/end_seconds입니다. 추출 프레임의 실제 원본 PTS는 별도 source_pts.json에 있습니다. 명목 시작초를 단순 더한 값은 재표본화/VFR 때문에 정확한 원본 프레임 시각과 다를 수 있습니다.

해설의 모든 사실을 영상과 대조하고 근거 시간과 연결해야 합니다. 반환·샷 종류·코트 위치를 읽지 못하면 빈칸/미확인으로 남기고 관찰 한계를 정답에 표시합니다. 결과가 불명일 때는 observed_result=null로 두고 승자/득점 설명을 쓰지 않습니다. 결과가 visible이어도 관찰한 중단만 적을 수 있으며 승자 확정과 동일하지 않습니다. complete_point는 시작/종료 모두 확인된 구간, fully_observed_point는 추가로 결과 근거가 있는 구간입니다.

export는 검수 완료/approved, 검수자·시간, 실제 경기/두 선수/같은 공 교환 yes, human 정답, 변경되지 않은 파일/시간/세션 및 샷·위치의 관찰 근거 연결을 요구합니다. 결과 visible이면 결과 근거 시간과 outcome 사건 연결도 요구합니다. pending/rejected는 정답에 넣지 않습니다. 관찰 불명 행은 근거 사실로 연결할 수 없습니다.

스키마와 export 검사는 구조·시간·파일 무결성을 검사합니다. 사람이 잘못 승인하거나 근거에 없는 문장을 적는 것까지 자동으로 알아내는 사실 판별기는 아닙니다. 점수·실명·승자·구속·회전·의도를 추가하지 않았는지 사람이 최종 확인해야 합니다. 기존 기본 모델 출력은 정답이 아니며 이 파이프라인에서 자동 복사하지 않습니다. 모델 원문을 참고했더라도 영상 대조와 사람 교정·승인 없이는 정답으로 승격하지 않습니다.

기존 load_records 입력 형식 호환성만 합성 영상으로 점검했습니다. 실제 SFT 실행/학습기 연결/모델 성능은 시험하지 않았습니다.
''')
(O/'WORKFLOW.md').write_text(f'''# 새 경기 영상이 들어왔을 때의 최소 작업 흐름

이 폴더는 준비 도구입니다. 현재 신규 실제 경기 영상 등록/추출/정답 생성은 0건입니다. 다운로드·모델 로딩·학습 기능은 없습니다.

기존 환경: $TENNIS_WORKSPACE/tennis-vlm-env/bin/python
도구: {O}/workflow.py
모든 새 작업 결과는 이 폴더의 runs/ 아래에만 생성됩니다. 기존 파일을 덮어쓰지 않습니다. 기존 프로젝트 코드에는 손대지 않았습니다. OpenCV+Pillow와 표준 라이브러리만 사용하고 추가 설치하지 않았습니다.

## 1. 사용자가 원본과 정보를 준비

실제 경기 파일을 새 원본 폴더에 올리고 절대 경로, 같은 경기/촬영 세션 그룹, 출처 설명을 제공합니다. 원본은 이동·편집하지 않습니다. 먼저 DATA_REQUIREMENTS.md 조건으로 3~5개 포인트가 있는지 원속도 재생으로 확인하세요. 원본의 정확한 시작/종료 초를 아직 모르면 등록 뒤 대표 프레임으로 개요를 보되, 표본만으로 경기 여부나 타구 접촉을 확정하지 마세요.

아래 NEW_SOURCE, SESSION_GROUP은 설명용 자리표시자입니다. 실제 값으로 바꾸고 실행합니다. 세션 그룹에는 영문·숫자·밑줄·하이픈을 사용합니다.

```bash
PY=$TENNIS_WORKSPACE/tennis-vlm-env/bin/python
TOOL={O}/workflow.py
NEW_SOURCE='/새로_업로드한_원본의_절대경로.mp4'
SESSION_GROUP='same_match_session_01'
"$PY" -B "$TOOL" register --source "$NEW_SOURCE" --session-group "$SESSION_GROUP" --note '출처와 실제 경기 관련 설명'
```

원본 SHA-256·크기·수정시각·FPS·해상도·길이 추정치, source_overview.jpg(12표본), source.json, 빈 segments.csv를 생성하고 JOB 경로를 출력합니다. 134개 기존 목록 및 이 준비 폴더의 등록 원본과 바이트 중복이면 등록을 거부합니다. 재인코딩/크롭/같은 경기 다른 녹화본은 해시만으로 잡히지 않으므로 사람이 같은 세션 그룹으로 관리해야 합니다. metadata 길이는 frame_count/fps 추정이며 특히 VFR/화면녹화는 마지막 구간 실제 재생 확인이 필요합니다.

## 2. 사람이 구간 선택 후 추출

JOB/segments.csv를 Excel 또는 편집기로 열어 사람이 확인한 구간만 추가합니다. 열: clip_id, start_seconds, end_seconds, selection_note. 시간은 원본 기준 초, 시작 포함/종료 제외입니다. ID는 예를 들어 MATCH001_P001처럼 ASCII로 작성합니다. 자동으로 포인트 시간을 채우지 않습니다. 5~15초를 우선하되 첫 준비/서브부터 마지막 플레이와 회복까지 자르지 않도록 조정합니다. 겹치는 구간과 이미 등록한 같은 ID는 거부합니다.

```bash
JOB='register 명령이 출력한 실제 경로'
"$PY" -B "$TOOL" extract --job "$JOB" --segments "$JOB/segments.csv"
```

새 batch-... 폴더에 MP4, 12프레임 모음, 모든 출력 프레임의 원본 PTS, manifest, human_review.csv, observations.csv를 생성합니다. 출력 MP4는 원본 크기의 mp4v/30fps, 오디오 없음입니다. 기존 추출 코드의 OpenCV 방식·타임스탬프 매핑·대표 이미지·전체 출력 디코딩 검사를 재사용해 별도 도구로 구성했습니다. 전체 긴 원본을 다시 디코딩하지 않고 선택 구간 부근으로 seek합니다. PTS가 없거나 역행하면 시간을 추측하지 않고 실패합니다. 재표본화 오차는 manifest에 기록되므로 검수해야 합니다. MP4 브라우저/Windows 재생 지원은 플레이어 코덱에 따라 다를 수 있습니다. 실패한 batch는 FAILED.json을 남기고 정답에 사용하지 않습니다.

## 3. 사람 검수

MP4를 원속도/저속으로 보고 human_review.csv를 작성합니다. 관찰 사실(observed_shots, observed_positions, observed_result)과 uncertain_information을 분리합니다. 두 선수/연속 교환/경기/시작·종료는 yes/no/unknown, 결과는 visible/not_visible/unknown입니다. 모르는 항목을 no나 yes로 강제하지 마세요. 판단 어려운 후보는 사람 검수 필요/pending으로 남깁니다. 결과 불명일 때 observed_result는 빈칸입니다. approved_commentary에 영상으로 지지되는 한국어 1~3문장과 필요한 한계를 작성합니다. 검수자, 검수 시각, target_origin=human을 기록하고 승인할 때만 review_status=검수 완료, final_use=approved로 바꿉니다.

observations.csv에는 관찰 사건을 한 행씩 작성합니다. start/end는 **클립 기준 초**입니다. 샷 종류 불명은 shot_type=unknown, 위치 불명은 court_position=unknown으로 남깁니다. kind는 shot/position/outcome/other, certainty는 observed/uncertain입니다. observed_fact는 실제 보이는 사실, uncertainty_note는 한계입니다. 사실 근거로 연결할 때 commentary_sentence에 최종 해설의 해당 문장/구절을 정확히 붙여 넣습니다. 승인에는 관찰된 샷과 위치 근거가 각각 필요합니다. 결과를 관찰했다면 outcome 행과 결과 근거 시각도 필요합니다. 불확실한 사건은 확정 해설의 근거로 연결하지 않습니다. 시간별 '가까운/먼쪽'은 화면 기준이며 교대 후 같은 사람을 보장하지 않습니다.

자세한 열 설명은 templates/review_field_guide.csv에 있습니다. CSV는 UTF-8 BOM이 있어 Excel에서 열 수 있습니다. 사본으로 수정했다면 아래 명령의 --review, --observations에 사본 경로를 지정할 수 있습니다. 원본 추출 시간·경로·해시·split 열은 변경하지 마세요.

## 4. 검수된 정답만 내보내기

```bash
BATCH='extract 명령이 출력한 실제 batch 경로'
"$PY" -B "$TOOL" export --batch "$BATCH"
```

새 export-... 폴더에 gold_unsplit.jsonl(근거 포함), sft_unsplit.jsonl(기존 입출력 형식), export_report.json을 생성합니다. 미검수 후보는 제외하며 승인 후보가 없으면 0행입니다. split은 null이며 학습을 실행하지 않습니다. 전체 정답률/학습 성능은 사람 정답과 평가 설계 없이는 보고할 수 없습니다. schema와 제한은 JSONL_FORMAT.md를 참고하세요.

## 이번 검증 범위

합성 도형 영상만 임시로 만들어 등록→추출→검수 전 제외→구조/근거 검사→JSONL 내보내기와 기존 load_records 파서 호환성을 점검했습니다. 합성 파일과 테스트 정답은 임시 폴더 종료 시 제거했습니다. 기존 테니스 영상의 새 추출/재디코딩, 모델 추론, 학습은 실행하지 않았습니다. selfcheck_results.json에 검사 결과가 있습니다. 실제 새 경기 영상의 VFR/코덱은 들어온 뒤 별도 확인이 필요합니다.
''')
print('Templates and documentation created')
