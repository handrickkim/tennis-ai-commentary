_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
from collections import Counter
import hashlib,json,os,re,sys
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from domain import Repository
from server import DEFAULT_DATASET,DEFAULT_ORACLE,PROJECT
J=lambda p:json.loads(p.read_text())
repo=Repository(DEFAULT_DATASET,DEFAULT_ORACLE,PROJECT);unit=J(ROOT/'artifacts/unit_http_test_results.json');ui=J(ROOT/'artifacts/ui_dom_test_results.json');media=J(ROOT/'artifacts/video_stream_test_results.json');preserve=J(ROOT/'artifacts/preservation-verification.json');previews=J(ROOT/'previews/manifest.json')
log=(ROOT/'artifacts/server.log').read_text();pid=int(re.search(r'PID (\d+)',log).group(1));assert Path(f'/proc/{pid}/cwd').resolve()==ROOT
summary={'system_type':'event_based_semiautomatic','local_URL':'http://127.0.0.1:8765/','PID':pid,'binding':'127.0.0.1','app_root':str(ROOT),'data':repo.summary(),'tests':{'unit_HTTP':unit,'UI_interaction_test_double':ui,'HTTP_video_decode18':{'success':media['success'],'clips':media['clips_tested'],'positions_per_clip':5,'decoded_HTTP_frames':sum(len(r['decoded_frames']) for r in media['records']),'local_preview_match':all(r['HTTP_matches_local_preview_decode'] for r in media['records']),'all_same_source_frame_count':all(r['same_frame_count_as_source'] for r in media['records']),'native_browser_rendering_tested':False}},'previews':{'count':len(previews['records']),'format':'VP8/WebM','new_packages':False,'originals_preserved':True,'frame_count_and_FPS_preserved':True,'max_side':1280,'video_only_no_audio_copy':True,'bytes':sum(p['preview_bytes'] for p in previews['records'])},'model_policy':'6 saved Oracle outputs reused, no fresh GPU inference, no automatic adoption','source_files_unchanged':preserve,'limits':['Input-event fidelity determines template truth; not video-only automatic recognition','7 unreviewed points remain drafts with copied prefix','Template sentences have not received separate human prose review','No native browser/clipboard/visual layout test runner installed; HTTP decode + DOM simulation tested','Preview is lossy and video-only; original MP4 separately available']}
(ROOT/'artifacts/completion_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
diagram='''flowchart LR
  A["원본 JSONL · 18개<br/>검수11 / 미검수7"] --> B["상태 보존 · 이벤트 검증"]
  B --> C["규칙 기반 템플릿"] --> D["최종 해설 / 미검수 초안 · 복사"]
  V["원본 MP4 보존"] --> W["VP8 미리보기"] --> H["사람의 영상 확인"]
  Q["기존 Qwen Oracle 원문6개"] --> R["나란히 비교 · 자동 반영 없음"]
'''
(ROOT/'artifacts/system_diagram.mmd').write_text(diagram)
L=[]
def a(s=''):L.append(s)
a('테니스 AI 중계 — 최종 이벤트 기반 반자동 시스템 구현 보고');a('2026-11-21 Asia/Seoul');a('앱 경로: '+str(ROOT));a('현재 실행: http://127.0.0.1:8765/ / PID '+str(pid));a()
a('18개 이벤트를 읽어 한국어 규칙 템플릿 해설을 생성하고 영상·타구 순서·득점/실수 주체·검수 상태·기존 Qwen 원문을 비교하는 앱을 구현했다. 완전 자동 영상 인식 중계가 아니라 이벤트 기반 반자동 중계임을 화면 상단에 명시했다. 최종 해설은 항상 템플릿이며 Qwen 출력은 자동 채택하지 않는다.');a()
a('실행 방법')
a((_WS + '/tennis-vlm-env/bin/python -B $TENNIS_WORKSPACE/tennis-commentary/semiauto-commentary/server.py --port 8765'))
a('현재 이미 실행 중이다. 재시작할 때 위 명령을 사용한다. VSCode Remote-SSH의 포트(Ports) 탭에서8765를 전달하고 표시되는 로컬 주소를 Windows 브라우저에서 연다. 보통 http://127.0.0.1:8765/ 이다. 서버는127.0.0.1에만바인딩되고외부공개/배포는하지않았다. 직접실행한서버는Ctrl+C로종료한다. 현재PID는이보고서상단과artifacts/server.log첫줄에서확인할수있다.')
a('추가 웹 프레임워크가 설치되어 있지 않아 Python 표준 라이브러리 HTTP 서버와 HTML/CSS/JavaScript를 사용했다. 기존 OpenCV는 미리보기 생성·미디어 검증에만 사용한다. 실행 중인 서버는 모델/torch를 불러오지 않는다.');a()
a('구현 기능')
for text in ['18개 포인트 목록, ID검색, 검수완료/미검수 필터 및 선택','브라우저용 영상 재생·탐색, 미리보기 새창, 원본MP4다운로드','서브 선수·득점 선수·실수 선수·종료 유형·타구 수 표시','전체 타구 순서/선수/타구·서브 폴트 결과 표','규칙 기반 해설 자동 생성·생성 버튼·복사, 복사 제한 시 Ctrl+C 대체','저장된Oracle A/B 원문6개를템플릿과나란히비교. 미제공15개포인트는결과없음을표시','Qwen사실불일치분석이있는경우경고, 없더라도검증미완료참고원문으로표시','원본데이터·검수플래그읽기전용, 상태변경·모델추론·최종Qwen자동반영API없음']:a('- '+text)
a()
a('해설 규칙과 데이터 검증')
a('원본은 '+str(DEFAULT_DATASET)+'. commentary_reviewed=true11개, false7개를 그대로 보존했다. true/false를다시판정하거나원본에써넣지않는다. false7개는화면의초안경고·해설제목·배지와복사문앞[미검수 초안]으로표시하고 confirmed_data_eligible=false다. 검수완료는원본이벤트/해설데이터의상태이며새템플릿문장을사람이별도검수했다는뜻은아니다.')
a('18개모두타구번호/개수,첫서브주체,득점·종료주체등의기본정합성검사를통과했고오류·경고0이다. 위너13개,아웃1개,네트실수3개,더블폴트1개다. 위너는마지막타구선수와득점선수를확인하고,아웃·네트실수는마지막실수주체와득점주체를다르게표현한다.')
a('10구이상인9개에만긴랠리끝에표현을쓴다.9/10경계검사와전체18개적용대상을검증했다. 더블폴트는shot_count=null/rally_shot_count=0,두서브시도이므로일반랠리2구로세지않고랠리없이득점결정으로생성한다.')
a('드롭샷/발리/로브/스매시같은주요이벤트는원래순서·주체를유지해묶는다. M04_P02의드롭샷→양쪽발리→아래쪽슬라이스네트실수순서를검사했다. 일반랠리는실제로기록된포핸드/백핸드/슬라이스유형만요약한다. commentary 원문을복사해쓰지않고이벤트만으로생성함을변조복사본테스트로확인했다.')
a('알수없는득점/서브/실수주체는반대선수등을추측해채우지않는다. 타구수불명일때긴랠리를임의적용하지않는다. 명시적모순이있으면득점문장을만들지않고이벤트확인이필요하다는안내로차단한다. 이런불명/모순처리는현재원본을변경하지않은메모리상테스트fixture로검증했다.');a()
a('템플릿 예시')
for cid in ['M03_P04','M04_P02','M04_P03','M02_P05','M01_P01']:a(cid+': '+repo.templates[cid]['copy_text'])
a()
a('Qwen 비교와 최종 해설 정책')
a('기존 '+str(DEFAULT_ORACLE)+'의3포인트×A/B6개원문과기존AI참고분석을읽기만한다. 정답이벤트를제공한Oracle조건이므로영상-only성능으로표시하지않는다. 원문을교정하거나새GPU추론을실행하지않았다.')
a('M03_P04의QwenB는주요흐름을맞힌원문이지만한문장이고별도사람검수미완료여서자동반영하지않는다. M04_P02의Qwen은순서/타구주체를바꾸거나발리로마무리한것처럼설명한다. 새템플릿은드롭샷→양쪽발리→아래쪽백핸드슬라이스네트실수→위쪽득점을규칙으로유지한다. M04_P03의QwenB는위쪽선수의더블폴트로주체가혼동되지만템플릿은아래쪽두서브실패/위쪽득점으로생성한다.')
a('Qwen조건을바꿔도최종텍스트가달라지지않음을실제API+JS DOM동작테스트로확인했다. Qwenverified_for_final=false,auto_adopted=false가6개모두유지된다. 사실불일치경고는기존Oracle실험의AI참고분석에기반하며새사람검수가아니다.');a()
a('영상 재생 호환성 해결')
a('원본18개MP4는보존했다. 원본은FMP4/MPEG4코덱이며로컬파일로는읽히지만최초HTTP/OpenCV디코딩에서partial-file/0x0프레임등호환문제가발생했다. 원본HTTP전체바이트SHA는원본과같았고Range바이트검사도일치해전달중내용변경은없었다.')
a('이미설치된OpenCV의VP8인코더를사용해previews/에WebM복사본18개를만들었다. 패키지/FFmpeg실행파일추가설치는없다. FPS와모든프레임수를유지하고최대변1280px로맞췄으며영상전용/무음미리보기다. 압축에따른손실과일부축소가있으므로정밀확인은원본MP4를사용할수있다. 미리보기를모델입력이나새정답으로쓰지않는다.')
a(f"새미리보기합계{sum(p['preview_bytes'] for p in previews['records'])/1024**2:.1f}MiB, CPU생성시간{previews['total_seconds']:.1f}초다. 재실행시원본·미리보기해시가같으면재사용한다. 미리보기18개가없으면서버는생성명령을안내하고시작하지않아호환문제가있는원본을조용히대체재생하지않는다.")
a('브라우저형식선택참고: https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Video_codecs#vp8 및 https://developer.mozilla.org/en-US/docs/Web/Media/Guides/Formats/Containers#webm . 이는지원형식참고이며현재서버에서브라우저를직접열어재생을육안검수했다는뜻은아니다.');a()
a('실제 테스트 결과')
a(f"단위/HTTP {unit['tests_run']}개: 성공={unit['success']}, 실패={unit['failures']}, 오류={unit['errors']}. 18개로딩/11·7유지/4종종료/주체분리/긴랠리경계/불명·모순/Qwen차단/HEAD·Range·원본다운로드/루프백·허용경로등을검사했다.")
a('UI상호작용:기존VSCodeNode를사용해실제HTTP API에연결한DOM테스트더블에서18개선택,11/7필터,검색,초안복사,생성버튼,영상URL, Qwen A/B변경시최종해설불변,지연응답선택경합,영상메타데이터/오류안내를검증했다. ui_dom_test_results.json success=true다.')
a(f"영상: 실제로컬HTTP에서18개미리보기각각0/1/2프레임·중간·끝근처를읽고탐색했다. 총{sum(len(r['decoded_frames']) for r in media['records'])}개디코딩프레임의SHA가로컬미리보기의동일프레임과모두같았고원본과프레임수/FPS도유지됐다. Content-Type video/webm,206Range응답도검증했다. 최종 video_stream_test_results.json success=true다.")
a('FFmpeg는탐색시일부EOF재연결경고를기록했지만최종18개모든위치의프레임읽기·일치검사는통과했다. 초기원본HTTP실패로그와최종미리보기성공로그를각각보존했다. 이는GPU모델OOM이나모델추론로그가아니다.')
a('검증한것:서버/API/바이트스트리밍/실제디코더/DOM상호작용. 검증하지못한것:서버에브라우저실행기가없어Windows브라우저실제레이아웃·네이티브영상렌더링·OS클립보드권한의육안검수. DOM테스트더블을실제브라우저테스트로보고하지않는다.')
a(f"기존파일{preserve['protected_existing_files']:,}개는SHA256·크기·mtime전부유지,누락0이다. 원본라벨·학습결과·Oracle결과·영상·재사용코드에쓰기없다. 새GPU추론/모델교체/학습/추가패키지설치도없었다.");a()
a('발표에 사용할 구조와 한계')
a('구조: 원본이벤트JSONL(검수11/초안7) → 상태유지·정합성검증 → 규칙템플릿 → 최종해설/초안복사. 별도경로로원본영상→WebM미리보기→사람확인, 기존OracleQwen원문→참고비교. artifacts/system_diagram.mmd를발표자료에옮길수있다.')
a('장점:제공이벤트의득점/실수주체·순서·종료유형을결정론적으로반영,동작비용낮음,영상참조와모델실수비교가능,원본보존. 한계:이벤트입력의진실성을자동으로보장하지않고영상인식이나음성중계생성을수행하지않는다. 미검수7개는정확한최종정답이아니다. 템플릿문장도별도사람검수완료는아니다. Qwen을자유문장최종출력으로신뢰하지않으며이앱의규칙일치를VLM성능으로발표하면안된다.');a()
a('주요 파일')
for name,desc in [('README.txt','실행/포트포워딩/정책/검증명령'),('server.py','표준라이브러리로컬서버·영상Range·원본다운로드'),('domain.py','이벤트검증·정확한역할의템플릿·Qwen참고자료'),('static/','반응형한국어UI'),('prepare_previews.py / previews/manifest.json','기존도구미리보기와원본/프레임/해시기록'),('artifacts/generated_templates.jsonl','18개실제템플릿·초안상태'),('artifacts/template_vs_qwen.csv','최종템플릿과저장Qwen원문비교'),('artifacts/completion_summary.json','기계판독실행·테스트요약'),('artifacts/unit_http_test_results.json','29개검사결과'),('artifacts/ui_dom_test_results.json','UI동작검사범위와브라우저미검증명시'),('artifacts/video_stream_test_results.json','18개실제HTTP디코딩결과'),('artifacts/preservation-verification.json','기존파일보존증거')]:a(name+' — '+desc)
(ROOT/'SYSTEM_REPORT.txt').write_text('\n'.join(L)+'\n')
print('Report, presentation diagram and completion summary written.')
