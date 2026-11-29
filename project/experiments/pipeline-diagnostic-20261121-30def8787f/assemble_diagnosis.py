from pathlib import Path
import csv,hashlib,json,statistics,sys,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from xlsx_utils import create_workbook
J=lambda p:json.loads(p.read_text());JL=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
plan=J(R/'diagnostic-plan.json');cpu=J(R/'cpu_existing_analysis.json');probes=[]
assessment={('A','fiction_old_schema'):('pass','fail_schema_and_empty_commentary','가상 관찰이 충분해도 기존 지시에서는 빈 해설과4개 필드 누락. EOS28토큰, 상한 아님.'),('A','fiction_plain_commentary'):('pass','pass_minimal_natural_language','동일 가상 백핸드/로브와 결과 불명확성을2문장으로 설명. A는 성능 평가에서 제외.'),('B','two_existing_frames'):('pass','partial_visual_content','테니스/선수/BEIJING·MELBOURNE 표지는 읽었지만 두 번째 파란 코트를 흰색으로 오인.'),('C','M03_P04'):('pass','fail_semantic_and_repetition_limit','서버를 화면 위/아래로 답하지 않고 오른쪽 측면으로 표현, 준비 동작 문장을 반복하다256토큰 상한. 종료 방식 미응답.'),('C','M04_P03'):('pass','partial_server_but_fail_end_and_repetition','화면 아래쪽 서버 위치는 설명했으나 서브 이후 문장을 반복하다256토큰 상한. 두 서브의 실패/종료 방식 미응답.')}
for ph in ('A','B','C'):
 d=J(R/('probe_'+ph)/'results.json');assert not d['errors']
 for r in d['records']:
  transport,outcome,note=assessment[(ph,r['name'])];probes.append({**r,'transport_assessment':transport,'task_assessment':outcome,'analysis_note':note,'assessor':'AI-assisted diagnostic observation; not human gold review','performance_evaluation_excluded':True})
with (R/'minimal_tests.jsonl').open('x') as f:
 for r in probes:f.write(json.dumps(r,ensure_ascii=False)+'\n')
findings=[
 {'category':'확정된 코드 오류','status':'confirmed_validation_and_parser_defects','items':[{'finding':'초기 Baseline JSON 파서는 잘린 루트 대신 내부 타구 객체를 추출했다.','evidence':'실제4개(M01_P01,M01_P04,M03_P02,M03_P04)에서 parsed_output={t,actor,shot}, parse_error=None인데 루트는 잘림.','scope':'초기 eval-20261121-9a6374022a/run_inference.py의 진단용 파서. 이후 A/평가기에서는 엄격 파서 사용.','fix':'새 output_validation.py는 첫 루트가 완전해야 통과, 필수 키 및 빈 commentary 검사.'},{'finding':'런타임 success가 스키마/해설 성공을 보장하지 않는다.','evidence':'기존2단계18개 모두 전체 응답은 nonempty라 status=success, commentary는빈문자열/4필드누락.','scope':'실행 상태와 내용 상태를 분리하지 않은 검증 누락. 기존 최종 보고서는 이미0/18을 구분했다.','fix':'새 runner가 raw,parse,schema,content 상태를 별도 저장. 의미 정확성은 파서가 판단하지 않음.'}]},
 {'category':'확인된 입력 형식 오류','status':'none_confirmed_in_tested_paths','items':['18개 캐시 RGB/영상 해시,64프레임 순서/FPS/시각 확인. 비디오2개를 독립 CPU 인코딩해 A의 encoded hash와 일치.','공식 예제와 메시지 role/assistant prefix,RGB정규화,patch16/merge2,metadata/do_resize=False,입력 길이 이후 디코딩 방식을 대조.','실제 B/C 비전 인코더 호출과 유한한 비전 출력특징 확인. 이미지는224,영상은각3584 feature/token개.','전달 형식 정상은 동작·결과 판단 정확성을 보장하지 않음.']},
 {'category':'프롬프트 및 출력 스키마 문제','status':'reproduced_with_same_fictional_input','items':['동일 가상 관찰: 기존 스키마 지시에서는 빈 commentary, 단순 자연어 지시에서는 두 문장 생성.','이전18개는원문자체빈commentary이며파싱손실아님.13~44토큰EOS,512상한으로잘린것아님.','어느 한 문장·빈 기본값·제약이 단독 원인인지는 아직 분리하지 않음.']},
 {'category':'모델의 시각적 이해 한계','status':'content_failures_observed_under_current_settings','items':['B에서두번째파란코트를흰색으로오인. 기본인식일부작동하지만세부정확성실패.','C두개는올바른크기의비전특징을계산했지만반복으로종료방식을답하지못함.','이 결과는현재모델/양자화/해상도/프롬프트/greedy조건의관측이며4B본질적한계의단독증명아님.']},
 {'category':'현재 증거로 판단할 수 없는 문제','status':'unresolved_no_extra_gpu_runs','items':['빈문자열스키마기본값,지시복잡도,정보부족중어느단일요소의영향인지','greedy/repetition설정,양자화,영상공간/시간해상도,모델자체능력의각기여도','모든라켓-공접촉/바운스/네트접촉의가시성. 입력에스윙장면은있지만완전한이벤트정렬검수는안함.']}]
summary={'purpose':'Pipeline verification, not performance improvement','direct_empty_commentary_cause':'The model already generated commentary="" in the raw JSON and ended with EOS. Parser preserved it. Paired A proves current prompt/schema can reproduce blank output even with a meaningful fictional observation; simple request on same facts yields prose. Specific single wording not isolated.','existing_raw_audit':cpu,'test_assessments':[{k:r[k] for k in ('phase','name','transport_assessment','task_assessment','analysis_note','generation_stats','generation_seconds','memory')} for r in probes],'categories':findings,'minimal_GPU_calls':len(probes),'extra_GPU_after_C':0,'OOM_or_runtime_errors':0,'no_reinstall_download_finetuning':True,'no_old_metrics_recomputed_or_upgraded':True,'current_core_4B_loader_note':'forehand_vlm.load_base/processor are hardcoded2B; 4B runners explicitly load the pinned4B model and do not call them. No 2B mix-up found in active4B paths.','readiness':{'transport_diagnostics':'passed tested paths','current_schema_heavy_stage2':'not_ready','large_performance_rerun':'defer until schema/nonempty validators and minimal semantic checks pass','small_controlled_diagnostics':'technically possible with saved validation/logging; no additional runs performed'},'new_files_and_reasons':{'output_validation.py':'confirmed nested-root/empty-caption validation guards, no generation text repair','audit_existing.py':'raw/TXT/parsed comparisons, parsing/schema/content distinction, actual-data regression','verify_inputs_cpu.py':'frame cache reuse, role/token/timestamp/normalized-tensor checks before GPU','run_minimal_probe.py':'gated5 calls, exact token IDs/prefix/decode, visual forward hook and metadata','all_report_and_frame_files':'new diagnostic artifacts only'},'sources':plan['sources']}
dump(R/'diagnostic_findings.json',summary)
dump(R/'gate_C_stop.json',{'further_GPU_runs':False,'reason':'Requested2 video probes completed; repetition/output-limit failure established, no further timing/cap/prompt sweep or18-video rerun needed.','runtime_errors':0})
# Human-friendly tables.
sheets=[{'name':'진단결론','rows':[['항목','결론'],['빈 commentary 직접 원인','모델 원문 자체가 빈 문자열; 파싱 손실/512토큰 상한 아님'],['A 대조','같은 가상 관찰로 기존 스키마는 빈 해설, 단순 지시는2문장 생성'],['입력 전달','검증한 role/프레임/시각/토큰/비전 forward/디코딩은 정상'],['남은 문제','스키마 준수 및 시각 내용 오인/영상 반복은 남음'],['범위','새 GPU5회(A2/B1/C2), 성능 평가 제외. 기존 결과 변경 없음'],['보존','기존7074개 파일 해시·크기·mtime 검증'],['다음 실험','현재2단계스키마 그대로인 대규모 실험은 보류, 소규모 진단은 가능']],'widths':[30,115],'row_height':65}]
rows=[['분류','확인 상태','근거/내용']]
for f in findings:rows.append([f['category'],f['status'],json.dumps(f['items'],ensure_ascii=False,indent=2)])
sheets.append({'name':'문제분류','rows':rows,'widths':[32,50,150],'row_height':180})
tests=[['단계','테스트','전달/디코딩','내용 판정','원문','특수토큰 포함 원문','해석','입력 토큰','출력 토큰','EOS','상한','생성 초','GPU peak MiB','비전 호출 수']]
for r in probes:tests.append([r['phase'],r['name'],r['transport_assessment'],r['task_assessment'],r['output'],r['decoded_raw_with_special_tokens'],r['analysis_note'],r['input_tokens'],r['generation_stats']['generated_tokens'],r['generation_stats']['ended_with_eos'],r['generation_stats']['reached_token_limit'],r['generation_seconds'],r['memory']['sampled_device_peak_mib'],len(r['visual_forward_calls'])])
sheets.append({'name':'최소테스트5','rows':tests,'widths':[16,36,24,55,110,110,100,20,20,16,16,20,24,24],'row_height':180})
raw=[['출처','clip_id','전체 원문 비어 있음','raw commentary 빈 문자열','파싱 성공','필수 스키마','내용 검사','상태','저장파싱=엄격파싱','TXT=레코드','원문','저장 parsed','엄격파싱 문제','필드/내용 문제','출력 토큰','종료 사유']]
for r in JL(R/'raw_parse_schema_audit.jsonl'):
 v=r['validation'];raw.append([r['source'],r['clip_id'],not v['raw_nonempty'],r['raw_commentary_missing_or_empty'],v['parse_success'],v['schema_valid'],v['content_valid'],v['status'],r['stored_parse_matches_strict'],r['raw_txt_matches_record'],r['raw_output'],json.dumps(r['stored_parsed'],ensure_ascii=False),v.get('parse_error'),json.dumps({'missing':v.get('missing_keys'),'issues':v.get('content_issues')},ensure_ascii=False),r['generation_stats']['generated_tokens'],r['generation_stats']['finish_reason']])
sheets.append({'name':'기존출력72','rows':raw,'widths':[25,18,24,26,20,20,20,32,28,24,110,100,80,85,20,22],'row_height':150})
frames=[['clip_id','영상 초','원본 FPS','입력 크기','형태','고유 프레임 수','프레임 번호','시간','RGB 해시','64프레임 시트']]
for r in JL(R/'verified_frame_metadata.jsonl'):frames.append([r['clip_id'],r['duration_seconds'],r['source_fps'],'448×256',json.dumps(r['verified_array_shape']),r['unique_frame_hashes'],json.dumps(r['source_indices']),json.dumps(r['sample_times_seconds']),r['sampled_rgb_sha256'],{'text':'프레임 시트','link':Path(r['diagnostic_frame_sheet']).as_uri()}])
sheets.append({'name':'프레임18','rows':frames,'widths':[18,20,20,24,28,24,110,110,80,26],'row_height':100})
create_workbook(R/'pipeline_diagnostic.xlsx',sheets)
with (R/'minimal_tests.csv').open('x',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(tests)
with zipfile.ZipFile(R/'pipeline_diagnostic.xlsx') as z:
 assert z.testzip() is None
 for name in z.namelist():
  if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
print('Diagnosis JSON, 5-sheet Excel and CSV saved.')
