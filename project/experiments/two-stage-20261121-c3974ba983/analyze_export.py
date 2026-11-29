"""CPU reference evaluation, schema/content audit, stage trace and Excel export."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,re,statistics,sys,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from evaluate_outputs import validated_parse,WINNER,FINISH,norm,types
from xlsx_utils import create_workbook
MODES=('baseline','stage1','stage2')
def j(p):return json.loads(p.read_text())
def jl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def dumpl(p,x):
 with p.open('x',encoding='utf-8') as f:
  for r in x:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan=j(R/'experiment-plan.json');base=Path(plan['baseline']);manifest={r['clip_id']:r for r in jl(R/'input-manifest.jsonl')}
G={r['clip_id']:r for r in jl(R/'dataset-snapshot.jsonl')};eligible={cid for cid,g in G.items() if g['commentary_reviewed'] is True}
results={m:j(R/m/'results.json') for m in MODES};P={m:{r['clip_id']:r for r in results[m]['records']} for m in MODES}
E={m:{r['clip_id']:r for r in jl(R/m/'evaluation_objective.jsonl')} for m in MODES};S={m:j(R/m/'evaluation_summary.json') for m in MODES}
assert len(eligible)==11 and all(len(P[m])==18 and set(E[m])==eligible for m in MODES)
unknowns={'판단불가','확인불가','불명','불확실','모름'}
actors={'위쪽','아래쪽','판단불가'}
finals={'위너','아웃','네트 실수','더블폴트','판단불가'}
def event_ok(e):return isinstance(e,dict) and {'t','actor','shot'}<=set(e) and (e['t'] is None or isinstance(e['t'],(int,float))) and e['actor'] in actors and isinstance(e['shot'],str)
def schema_issues(m,p):
 if p is None:return ['incomplete_root_json']
 required={'server_position','observed_shots','last_shot','finish_type','point_winner','uncertainty'} if m=='stage1' else {'point_winner','finish_type','observed_shots','result_evidence','commentary','uncertain'}
 issues=['missing_'+k for k in sorted(required-set(p))]
 if 'observed_shots' in p:
  if not isinstance(p['observed_shots'],list) or len(p['observed_shots'])>8:issues.append('invalid_observed_shots_list')
  elif m=='stage1' and not all(event_ok(e) for e in p['observed_shots']):issues.append('invalid_shot_event_schema')
 if m=='stage1':
  if p.get('server_position') not in actors:issues.append('invalid_server_position')
  if p.get('last_shot') is not None and not event_ok(p.get('last_shot')):issues.append('invalid_last_shot_schema')
  if p.get('point_winner') not in actors:issues.append('invalid_winner_enum')
  if p.get('finish_type') not in finals:issues.append('invalid_finish_enum')
  if not isinstance(p.get('uncertainty'),str):issues.append('invalid_uncertainty')
  count=p.get('confirmed_rally_shot_count')
  if count is not None and (type(count) is not int or count<0):issues.append('invalid_count')
 else:
  if not isinstance(p.get('commentary'),str):issues.append('invalid_commentary_type')
  elif not p['commentary'].strip():issues.append('empty_commentary')
 return issues
def field_state(p,key):
 if p is None:return 'parse_failed'
 if key not in p:return 'missing_field'
 if norm(p[key]) in unknowns:return 'explicit_unknown'
 table=WINNER if key=='point_winner' else FINISH
 return 'answered' if table.get(norm(p[key])) else 'unrecognized_value'
def shot_types(p):
 out=set()
 for x in (p or {}).get('observed_shots',[]):out|=types(x.get('shot','') if isinstance(x,dict) else x,True)
 return out
allpred=[];schemas={m:{} for m in MODES};objective=[];traces=[];accidental=[];unknown_correct=[];alignment=[]
for m in MODES:
 rows=[]
 for cid,r in P[m].items():
  p=validated_parse(r.get('output',''));issues=schema_issues(m,p);schemas[m][cid]=issues
  rec={**r,'source_mode':r.get('mode'),'mode':m,'validated_output':p,'root_json_complete':p is not None,'full_schema_and_content_valid':not issues,'schema_issues':issues,'evaluation_eligible':cid in eligible,'evaluation_status':'eligible_reviewed_gold' if cid in eligible else 'deferred_unreviewed'}
  rows.append(rec);allpred.append(rec)
 dumpl(R/(m+'_predictions.jsonl'),rows)
 ev=list(E[m].values());s=S[m]
 s['root_json_reviewed11']=sum(e['json_parse_success'] for e in ev)
 s['full_schema_valid_all18']=sum(not x for x in schemas[m].values())
 s['full_schema_valid_reviewed11']=sum(not schemas[m][cid] for cid in eligible)
 s['nonempty_commentary_all18']=None if m=='stage1' else sum(isinstance((validated_parse(r.get('output','')) or {}).get('commentary'),str) and bool((validated_parse(r.get('output','')) or {})['commentary'].strip()) for r in P[m].values())
 s['outcome_field_states_reviewed11']={key:dict(Counter(field_state(validated_parse(P[m][cid].get('output','')),key) for cid in eligible)) for key in ('point_winner','finish_type')}
 s['known_shot_type_clips_reviewed11']=sum(bool(shot_types(validated_parse(P[m][cid].get('output','')))) for cid in eligible)
 s['per_type_reference_set_counts']={t:{'reference_clips':sum(t in e['reference_shot_types'] for e in ev),'predicted_clips':sum(t in e['predicted_shot_types'] for e in ev),'matched_clips':sum(t in e['reference_shot_types'] and t in e['predicted_shot_types'] for e in ev)} for t in ('서브','포핸드','백핸드','발리','스매시','슬라이스','로브','드롭샷')}
 recs=[r for r in P[m].values() if r['status']=='success']
 s['runtime_all18']={'generation_total_seconds':sum(r['generation_seconds'] for r in recs),'generation_mean_seconds':statistics.mean(r['generation_seconds'] for r in recs),'generated_tokens_mean':statistics.mean(r['generation_stats']['generated_tokens'] for r in recs),'sampled_device_peak_mib':max(r['memory'].get('sampled_device_peak_mib',0) for r in recs),'torch_peak_allocated_gib':max(r['memory']['peak_allocated_bytes'] for r in recs)/2**30,'torch_peak_reserved_gib':max(r['memory']['peak_reserved_bytes'] for r in recs)/2**30}
 for cid,e in E[m].items():objective.append({**e,'schema_issues':schemas[m][cid],'winner_field_state':field_state(validated_parse(P[m][cid]['output']),'point_winner'),'finish_field_state':field_state(validated_parse(P[m][cid]['output']),'finish_type')})
# Trace only reviewed11: unreviewed7 receive no reference correctness or accidental-correction verdict.
for cid in G:
 if cid not in eligible:continue
 p1=validated_parse(P['stage1'][cid]['output']);p2=validated_parse(P['stage2'][cid]['output']);a,b=E['stage1'][cid],E['stage2'][cid]
 trace={'clip_id':cid,'stage1':p1,'stage2':p2,'reference':{'point_winner':a['gold_point_winner'],'finish_type':a['gold_finish_type'],'commentary':G[cid]['commentary']},'transitions':{},'source_faithfulness_flags':[],'human_video_review_status':'미검수'}
 for prefix,predkey in [('winner','predicted_point_winner'),('finish','predicted_finish_type')]:
  before,after=a[predkey],b[predkey];correct1,correct2=a[prefix+'_correct'],b[prefix+'_correct']
  kind='wrong_known_to_correct' if before is not None and not correct1 and correct2 else ('unknown_or_missing_to_correct' if before is None and correct2 else ('correct_to_wrong_or_missing' if correct1 and not correct2 else ('wrong_known_to_missing' if before is not None and not correct1 and after is None else 'no_correct_recovery')))
  transition={'before':before,'after':after,'before_correct':correct1,'after_correct':correct2,'kind':kind};trace['transitions'][prefix]=transition
  if kind=='wrong_known_to_correct':accidental.append({'clip_id':cid,'field':prefix,**transition,'note':'No additional visual evidence enters stage2; do not interpret as visual correction'})
  if kind=='unknown_or_missing_to_correct':unknown_correct.append({'clip_id':cid,'field':prefix,**transition})
  if after is not None and after!=before:trace['source_faithfulness_flags'].append('changed_or_added_'+prefix)
 newtypes=shot_types(p2)-shot_types(p1)
 if newtypes:trace['source_faithfulness_flags'].append('new_shot_types:'+','.join(sorted(newtypes)))
 c=(p2 or {}).get('commentary','');count=(p1 or {}).get('confirmed_rally_shot_count')
 if re.search(r'긴\s*랠리|긴\s*공방|장시간.{0,8}랠리|오랜.{0,8}랠리',c) and not(type(count) is int and count>=10):trace['source_faithfulness_flags'].append('long_rally_without_confirmed_count10')
 # names, numeric results/speed, directions absent from source are candidate additions, not proven video hallucinations.
 source=P['stage1'][cid]['output']
 candidates=[term for term in ('다운더라인','크로스','드롭샷','드롭 샷','슬라이스','스매시','발리','포핸드','백핸드','강력','환호','집중') if term in c and term not in source]
 if candidates:trace['source_faithfulness_flags'].append('new_specific_terms_need_review:'+','.join(candidates))
 trace['commentary_nonempty']=bool(c.strip());trace['stage2_missing_fields']=schemas['stage2'][cid]
 traces.append(trace)
dump(R/'accidental_corrections.json',{'wrong_known_to_correct':accidental,'unknown_or_missing_to_correct':unknown_correct,'eligible11_only':True,'unreviewed7_not_assessed':True,'note':'Stage2 audit fields and actual prose can disagree; flagged recoveries require prose/source review before interpretation.'})
dumpl(R/'stage_trace_reviewed11.jsonl',traces);dumpl(R/'evaluation_reviewed11.jsonl',objective);dumpl(R/'predictions_all.jsonl',allpred)
# Controls and input provenance: stage2 raw observation exact, encoded pixels identical A, same checkpoint/packages.
controls=[]
for cid in G:
 p0,p1,p2=P['baseline'][cid],P['stage1'][cid],P['stage2'][cid]
 ctrl={'clip_id':cid,'same_source_video':p0['video_sha256']==p1['video_sha256'],'same_RGB':p0['media']['sampled_rgb_sha256']==p1['media']['sampled_rgb_sha256'],'same_frame_indices':p0['media']['source_indices']==p1['media']['source_indices'],'same_grid_tokens':all(p0['media'][k]==p1['media'][k] for k in ('video_grid_thw','video_tokens','width','height','source_fps')),'same_encoded_pixel_tensor':p0['input_diagnostics']['pixel_tensor_sha256']==p1['input_diagnostics']['pixel_tensor_sha256'],'stage2_exact_observation':p2['input_observation_raw']==p1['output'],'stage2_observation_hash':p2['input_observation_sha256']==hashlib.sha256(p1['output'].encode()).hexdigest(),'stage2_only_generic_prompt_and_observation':p2['input_text']==(R/'stage2_prompt.txt').read_text()+p1['output'],'stage2_no_pixel_input':p2['text_only_input'] is True and not any('pixel' in k or 'video' in k for k in p2['batch_keys'])}
 assert all(v for k,v in ctrl.items() if k!='clip_id');controls.append(ctrl)
assert results['baseline']['actual_model']==results['stage1']['actual_model']==results['stage2']['actual_model']
assert results['baseline']['packages']==results['stage1']['packages']==results['stage2']['packages']
assert results['baseline']['generation_config_inherited']==results['stage1']['generation_config_inherited']==results['stage2']['generation_config_inherited']
dump(R/'input-controls-and-leakage-audit.json',{'all18_controls_pass':True,'same_checkpoint_quantization_packages':True,'same_inherited_generation_config':True,'baseline_max_new_tokens':1024,'stage1_cap':512,'stage2_cap':512,'cap_design_confound_documented':True,'no_baseline_regeneration':True,'inference_source_reads_no_gold':True,'preflight':j(R/'preflight-audit.json'),'clips':controls})
S['pipeline']={'new_model_calls':36,'runtime_execution_success':36,'nonempty_stage2_commentaries_all18':S['stage2']['nonempty_commentary_all18'],'wrong_stage1_to_correct_stage2':len(accidental),'unknown_stage1_to_correct_stage2':len(unknown_correct),'total_generation_seconds':S['stage1']['runtime_all18']['generation_total_seconds']+S['stage2']['runtime_all18']['generation_total_seconds'],'mean_generation_seconds_per_clip':(S['stage1']['runtime_all18']['generation_total_seconds']+S['stage2']['runtime_all18']['generation_total_seconds'])/18,'interpretation':'No successful commentary in this configuration; empty output cannot establish hallucination reduction or two-stage superiority.'}
dump(R/'comparison_summary.json',S)
# Review-only candidate records, not new gold labels.
hall=[]
for cid in eligible:
 for m in MODES:
  e=E[m][cid];p=validated_parse(P[m][cid]['output']) or {};server=None
  if m=='stage1':
   predserver=WINNER.get(norm(p.get('server_position')));goldserver=WINNER.get(norm(G[cid]['server_position']))
   server={'predicted':predserver,'gold':goldserver,'known_mismatch':bool(predserver and goldserver and predserver!=goldserver)}
  hall.append({'mode':m,'clip_id':cid,'result_conflict_flags':e['reference_contradiction_and_unverified_candidates'],'server_reference_check':server,'reference_commentary':G[cid]['commentary'],'raw_output':P[m][cid]['output'],'human_video_review_status':'미검수','confirmed_absent_from_video':None,'note':'Reference contradiction is different from proving every extra statement absent from video. Empty commentary is not evidence of improved hallucination quality.'})
dumpl(R/'reference_conflict_review_candidates.jsonl',hall)
# Excel export.
sheets=[]
intro=[['항목','설명'],['비교','기존 A Baseline18개 재사용; 새 stage1(영상→관찰)18회 + stage2(관찰만→해설)18회'],['평가','검수 완료11개만 확정 정답 평가. 미검수7개는 추론 결과만'],['입력','전체 균등64프레임/448×256/3584시각토큰, 원본RGB·인덱스·encoded tensor가 기존 A와 동일'],['고정 모델','Qwen3-VL-4B, 고정 revision/NF4·BF16·SDPA/greedy/seed42'],['출력 상한','Baseline1024, stage1 512 + stage2 512. 프롬프트/스키마/단계별 상한이 달라 순수 구조 효과만 분리한 비교는 아님'],['구조 검사','root JSON 문법 완성 / 필요한 스키마 필드 / 비어 있지 않은 해설을 별도로 검사'],['판단불가','명시적 판단불가·누락·파싱 실패를 분리. 정답 점수는 주지 않음'],['타구','종류 집합 일치도는 실제 프레임 정렬 타구 인식 정확도 아님'],['사람 검수','AI가 참조 텍스트와 모순을 분석한 것이며 사람 영상 재검수는 미검수'],['우연한 정답','stage1 알려진 오답→stage2 정답과 stage1 불명→stage2 정답을 분리. 영상 증거가 늘어난 것 아님'],['원문 보존','형식 복구·재생성·빈 해설 채워 넣기 없이 원문 저장'],['영상 링크','Ubuntu 파일 경로. Windows Excel에서는 서버 접근 또는 경로 변환 필요']]
sheets.append({'name':'안내','rows':intro,'widths':[28,118],'row_height':55})
comp=[['항목','Baseline A','1단계 관찰','2단계 해설','범위/주의']]
for k,label in [('winner','득점 정확도'),('finish','종료 정확도')]:comp.append([label,*[f"{S[m][k]['correct']}/11 ({S[m][k]['accuracy']:.1%})" for m in MODES],'전체 검수11 분모; 불명/누락/파싱 실패 정답 처리 안 함'])
comp.extend([['root JSON 완성/11',*[S[m]['root_json_reviewed11'] for m in MODES],'문법만 검사'],['root JSON 완성/18',*[S[m]['json_valid'] for m in MODES],'형식 정상이어도 누락·빈 해설 가능'],['전체 스키마+내용 충족/18',*[S[m]['full_schema_valid_all18'] for m in MODES],'stage2는 필수 필드 누락+빈 해설'],['비어 있지 않은 해설/18',*[S[m]['nonempty_commentary_all18'] for m in MODES],'stage1은 해설 생성 단계 아님'],['타구 종류 F1',*[S[m]['shot_type_set']['micro_f1'] for m in MODES],'종류 집합 proxy'],['득점 명시적 판단불가/11',*[S[m]['outcome_field_states_reviewed11']['point_winner'].get('explicit_unknown',0) for m in MODES],'누락·파싱 실패와 구분'],['득점 필드 누락/11',*[S[m]['outcome_field_states_reviewed11']['point_winner'].get('missing_field',0) for m in MODES],'명시적 기권으로 세지 않음'],['종료 명시적 판단불가/11',*[S[m]['outcome_field_states_reviewed11']['finish_type'].get('explicit_unknown',0) for m in MODES],'필드별 기권률'],['토큰 상한/18',*[S[m]['token_limit'] for m in MODES],'전체18'],['평균 생성 초',*[S[m]['runtime_all18']['generation_mean_seconds'] for m in MODES],'출력 길이·작업이 달라 직접 속도 우열 비교 아님'],['전체 GPU 관측 peak MiB',*[S[m]['runtime_all18']['sampled_device_peak_mib'] for m in MODES],'200ms 관측, 순간 피크 누락 가능']])
sheets.append({'name':'비교요약','rows':comp,'widths':[32,25,25,25,80]})
point=[['clip_id','정답 득점','정답 종료','Baseline 득점','Baseline 종료','1단계 득점','1단계 종료','2단계 득점','2단계 종료','Baseline W/F','1단계 W/F','2단계 W/F','1단계 JSON 원문','2단계 JSON 원문','정답 해설','2단계 해설','2단계 스키마 문제','영상','64입력 프레임']]
for cid,g in G.items():
 if cid not in eligible:continue
 es=[E[m][cid] for m in MODES]
 fmt=lambda e:('O' if e['winner_correct'] else 'X')+'/'+('O' if e['finish_correct'] else 'X')
 point.append([cid,es[0]['gold_point_winner'],es[0]['gold_finish_type'],*[es[0][k] for k in ('predicted_point_winner','predicted_finish_type')],*[E['stage1'][cid]['raw_predicted_'+k] for k in ('point_winner','finish_type')],*[E['stage2'][cid]['raw_predicted_'+k] for k in ('point_winner','finish_type')],*[fmt(e) for e in es],P['stage1'][cid]['output'],P['stage2'][cid]['output'],g['commentary'],E['stage2'][cid]['predicted_commentary'],', '.join(schemas['stage2'][cid]),{'text':'영상','link':Path(g['video_path']).as_uri()},{'text':'입력64프레임','link':Path(manifest[cid]['frame_sheet']).as_uri()}])
sheets.append({'name':'포인트별11','rows':point,'widths':[18,18,22,18,22,22,22,22,22,20,20,20,100,85,85,70,75,20,20],'freeze_cols':1,'row_height':150})
for m in MODES:
 table=[['clip_id','평가 상태','실행 상태','point_winner','finish_type','server_position','observed_shots','last_shot','확인한 랠리 개수','해설','uncertainty','전체 원문','root JSON','전체 스키마+내용 정상','스키마 문제','출력 토큰','EOS','상한','생성 초','peak GPU MiB','Torch peak GiB','1단계 입력 원문(2단계만)']]
 for cid,r in P[m].items():
  p=validated_parse(r.get('output','')) or {};st=r.get('generation_stats',{});mem=r.get('memory',{})
  table.append([cid,'검수 완료/평가 가능' if cid in eligible else '미검수/평가 보류',r['status'],p.get('point_winner'),p.get('finish_type'),p.get('server_position'),json.dumps(p.get('observed_shots'),ensure_ascii=False),json.dumps(p.get('last_shot'),ensure_ascii=False),p.get('confirmed_rally_shot_count'),p.get('commentary'),p.get('uncertainty',p.get('uncertain')),r.get('output'),bool(p),not schemas[m][cid],', '.join(schemas[m][cid]),st.get('generated_tokens'),st.get('ended_with_eos'),st.get('reached_token_limit'),r.get('generation_seconds'),mem.get('sampled_device_peak_mib'),mem.get('peak_allocated_bytes',0)/2**30,r.get('input_observation_raw')])
 sheets.append({'name':m,'rows':table,'widths':[18,26,18,22,22,22,85,60,24,75,70,110,20,26,85,18,18,18,20,24,24,110],'freeze_cols':1,'row_height':140})
unknown=[['조건','필드','알려진 응답','명시적 판단불가','필드 누락','파싱 실패','인식 불가 값','분모']]
for m in MODES:
 for k,c in S[m]['outcome_field_states_reviewed11'].items():unknown.append([m,k,*[c.get(x,0) for x in ('answered','explicit_unknown','missing_field','parse_failed','unrecognized_value')],11])
sheets.append({'name':'판단불가구분11','rows':unknown,'widths':[24,24,20,26,22,22,22,18]})
tr=[['clip_id','1단계 득점','2단계 득점','득점 전이','1단계 종료','2단계 종료','종료 전이','2단계 추가 사실 후보','2단계 비어있지 않은 해설','사람 검수 상태']]
for t in traces:
 w,f=t['transitions']['winner'],t['transitions']['finish'];tr.append([t['clip_id'],w['before'],w['after'],w['kind'],f['before'],f['after'],f['kind'],', '.join(t['source_faithfulness_flags']),t['commentary_nonempty'],'미검수'])
sheets.append({'name':'오류전파11','rows':tr,'widths':[18,22,22,48,22,22,48,80,32,22]})
shots=[['타구 종류','정답 영상 수','Baseline 일치','1단계 일치','2단계 일치','주의']]
for t,v in S['baseline']['per_type_reference_set_counts'].items():shots.append([t,v['reference_clips'],*[S[m]['per_type_reference_set_counts'][t]['matched_clips'] for m in MODES],'종류 집합 일치; 실제 타구 이벤트 정확도 아님'])
sheets.append({'name':'타구종류11','rows':shots,'widths':[22,22,22,22,22,85]})
hr=[['조건','clip_id','정답 해설','모델 원문','결과 필드 모순 후보','서버 정답 대조','사람 검수 상태','영상에 없는 구체적 사실','메모','영상','64프레임']]
for h in hall:
 cid=h['clip_id'];hr.append([h['mode'],cid,h['reference_commentary'],h['raw_output'],', '.join(h['result_conflict_flags']),json.dumps(h['server_reference_check'],ensure_ascii=False),'미검수',None,None,{'text':'영상','link':Path(G[cid]['video_path']).as_uri()},{'text':'입력 프레임','link':Path(manifest[cid]['frame_sheet']).as_uri()}])
sheets.append({'name':'구체적사실검수11','rows':hr,'widths':[22,18,90,110,75,70,22,35,90,20,20],'row_height':150,'editable_cols':[7,8,9],'validations':[{'range':'G2:G34','values':['미검수','검수 중','검수 완료']},{'range':'H2:H34','values':['없음','있음','확인 불가']}]})
inputs=[['clip_id','원본 FPS','영상 초','실제 입력','인덱스','시각(초)','RGB SHA256','1단계 encoded SHA','2단계 텍스트만','2단계 입력관찰 SHA']]
for cid,m in manifest.items():inputs.append([cid,m['source_fps'],m['duration_seconds'],'64×448×256',json.dumps(m['source_indices']),json.dumps(m['sample_times_seconds']),m['sampled_rgb_sha256'],P['stage1'][cid]['input_diagnostics']['pixel_tensor_sha256'],P['stage2'][cid]['text_only_input'],P['stage2'][cid]['input_observation_sha256']])
sheets.append({'name':'입력통제18','rows':inputs,'widths':[18,18,18,26,100,100,80,80,28,80],'row_height':100})
create_workbook(R/'two_stage_evaluation.xlsx',sheets)
with (R/'point_comparison_11.csv').open('x',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([r[:17] for r in point])
with zipfile.ZipFile(R/'two_stage_evaluation.xlsx') as z:
 assert z.testzip() is None
 for name in z.namelist():
  if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
dump(R/'deliverable-validation.json',{'predictions_each':{m:len(P[m]) for m in MODES},'reference_evaluation_eligible11_only':True,'pending7_scored':False,'input_controls_pass':True,'stage2_exact_raw_observation_only':True,'xlsx_zip_valid':True,'all_xml_well_formed':True,'sheet_count':len(sheets),'caption_nonempty_all18':S['stage2']['nonempty_commentary_all18'],'do_not_confuse_execution_with_caption_success':True})
print(json.dumps(S,ensure_ascii=False,indent=2))
