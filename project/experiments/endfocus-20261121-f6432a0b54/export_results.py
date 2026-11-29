"""Reference-only analysis/export after GPU inference. No model imports."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,statistics,sys,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from evaluate_outputs import validated_parse,types
from xlsx_utils import create_workbook
MODES=('A_uniform','B_endfocus')
def jl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def j(p):return json.loads(p.read_text())
def dump(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def dumpl(p,rows):
 with p.open('x',encoding='utf-8') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=Path(j(R/'experiment-plan.json')['previous_experiment'])
G={x['clip_id']:x for x in jl(R/'dataset-snapshot.jsonl')};eligible={cid for cid,g in G.items() if g['commentary_reviewed'] is True};assert len(G)==18 and len(eligible)==11
P={m:{x['clip_id']:x for x in j(R/m/'results.json')['records']} for m in MODES}
E={m:{x['clip_id']:x for x in jl(R/m/'evaluation_objective.jsonl')} for m in MODES}
S={m:j(R/m/'evaluation_summary.json') for m in MODES}
results={m:j(R/m/'results.json') for m in MODES}
M={m:{x['clip_id']:x for x in jl(R/(m+'-manifest.jsonl'))} for m in MODES}
previous={x['clip_id']:x for x in j(old/'baseline/results.json')['records']}
oldE={x['clip_id']:x for x in jl(old/'baseline/evaluation_objective.jsonl')}
assert all(set(E[m])==eligible and len(P[m])==18 for m in MODES)
controls=[];repro=[];changes=[];allpred=[]
for cid in G:
 a,b=P['A_uniform'][cid],P['B_endfocus'][cid];pa=validated_parse(a.get('output','')) or {};pb=validated_parse(b.get('output','')) or {}
 checks={k:a[k]==b[k] for k in ('video_sha256','frames','max_side','prompt_sha256')}
 checks.update({k:a['media'][k]==b['media'][k] for k in ('source_fps','width','height','video_grid_thw','video_tokens')})
 checks.update(same_configuration=results['A_uniform']['config']==results['B_endfocus']['config'],same_generation_config=results['A_uniform']['generation_config_inherited']==results['B_endfocus']['generation_config_inherited'],same_processor_config=results['A_uniform']['processor_config']==results['B_endfocus']['processor_config'],same_packages=results['A_uniform']['packages']==results['B_endfocus']['packages'],same_actual_model=results['A_uniform']['actual_model']==results['B_endfocus']['actual_model'])
 controls.append({'clip_id':cid,'controlled':all(checks.values()),'checks':checks,'RGB_changed':a['media']['sampled_rgb_sha256']!=b['media']['sampled_rgb_sha256'],'encoded_pixel_tensor_changed':a['input_diagnostics']['pixel_tensor_sha256']!=b['input_diagnostics']['pixel_tensor_sha256'],'input_token_ids_changed':a['input_diagnostics']['input_ids_sha256']!=b['input_diagnostics']['input_ids_sha256']})
 repro.append({'clip_id':cid,'A_rgb_matches_previous':a['media']['sampled_rgb_sha256']==previous[cid]['media']['sampled_rgb_sha256'],'A_indices_match_previous':a['media']['source_indices']==previous[cid]['media']['source_indices'],'A_output_exact_match_previous':a['output']==previous[cid]['output'],'A_generated_tokens_match_previous':a['generation_stats']['generated_tokens']==previous[cid]['generation_stats']['generated_tokens']})
 item={'clip_id':cid,'evaluation_status':'eligible_reviewed_gold' if cid in eligible else 'deferred_unreviewed','output_identical':a['output']==b['output'],'A_winner':pa.get('point_winner'),'B_winner':pb.get('point_winner'),'A_finish':pa.get('finish_type'),'B_finish':pb.get('finish_type'),'winner_changed':pa.get('point_winner')!=pb.get('point_winner'),'finish_changed':pa.get('finish_type')!=pb.get('finish_type'),'objective_scores':None}
 if cid in eligible:
  ea,eb=E['A_uniform'][cid],E['B_endfocus'][cid]
  item['objective_scores']={f'{m}_{k}':E[m][cid][k] for m in MODES for k in ('winner_correct','finish_correct')}
  item.update(gold_winner=ea['gold_point_winner'],gold_finish=ea['gold_finish_type'],winner_transition=('correct' if ea['winner_correct'] else 'not_correct')+' -> '+('correct' if eb['winner_correct'] else 'not_correct'),finish_transition=('correct' if ea['finish_correct'] else 'not_correct')+' -> '+('correct' if eb['finish_correct'] else 'not_correct'))
 changes.append(item)
assert all(c['controlled'] and c['RGB_changed'] and c['encoded_pixel_tensor_changed'] and c['input_token_ids_changed'] for c in controls)
assert all(x['A_rgb_matches_previous'] and x['A_indices_match_previous'] for x in repro)
dump(R/'matched-controls.json',{'all_18_controls_pass':True,'all_18_RGB_and_encoded_pixels_changed':True,'prompt_sha256':sha(R/'baseline_prompt.txt'),'baseline_prompt_matches_previous':sha(R/'baseline_prompt.txt')==sha(old/'baseline_prompt.txt'),'gold_not_in_inference_manifest':all(not(set(r)&{'commentary','shot_sequence','point_winner','finish_type','commentary_reviewed','evaluation_eligible'}) for m in MODES for r in M[m].values()),'per_clip':controls})
dump(R/'baseline-reproducibility.json',{'exact_outputs':sum(r['A_output_exact_match_previous'] for r in repro),'total':18,'per_clip':repro})
dumpl(R/'point_comparison.jsonl',changes)
# Full output exports, with strict root parser and explicit deferred flags.
for m in MODES:
 out=[]
 for cid,r in P[m].items():
  record={**r,'validated_output':validated_parse(r.get('output','')),'evaluation_eligible':cid in eligible,'evaluation_status':'eligible_reviewed_gold' if cid in eligible else 'deferred_unreviewed'}
  out.append(record);allpred.append(record)
 dumpl(R/(m+'_predictions.jsonl'),out)
 s=S[m];records=list(P[m].values());ev=list(E[m].values())
 s['json_valid_reviewed11']=sum(e['json_parse_success'] for e in ev)
 s['json_valid_all18']=s['json_valid']
 s['explicit_unknown_winner_reviewed11']=sum(e['json_parse_success'] and e['predicted_point_winner'] is None for e in ev)
 s['parse_failed_reviewed11']=sum(not e['json_parse_success'] for e in ev)
 s['finish_prediction_counts_reviewed11']=dict(Counter(e['predicted_finish_type'] or '확인 불가/파싱 실패' for e in ev))
 s['finish_classification']={t:{'support':sum(e['gold_finish_type']==t for e in ev),'tp':sum(e['gold_finish_type']==t and e['predicted_finish_type']==t for e in ev),'fp':sum(e['gold_finish_type']!=t and e['predicted_finish_type']==t for e in ev),'fn':sum(e['gold_finish_type']==t and e['predicted_finish_type']!=t for e in ev)} for t in ('위너','아웃','네트 실수','더블폴트')}
 for v in s['finish_classification'].values():v['recall']=v['tp']/v['support'] if v['support'] else None;v['precision']=v['tp']/(v['tp']+v['fp']) if v['tp']+v['fp'] else None
 s['per_shot_type']={t:{'gold_clips':sum(t in e['reference_shot_types'] for e in ev),'predicted_clips':sum(t in e['predicted_shot_types'] for e in ev),'matched_clips':sum(t in e['reference_shot_types'] and t in e['predicted_shot_types'] for e in ev)} for t in ('서브','포핸드','백핸드','발리','스매시','슬라이스','로브','드롭샷')}
 s['runtime_all18']={'generation_total_seconds':sum(r['generation_seconds'] for r in records),'generation_mean_seconds':statistics.mean(r['generation_seconds'] for r in records),'preprocess_mean_seconds':statistics.mean(r['preprocess_seconds'] for r in records),'generated_tokens_mean':statistics.mean(r['generation_stats']['generated_tokens'] for r in records),'sampled_device_peak_mib':max(r['memory']['sampled_device_peak_mib'] for r in records),'torch_peak_allocated_gib':max(r['memory']['peak_allocated_bytes'] for r in records)/2**30,'torch_peak_reserved_gib':max(r['memory']['peak_reserved_bytes'] for r in records)/2**30,'elapsed_seconds':results[m]['elapsed_seconds']}
dumpl(R/'predictions_all.jsonl',allpred)
dump(R/'comparison_summary.json',S)
# Human-review candidates: contradictory structured outcome is objective reference conflict,
# extra text not in gold remains unverified, never claimed confirmed absent from video.
hall=[]
for m in MODES:
 for cid,e in E[m].items():
  hall.append({'mode':m,'clip_id':cid,'reference_conflict_flags':e['reference_contradiction_and_unverified_candidates'],'raw_output':P[m][cid]['output'],'reference_commentary':e['reference_commentary'],'human_video_review_status':'미검수','video_absent_information_verdict':None,'notes':'Known result contradiction is reference-based evidence; missing reference mention alone cannot establish hallucination.'})
dumpl(R/'hallucination_review_candidates.jsonl',hall)
# Excel exports and CSV: labels/scores for reviewed clips only.
sheets=[]
intro=[['항목','설명'],['실험','A=전체 균등64; B=앞구간16+마지막4초48. 모두 448×256/64프레임'],['고정 설정','기존 Baseline 프롬프트/고정 모델 리비전/NF4·BF16·SDPA/greedy/seed42/1024토큰 동일'],['평가 범위','검수 완료11개만 정답 평가; 미검수7개는 점수 없음'],['JSON 파싱','첫 루트 JSON 전체가 완전해야 유효. 내부 객체로 복구하지 않음'],['불확실성','확인 불가와 파싱 실패는 정답 점수를 받지 않음; 정확도 분모11에 포함'],['타구 평가','타구 종류 집합 일치도는 프레임 정렬 사건 정확도가 아님'],['환각','정답과의 명시적 모순/추가 미확인 주장을 구분. 인간 영상 검수 상태는 미검수'],['시각 메타데이터','원본 FPS와 실제 프레임 인덱스 유지, 비균등 샘플 시각 전달. 시간 표시는 모델 처리상 2프레임 평균/0.1초 단위'],['추론 시간','generate 구간; 별도 전처리 시간 기록. 출력 길이 차이가 시간에 영향'],['원본 보존','모든 신규 결과는 새 폴더. 기존 파일 해시·mtime 검증 별도'],['링크','영상/프레임 링크는 Ubuntu 파일 경로. Windows Excel에서는 서버 접근 또는 경로 변환 필요']]
sheets.append({'name':'안내','rows':intro,'widths':[25,115]})
comp=[['항목','기존 Baseline','A_uniform','B_endfocus','범위/해석']]
oldsum=j(old/'baseline/evaluation_summary.json')
for key,label in [('winner','득점 정확도'),('finish','종료 정확도')]:comp.append([label,*[f"{s[key]['correct']}/11 ({s[key]['accuracy']:.1%})" for s in (oldsum,S['A_uniform'],S['B_endfocus'])],'검수11; unknown/unparsed에 정답 점수 없음'])
comp.extend([['JSON 정상(11개)',sum(e['json_parse_success'] for e in oldE.values()),*[S[m]['json_valid_reviewed11'] for m in MODES],'검수11'],['JSON 정상(18개)',oldsum['json_valid'],*[S[m]['json_valid'] for m in MODES],'전체18'],['토큰 상한',oldsum['token_limit'],*[S[m]['token_limit'] for m in MODES],'전체18'],['타구 종류 F1',oldsum['shot_type_set']['micro_f1'],*[S[m]['shot_type_set']['micro_f1'] for m in MODES],'종류 집합 proxy, 사건 정확도 아님'],['타구 종류 recall',oldsum['shot_type_set']['micro_recall'],*[S[m]['shot_type_set']['micro_recall'] for m in MODES],'검수11'],['정답 결과와 구조 모순',oldsum['reference_contradiction_clips'],*[S[m]['reference_contradiction_clips'] for m in MODES],'자동 검출; 서술 전체 환각률 아님'],['GPU 전체 관측 peak MiB',None,*[S[m]['runtime_all18']['sampled_device_peak_mib'] for m in MODES],'전체18; 200ms 관측'],['평균 생성 초',None,*[S[m]['runtime_all18']['generation_mean_seconds'] for m in MODES],'전체18; 출력 길이 통제 속도 비교 아님']])
sheets.append({'name':'요약비교','rows':comp,'widths':[30,23,23,23,70]})
point=[['clip_id','정답 득점','정답 종료','A 득점','A 득점 정답','B 득점','B 득점 정답','A 종료','A 종료 정답','B 종료','B 종료 정답','A JSON 정상','B JSON 정상','정답 해설','A 생성 해설','B 생성 해설','영상','A 입력 프레임','B 입력 프레임']]
for cid,g in G.items():
 if cid not in eligible:continue
 a,b=E['A_uniform'][cid],E['B_endfocus'][cid]
 point.append([cid,a['gold_point_winner'],a['gold_finish_type'],a['predicted_point_winner'],a['winner_status'],b['predicted_point_winner'],b['winner_status'],a['predicted_finish_type'],a['finish_status'],b['predicted_finish_type'],b['finish_status'],a['json_parse_success'],b['json_parse_success'],g['commentary'],a['predicted_commentary'],b['predicted_commentary'],{'text':'영상','link':Path(g['video_path']).as_uri()},{'text':'A 프레임','link':Path(M['A_uniform'][cid]['frame_sheet']).as_uri()},{'text':'B 프레임','link':Path(M['B_endfocus'][cid]['frame_sheet']).as_uri()}])
sheets.append({'name':'포인트별11','rows':point,'widths':[16,16,20,16,23,16,23,20,23,20,23,16,16,80,80,80,20,20,20],'freeze_cols':1,'row_height':130})
for m in MODES:
 table=[['clip_id','평가 상태','추론 상태','득점 예측','종료 예측','해설','전체 원문','관찰 타구','결과 근거','불확실성','JSON 정상','출력 토큰','EOS','상한 도달','생성 초','전처리 초','전체 GPU peak MiB','Torch allocated GiB','원본 frame indices','원본 sample times','입력 RGB hash','encoded pixel hash','영상','입력 프레임']]
 for cid,r in P[m].items():
  p=validated_parse(r['output']) or {};st=r['generation_stats']
  table.append([cid,'검수 완료/평가 가능' if cid in eligible else '미검수/평가 보류',r['status'],p.get('point_winner'),p.get('finish_type'),p.get('commentary'),r['output'],json.dumps(p.get('observed_shots'),ensure_ascii=False),p.get('result_evidence'),p.get('uncertain'),bool(p),st['generated_tokens'],st['ended_with_eos'],st['reached_token_limit'],r['generation_seconds'],r['preprocess_seconds'],r['memory']['sampled_device_peak_mib'],r['memory']['peak_allocated_bytes']/2**30,json.dumps(r['media']['source_indices']),json.dumps(r['media']['sample_times_seconds']),r['media']['sampled_rgb_sha256'],r['input_diagnostics']['pixel_tensor_sha256'],{'text':'영상','link':Path(r['video_path']).as_uri()},{'text':'64프레임','link':Path(r['frame_sheet']).as_uri()}])
 sheets.append({'name':m,'rows':table,'widths':[16,24,15,16,20,75,100,65,60,45,16,14,14,14,18,18,24,24,100,100,75,75,20,20],'freeze_cols':1,'row_height':140})
classes=[['조건','정답 종료 종류','정답 수','맞힘','FP','FN','recall','precision']]
for m in MODES:
 for t,v in S[m]['finish_classification'].items():classes.append([m,t,v['support'],v['tp'],v['fp'],v['fn'],v['recall'],v['precision']])
sheets.append({'name':'종료종류별11','rows':classes,'widths':[22,22,16,16,16,16,20,20]})
conf=[['조건','정답 종료','예측 종료','개수']]
for m in MODES:
 for (gt,pr),n in Counter((e['gold_finish_type'],e['predicted_finish_type'] or '확인 불가/파싱 실패') for e in E[m].values()).items():conf.append([m,gt,pr,n])
sheets.append({'name':'종료혼동표11','rows':conf,'widths':[22,22,32,16]})
shots=[['타구 종류','정답 영상 수','A 예측 영상 수','A 종류 일치','B 예측 영상 수','B 종류 일치','주의']]
for t,v in S['A_uniform']['per_shot_type'].items():
 b=S['B_endfocus']['per_shot_type'][t];shots.append([t,v['gold_clips'],v['predicted_clips'],v['matched_clips'],b['predicted_clips'],b['matched_clips'],'종류 단어 집합 일치, 영상 사건 정답 판정 아님'])
sheets.append({'name':'타구종류11','rows':shots,'widths':[20,20,22,22,22,22,80]})
sampling=j(R/'sampling-audit.json');fheader=['clip_id','영상 초','마지막4초 시작','A 끝구간 프레임 수','B 끝구간 프레임 수','A 끝구간 평균 간격','B 끝구간 평균 간격','B 앞구간 최대 간격','B 전체 최대 간격']
fr=[fheader]+[[x[k] for k in ('clip_id','duration_seconds','tail_start_seconds','A_tail_frame_count','B_tail_frame_count','A_tail_mean_gap_seconds','B_tail_mean_gap_seconds','B_prefix_max_gap_seconds','B_global_max_gap_seconds')] for x in sampling]
sheets.append({'name':'샘플링18','rows':fr,'widths':[18,18,24,24,24,28,28,28,28]})
rr=[['clip_id','A RGB 이전 동일','A 프레임 이전 동일','A 출력 이전 완전 동일','A 생성 토큰 이전 동일']]+[[r[k] for k in ('clip_id','A_rgb_matches_previous','A_indices_match_previous','A_output_exact_match_previous','A_generated_tokens_match_previous')] for r in repro]
sheets.append({'name':'재현성18','rows':rr,'widths':[18,26,26,30,30]})
hr=[['조건','clip_id','정답 해설','모델 원문','정답 대비 자동 모순 후보','영상','입력 프레임','사람 검수 상태','영상에 없는 정보','검수 메모']]
for r in hall:
 m,cid=r['mode'],r['clip_id'];hr.append([m,cid,r['reference_commentary'],r['raw_output'],', '.join(r['reference_conflict_flags']),{'text':'영상','link':Path(G[cid]['video_path']).as_uri()},{'text':'입력 프레임','link':Path(M[m][cid]['frame_sheet']).as_uri()},'미검수',None,None])
sheets.append({'name':'환각검수11','rows':hr,'widths':[22,18,80,100,70,22,22,22,28,80],'editable_cols':[8,9,10],'row_height':140,'validations':[{'range':'H2:H23','values':['미검수','검수 중','검수 완료']},{'range':'I2:I23','values':['없음','있음','확인 불가']}]})
create_workbook(R/'endfocus_evaluation.xlsx',sheets)
with (R/'point_comparison_11.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerows([row[:16] for row in point])
with zipfile.ZipFile(R/'endfocus_evaluation.xlsx') as z:
 assert z.testzip() is None
 for name in z.namelist():
  if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
validation={'predictions_per_condition':{m:len(P[m]) for m in MODES},'reviewed11_only':all(set(E[m])==eligible for m in MODES),'deferred7_scores':None,'xlsx_zip_valid':True,'xml_well_formed':True,'sheet_count':len(sheets),'old_baseline_outputs_reproduced':sum(r['A_output_exact_match_previous'] for r in repro),'A_B_controls_passed':True,'encoded_pixels_changed_all18':True}
dump(R/'deliverable-validation.json',validation)
print(json.dumps(S,ensure_ascii=False,indent=2));print(json.dumps(validation,ensure_ascii=False))
