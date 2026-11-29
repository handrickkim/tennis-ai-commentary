from pathlib import Path
from collections import Counter
import csv,hashlib,json,shutil,statistics,sys,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from xlsx_utils import create_workbook
J=lambda p:json.loads(p.read_text());JL=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
plan=J(R/'experiment-plan.json');result=J(R/'G0_existing_greedy/results.json');records=result['records'];assert len(records)==6 and not result['errors']
assert not (R/'G1_repeat_control').exists()
ids={'M03_P04','M04_P03'};assert {r['clip_id'] for r in records}==ids
P={(r['clip_id'],r['stage']):r for r in records};manifest={r['clip_id']:r for r in JL(R/'input-manifest.jsonl')};prompts=J(R/'prompts.json')
ref={g['clip_id']:g for g in J(R/'reference_after_inference.json')['records']};review=J(R/'qualitative_review.json');reviews={(r['clip_id'],r['stage']):r for r in review['reviews']};diag=Path(plan['diagnostic']);controls=[]
(R/'frame_sheets').mkdir()
for cid in sorted(ids):
 a,o,b=[P[cid,s] for s in ('A_direct','B_observation','B_commentary')]
 orig=J(diag/'cpu_encoded_inputs'/(cid+'.json'))
 c={'clip_id':cid,'same64_indices':a['media']['source_indices']==o['media']['source_indices']==manifest[cid]['source_indices'],'same_RGB':a['media']['sampled_rgb_sha256']==o['media']['sampled_rgb_sha256']==manifest[cid]['sampled_rgb_sha256'],'same_encoded_pixels_A_B1_prior':a['input_diagnostics']['encoded_pixel_sha256']==o['input_diagnostics']['encoded_pixel_sha256']==orig['encoded_pixel_sha256'],'same_visual_tokens':a['media']['video_tokens']==o['media']['video_tokens']==3584,'B2_exact_raw_observation':b['input_observation_raw']==o['output'],'B2_only_requested_prompt_plus_observation':b['input_text']==prompts['B_commentary']+'\n\n'+o['output'],'B2_no_video_tensor':b['text_only_input'] is True and not any('pixel' in k or 'video' in k for k in b['batch']),'same_generation_settings_all_stages':a['generation_settings']==o['generation_settings']==b['generation_settings']}
 assert all(v for k,v in c.items() if k!='clip_id');controls.append(c)
 for name in (cid+'.jpg',cid+'_action_candidates.png'):
  source=diag/'frame_sheets'/name
  if source.exists():shutil.copyfile(source,R/'frame_sheets'/name)
for r in records:
 assert r['instruction']==prompts[r['stage']]
 assert r['prefix_trim_verified']
 assert (R/'G0_existing_greedy'/r['stage']/(r['clip_id']+'.txt')).read_text()==r['output']
 if r['stage']!='B_commentary':assert r['input_text']==prompts[r['stage']] and r['input_observation_raw'] is None
 assert r['messages'][0]['role']=='user' and len(r['messages'])==1
summary={'condition':'G0_existing_greedy','selected_clips':sorted(ids),'model_calls':6,'GPU_errors':0,'no_generation_setting_change_executed':True,'no_G1_experiment_executed':True,'no_18clip_run':True,'model':J(R/'G0_existing_greedy/loaded_model.json'),'settings':J(R/'inference-config.json'),'stages':{},'reference_review_method':review['review_method'],'overall_conclusion':'Free text was generated without empty strings on these two clips, but repetition and reference-inconsistent claims remain. Two-stage method did not demonstrate improvement. No broad performance claim.'}
for stage in ('A_direct','B_observation','B_commentary'):
 rows=[r for r in records if r['stage']==stage]
 summary['stages'][stage]={'count':len(rows),'empty':sum(r['natural_language_checks']['empty_response'] for r in rows),'EOS':sum(r['generation_stats']['ended_with_eos'] for r in rows),'token_limit':sum(r['generation_stats']['reached_token_limit'] for r in rows),'repetition_candidate':sum(r['natural_language_checks']['repetition_candidate'] for r in rows),'within2to3sentences':sum(r['natural_language_checks']['sentence_count_within_request'] is True for r in rows) if stage!='B_observation' else None,'nonrepetitive_EOS_short_format_candidate':sum(r['natural_language_checks'].get('completed_nonrepetitive_short_commentary_candidate',False) for r in rows) if stage!='B_observation' else None,'generation_total_seconds':sum(r['generation_seconds'] for r in rows),'generation_mean_seconds':statistics.mean(r['generation_seconds'] for r in rows),'generated_tokens':[r['generation_stats']['generated_tokens'] for r in rows],'peak_GPU_observed_MiB':max(r['memory']['sampled_device_peak_mib'] for r in rows),'peak_torch_allocated_GiB':max(r['memory']['torch_peak_allocated_bytes'] for r in rows)/2**30}
summary['B_pipeline_generation_seconds']=summary['stages']['B_observation']['generation_total_seconds']+summary['stages']['B_commentary']['generation_total_seconds']
dump(R/'comparison_summary.json',summary)
dump(R/'input_and_no_leakage_audit.json',{'all_controls_pass':True,'scope_exactly_two_clips':True,'reference_file_only_read_in_post_run_analysis':True,'GPU_runner_reads_no_reference_or_review_file':True,'prompts_exact_user_wording':True,'B2_text_only_and_exact_B1':True,'per_clip':controls})
with (R/'predictions.jsonl').open('x') as f:
 for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
# Exact raw response collection: never strip, de-duplicate, truncate or repair.
with (R/'RAW_OUTPUTS.txt').open('x',encoding='utf-8') as f:
 for cid in ('M03_P04','M04_P03'):
  for stage in ('A_direct','B_observation','B_commentary'):
   r=P[cid,stage];f.write(f'===== {cid} / {stage} / G0_existing_greedy =====\n');f.write(f"tokens={r['generation_stats']['generated_tokens']}, finish={r['generation_stats']['finish_reason']}\n");f.write('----- BEGIN EXACT OUTPUT -----\n');f.write(r['output']);f.write('\n----- END EXACT OUTPUT -----\n\n')
# Compact workbook, with textual reference comparisons separated from format checks.
sheets=[{'name':'설정및범위','rows':[['항목','내용'],['모델',summary['model']['model']],['리비전',summary['model']['revision']],['GPU/NF4/BF16/SDPA',json.dumps({k:summary['model'][k] for k in ('GPU','nf4_linear_layers','visual_dtype','attention')},ensure_ascii=False)],['영상 입력','동일 전체 균등64프레임/448×256,3584시각토큰'],['생성','greedy,seed42,max_new_tokens256,use_cache=True,repetition_penalty1.0'],['설정 변경','실행한 추가 변경 조건 없음'],['모델 호출','두 영상만 A2회+B관찰2회+B해설2회=6회.18개 실행 없음'],['참조','검수 정답은 추론 후 평가에서만 읽음. B2는 B1 원문만 받음'],['정확성','형식상 문장 생성과 실제 동작 일치 구분. 두 포인트의 탐색 결과만으로 개선 주장 안 함'],['검수','정답 문장·입력 프레임 대비 AI 참고 분석. 사람 영상 재검수는 미검수']],'widths':[30,125],'row_height':60}]
comp=[['단계','개수','빈 응답','EOS','상한 도달','반복 후보','2~3문장','EOS·무반복·2~3문장 후보','총 생성 초','GPU peak MiB']]
for stage,s in summary['stages'].items():comp.append([stage,*[s[k] for k in ('count','empty','EOS','token_limit','repetition_candidate','within2to3sentences','nonrepetitive_EOS_short_format_candidate','generation_total_seconds','peak_GPU_observed_MiB')]])
sheets.append({'name':'형식비교','rows':comp,'widths':[28,16,18,18,20,20,22,40,24,26]})
outputs=[['clip_id','단계','전체 원문','입력 관찰 원문(B2)','출력 토큰','종료','생성 초','반복 후보','문장 수(추정)','GPU peak MiB','정답 해설','샷 정합','정답 대비 부정합','미확인 구체 주장','언어 품질','관찰 충실성','참고 결론','영상','입력64프레임']]
for r in records:
 cid,stage=r['clip_id'],r['stage'];v=reviews[cid,stage];c=r['natural_language_checks'];outputs.append([cid,stage,r['output'],r['input_observation_raw'],r['generation_stats']['generated_tokens'],r['generation_stats']['finish_reason'],r['generation_seconds'],c['repetition_candidate'],c.get('sentence_or_line_count_heuristic'),r['memory']['sampled_device_peak_mib'],ref[cid]['commentary'],v['shot_match'],v['reference_conflict'],'\n'.join(v['unverified_claims']),v['language_quality'],v['source_faithfulness'],v['overall'],{'text':'원본 영상','link':Path(manifest[cid]['video_path']).as_uri()},{'text':'64프레임','link':(R/'frame_sheets'/(cid+'.jpg')).as_uri()}])
sheets.append({'name':'원문및검토6','rows':outputs,'widths':[18,27,110,110,20,22,22,20,24,26,95,95,95,95,95,95,95,24,24],'row_height':180,'freeze_cols':1})
refs=[['clip_id','사람 검수','정답 해설','정답 샷 순서','득점 선수','종료 방식','실제 동작 후보 프레임']]
for cid in ('M03_P04','M04_P03'):
 g=ref[cid];refs.append([cid,g['commentary_reviewed'],g['commentary'],json.dumps(g['shot_sequence'],ensure_ascii=False),g['point_winner'],g['finish_type'],{'text':'원해상도 시트','link':(R/'frame_sheets'/(cid+'_action_candidates.png')).as_uri()}])
sheets.append({'name':'사후참조2','rows':refs,'widths':[18,20,110,120,24,28,30],'row_height':130})
inputs=[['clip_id','원본 FPS','영상 초','프레임 번호','시각','RGB SHA','encoded SHA(A=B1)','B2 관찰 SHA','B2 텍스트만']]
for cid,m in manifest.items():inputs.append([cid,m['source_fps'],m['duration_seconds'],json.dumps(m['source_indices']),json.dumps(m['sample_times_seconds']),m['sampled_rgb_sha256'],P[cid,'A_direct']['input_diagnostics']['encoded_pixel_sha256'],P[cid,'B_commentary']['input_observation_sha256'],True])
sheets.append({'name':'입력통제2','rows':inputs,'widths':[18,20,20,110,110,80,80,80,26],'row_height':110})
create_workbook(R/'natural_language_comparison.xlsx',sheets)
with (R/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([row[:17] for row in outputs])
with zipfile.ZipFile(R/'natural_language_comparison.xlsx') as z:
 assert z.testzip() is None
 for name in z.namelist():
  if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
dump(R/'deliverable-validation.json',{'two_clip_six_call_scope_verified':True,'full_raw_outputs_preserved':True,'exact_B1_to_B2_verified':True,'same_encoded_pixels_both_video_conditions':True,'xlsx_ZIP_valid':True,'XML_well_formed':True,'sheet_count':len(sheets),'generation_settings_unchanged':True,'no_18clip_run':True})
print(json.dumps(summary['stages'],ensure_ascii=False,indent=2))
