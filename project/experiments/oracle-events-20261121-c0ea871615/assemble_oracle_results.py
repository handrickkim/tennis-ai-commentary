_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
from collections import Counter
import csv,hashlib,json,shutil,statistics,sys,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from xlsx_utils import create_workbook
J=lambda p:json.loads(p.read_text());JL=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
results=J(R/'results.json');rows=results['records'];assert len(rows)==6 and not results['errors']
P={(r['clip_id'],r['condition']):r for r in rows};reviews=J(R/'text_event_assessment.json');E={(r['clip_id'],r['condition']):r for r in reviews['reviews']};events={e['clip_id']:e for e in JL(R/'oracle-events.jsonl')};M={m['clip_id']:m for m in JL(R/'input-manifest.jsonl')};conditions=('A_events_text','B_events_video');order=['M03_P04','M04_P02','M04_P03'];plan=J(R/'experiment-plan.json')
assert set(P)=={(cid,c) for cid in order for c in conditions} and set(P)==set(E)
controls=[];(R/'frame_sheets').mkdir()
base=Path((_WS + '/tennis-commentary/experiments/endfocus-20261121-f6432a0b54'))
for cid in order:
 a,b=P[cid,'A_events_text'],P[cid,'B_events_video'];orig=J(base/'A_uniform'/(cid+'.json'))
 control={'clip_id':cid,'same_input_text':a['input_text']==b['input_text'],'same_events':a['provided_events']==b['provided_events']==events[cid],'same_generation':a['generation_settings']==b['generation_settings'],'A_text_only':a['text_only'] and not any('pixel' in k or 'video' in k for k in a['batch']),'B_correct64':not b['text_only'] and len(b['media']['source_indices'])==64 and b['media']['video_tokens']==3584,'B_same_uniform_indices':b['media']['source_indices']==M[cid]['source_indices'],'B_same_encoded_pixels_as_prior_A':b['input_diagnostics']['encoded_pixel_sha256']==orig['input_diagnostics']['pixel_tensor_sha256']}
 assert all(v for k,v in control.items() if k!='clip_id');controls.append(control)
 shutil.copyfile(M[cid]['frame_sheet'],R/'frame_sheets'/(cid+'.jpg'))
for r in rows:
 assert (R/r['condition']/(r['clip_id']+'.txt')).read_text()==r['output']
 assert r['prefix_trim_verified'] and r['experiment_type']=='ORACLE_EVENTS_PROVIDED_NOT_VIDEO_ONLY'
source=Path(J(R/'reviewed_source_metadata.json')['source']);gold={g['clip_id']:g for g in map(json.loads,source.read_text().splitlines())}
assert all(gold[r['clip_id']]['commentary'] not in r['input_text'] for r in rows)
assert all(not any(key in r['input_text'] for key in ['source_text','session_id','commentary_reviewed']) for r in rows)
dump(R/'controls_and_oracle_disclosure.json',{'experiment_type':'ORACLE_EVENTS_PROVIDED_NOT_VIDEO_ONLY','all_controls_pass':True,'reference_commentary_absent_from_input':True,'correct_events_intentionally_supplied':True,'cannot_measure_video_only_recognition':True,'per_clip':controls})
summary={'experiment_type':'ORACLE_EVENTS_PROVIDED_NOT_VIDEO_ONLY','points':3,'GPU_calls':6,'GPU_errors':0,'model':J(R/'loaded_model.json'),'generation':results['generation'],'conditions':{},'assessment_method':reviews['method'],'metric_definitions':reviews['definitions'],'sample_limit':reviews['sample_limit'],'overall':'Oracle events enable nonempty EOS text but not uniformly faithful narration. No evidence of overall benefit from adding video; no video-only performance claim.'}
for cond in conditions:
 rs=[r for r in rows if r['condition']==cond];es=[E[r['clip_id'],cond] for r in rs]
 summary['conditions'][cond]={'points':3,'winner_clear_correct':sum(e['winner_correct'] for e in es),'winner_ambiguous_or_conflicting':sum(e['winner_status']=='ambiguous_or_conflicting_subject' for e in es),'finish_type_term_match':sum(e['finish_type_term_match'] for e in es),'ending_description_faithful':sum(e['ending_description_faithful'] for e in es),'shot_flow_correct_key_or_compressed':sum(e['shot_flow'] in ('correct_key_flow','correct_compressed_with_first_attempt_omitted') for e in es),'empty':sum(r['natural_language_checks']['empty_response'] for r in rs),'EOS':sum(r['generation_stats']['ended_with_eos'] for r in rs),'token_limit':sum(r['generation_stats']['reached_token_limit'] for r in rs),'repetition_candidate':sum(r['natural_language_checks']['repetition_candidate'] for r in rs),'within2to3sentences':sum(r['natural_language_checks']['sentence_count_within_request'] is True for r in rs),'unsupported_or_distorted_claim_clips':sum(bool(e['unsupported_or_distorted_claims']) for e in es),'generation_seconds_total':sum(r['generation_seconds'] for r in rs),'generation_seconds_mean':statistics.mean(r['generation_seconds'] for r in rs),'GPU_observed_peak_MiB':max(r['memory']['sampled_device_peak_mib'] for r in rs),'torch_peak_allocated_GiB':max(r['memory']['torch_peak_allocated_bytes'] for r in rs)/2**30,'tokens':[r['generation_stats']['generated_tokens'] for r in rs]}
dump(R/'comparison_summary.json',summary)
with (R/'evaluated_oracle_outputs.jsonl').open('x') as f:
 for r in rows:f.write(json.dumps({**r,'event_faithfulness_review':E[r['clip_id'],r['condition']]},ensure_ascii=False)+'\n')
with (R/'RAW_OUTPUTS.txt').open('x',encoding='utf-8') as f:
 f.write('ORACLE CONDITION: reviewed ground-truth event sequence,winner,finish provided. NOT video-only performance.\n\n')
 for cid in order:
  for cond in conditions:
   r=P[cid,cond];f.write(f'===== {cid} / {cond} =====\n');f.write(f"tokens={r['generation_stats']['generated_tokens']}, finish={r['generation_stats']['finish_reason']}\n");f.write('----- BEGIN EXACT OUTPUT -----\n');f.write(r['output']);f.write('\n----- END EXACT OUTPUT -----\n\n')
# Workbook separates narrow field agreement from full ending/sequence fidelity.
intro=[['項目','내용'],['실험 구분','Oracle: 정답 이벤트 제공 조건. 완전 자동/영상-only 인식 정확도 아님'],['A','샷 순서·주체·득점 선수·종료 방식 텍스트만'],['B','동일 텍스트+해당 영상의 기존 전체 균등64프레임/448×256'],['금지 입력','정답 해설 문장/source_text/선수 이름/session_id 미제공'],['모델/생성','고정 Qwen3VL4B/NF4double/BF16/SDPA/greedy/seed42/max256/repetition_penalty1'],['평가','검수 완료3개. AI가 원문을 제공 이벤트와 비교, 신규 사람 해설 검수 미수행'],['주의','종료유형 단어 일치와 마지막 사건·주체 정합은 다름. 모순된 득점은 정답 처리하지 않음'],['한계','선정된3개 탐색. 다른영상/포인트 일반화 성능 아님'],['원문','모든 모델 출력은 수정·후처리 없이 저장. 영상 링크는 서버 파일 경로']]
intro[0][0]='항목'
sheets=[{'name':'Oracle조건명시','rows':intro,'widths':[30,125],'row_height':65}]
comp=[['항목','A 이벤트 텍스트','B 이벤트+영상','정의/주의']]
for key,label,note in [('winner_clear_correct','득점 선수 명확 일치','주어 모순은 정답 아님'),('finish_type_term_match','종료 유형 용어 일치','단어가 맞아도 실제 마지막 사건은 틀릴 수 있음'),('ending_description_faithful','마지막 사건 설명 정합','타구/실수 주체·득점 인과 정합'),('empty','빈 응답','실행/형식'),('EOS','EOS 종료','내용 정확성 보장 아님'),('token_limit','토큰 상한',''),('repetition_candidate','반복 후보','자동 ngram+문장 검사'),('within2to3sentences','2~3문장 준수','자동 추정'),('unsupported_or_distorted_claim_clips','추가/왜곡 주장 후보 클립','원문+제공 이벤트 대조; 미제공=실제영상부재 단정 아님')]:comp.append([label,summary['conditions'][conditions[0]][key],summary['conditions'][conditions[1]][key],note])
comp.extend([['총 생성 초',*[summary['conditions'][c]['generation_seconds_total'] for c in conditions],'출력길이 다름'],['관측 GPU peak MiB',*[summary['conditions'][c]['GPU_observed_peak_MiB'] for c in conditions],'200ms 관측']])
sheets.append({'name':'A_B비교','rows':comp,'widths':[34,28,28,90]})
output_table=[['clip_id','조건','실제 생성 원문','득점 판정','득점 해석','득점 근거','종료 유형 언급','유형 용어 일치','마지막 사건 정합','샷 흐름','기술/순서 검토','추가/왜곡 주장 후보','자연스러움 참고','문장수 요청','출력 토큰','EOS/상한','반복 후보','생성 초','GPU peak MiB']]
for r in rows:
 e=E[r['clip_id'],r['condition']];output_table.append([r['clip_id'],r['condition'],r['output'],e['winner_status'],e['winner_claim'],e['winner_evidence'],e['finish_type_claim'],e['finish_type_term_match'],e['ending_description_faithful'],e['shot_flow'],e['key_flow_notes'],'\n'.join(e['unsupported_or_distorted_claims']),e['naturalness'],e['sentence_request'],r['generation_stats']['generated_tokens'],r['generation_stats']['finish_reason'],r['natural_language_checks']['repetition_candidate'],r['generation_seconds'],r['memory']['sampled_device_peak_mib']])
sheets.append({'name':'원문및사실검토6','rows':output_table,'widths':[18,28,115,58,22,80,65,24,24,55,105,105,95,55,20,20,20,20,26],'row_height':180,'freeze_cols':1})
evtable=[['clip_id','모델에 제공한 이벤트 텍스트','샷 순서 원자료(허용 필드만)','득점 선수','종료 방식','입력 해시(A=B)','정답 해설 입력 여부','검수 상태']]
for cid in order:
 a=P[cid,conditions[0]];e=events[cid];evtable.append([cid,a['event_text'],json.dumps(e['shot_sequence'],ensure_ascii=False,indent=2),e['point_winner'],e['finish_type'],a['input_text_sha256'],'미입력','human_reviewed'])
sheets.append({'name':'제공이벤트3','rows':evtable,'widths':[18,110,110,24,28,80,28,28],'row_height':180})
ctrl=[['clip_id','A/B 동일 텍스트','A 텍스트만','B 64프레임','원본 인덱스','RGB SHA256','B encoded SHA256','영상','프레임 시트']]
for cid in order:
 b=P[cid,conditions[1]];ctrl.append([cid,True,True,True,json.dumps(M[cid]['source_indices']),M[cid]['sampled_rgb_sha256'],b['input_diagnostics']['encoded_pixel_sha256'],{'text':'원본 영상','link':Path(M[cid]['video_path']).as_uri()},{'text':'64프레임','link':(R/'frame_sheets'/(cid+'.jpg')).as_uri()}])
sheets.append({'name':'입력통제3','rows':ctrl,'widths':[18,26,24,24,110,80,80,24,24],'row_height':110})
proposal=[['우선순위','실현 가능한 구성','이유/한계'],[1,'검수자/기존 라벨 → 이벤트 입력·수정 → 구조 검증','현재11개 검수완료 포인트부터 시연. 미검수7개는 확정 정답으로 사용하지 않음'],[2,'이벤트 기반 고정 템플릿을 신뢰 가능한 기본 해설/대체 출력으로 구성','선수 위치·첫/마지막 타구·종료 인과를 규칙으로 고정. 대회 단계/점수/속도 추가 금지'],[3,'Qwen A 텍스트 전용은 초안/표현 제안으로 제한','Oracle A도 복잡한11구 순서에서 오류. 결과·주체·종료 비교 검증 및 사람 승인 후 사용'],[4,'검증 불일치·주체 모순·빈값·반복·문장수 위반이면 템플릿으로 복귀','모든 자유형식 표현의 자동 의미 검증을 보장하지 말고 검수 단계 유지'],[5,'영상은 별도 플레이어/프레임 시트로 사람 확인에 사용','현재B가사실충실성을개선했다는근거없음. 시연기본생성경로에서제외'],[6,'Oracle 라벨/입력 이벤트/모델 초안/최종 검수문/원본 로그를 분리 저장','완전 자동 영상 이해 성능으로 발표하지 않음. 이번에는 제품 구현/학습/18개 확장 안 함']]
sheets.append({'name':'최종구성제안','rows':proposal,'widths':[18,100,120],'row_height':110})
create_workbook(R/'oracle_event_comparison.xlsx',sheets)
with (R/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(output_table)
with zipfile.ZipFile(R/'oracle_event_comparison.xlsx') as z:
 assert z.testzip() is None
 for name in z.namelist():
  if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
dump(R/'deliverable-validation.json',{'Oracle_explicitly_labeled':True,'three_points_six_calls':True,'all_raw_preserved':True,'no_reference_commentary_in_prompt':True,'same_text_and_generation_A_B':True,'all_controls_pass':True,'xlsx_valid_ZIP':True,'XML_well_formed':True,'sheets':len(sheets),'factual_review_is_AI_assisted':True})
print(json.dumps(summary['conditions'],ensure_ascii=False,indent=2))
