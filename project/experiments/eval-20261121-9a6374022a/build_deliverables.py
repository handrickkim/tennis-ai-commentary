"""Export matched predictions and reference-only evaluation. No model or GPU imports."""
from pathlib import Path
from collections import Counter
import csv,hashlib,html,json,statistics,zipfile,xml.etree.ElementTree as ET
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate_outputs import validated_parse
from xlsx_utils import create_workbook
R=Path(__file__).resolve().parent
MODES=('baseline','improved')
def readj(p):return json.loads(p.read_text())
def readl(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def writej(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def writel(p,rows):
    with p.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
gold=readl(R/'dataset-snapshot.jsonl');G={g['clip_id']:g for g in gold}
manifest=readl(R/'input-manifest.jsonl');M={g['clip_id']:g for g in manifest}
results={m:readj(R/m/'results.json') for m in MODES}
P={m:{r['clip_id']:r for r in results[m]['records']} for m in MODES}
E={m:{r['clip_id']:r for r in readl(R/m/'evaluation_objective.jsonl')} for m in MODES}
summary={m:readj(R/m/'evaluation_summary.json') for m in MODES}
subjective={m:readj(R/('subjective-'+m+'.json')) for m in MODES}
assert len(gold)==18 and sum(g['commentary_reviewed'] is True for g in gold)==11
assert all(set(subjective[m])==set(E[m]) for m in MODES)
# Check generation/visual controls; prompt text and resulting text-token count intentionally differ.
controls=[]
for cid in G:
    b,i=P['baseline'][cid],P['improved'][cid]
    checks={k:b[k]==i[k] for k in ('video_sha256','frames','max_side')}
    checks.update({k:b['media'][k]==i['media'][k] for k in ('source_indices','source_fps','width','height','sampled_rgb_sha256','sample_times_seconds','video_grid_thw','video_tokens')})
    controls.append({'clip_id':cid,'matched':all(checks.values()),'checks':checks})
assert all(c['matched'] for c in controls)
assert results['baseline']['config']==results['improved']['config']
assert results['baseline']['packages']==results['improved']['packages']
assert results['baseline']['actual_model']==results['improved']['actual_model']
writej(R/'matched-controls.json',{'all_18_matched':True,'same_config':True,'same_packages':True,'same_actual_model':True,'only_intended_change':'Prompt; textual input token count necessarily differs','clips':controls})
prompts={m:(R/(m+'_prompt.txt')).read_text() for m in MODES}
audit={'gold_file_read_by_inference':False,'inference_source_sha256':sha(R/'run_inference.py'),'gold_read_separately_by_evaluator':True,'reference_commentary_not_in_prompts':all(g['commentary'] not in p for g in gold for p in prompts.values()),'clip_ids_not_in_prompts':all(cid not in p for cid in G for p in prompts.values()),'whitelist_manifest_contains_no_gold':all(not(set(r)&{'commentary','shot_sequence','shot_count','point_winner','finish_type','commentary_reviewed','evaluation_eligible'}) for r in manifest),'same_generic_prompt_for_all_18_each_mode':all(all(r['prompt_sha256']==results[m]['prompt_sha256'] for r in P[m].values()) for m in MODES),'note':'Generic class options and tennis observation rules are not per-video gold labels. Model input consists of video pixels/metadata and generic prompt; the media path is not placed in the text prompt.'}
assert all(audit[k] for k in ('reference_commentary_not_in_prompts','clip_ids_not_in_prompts','whitelist_manifest_contains_no_gold','same_generic_prompt_for_all_18_each_mode'))
writej(R/'leakage-audit.json',audit)
all_predictions=[];all_evals=[];subject_rows=[]
extra_manual={('improved','M03_P04'):['관중 환호와 집중 상태: 정답으로 검증되지 않음. 음성 입력 없음; 시각적 근거는 사람이 확인해야 함']}
for m in MODES:
    exports=[]
    for cid,r in P[m].items():
        parsed=validated_parse(r['output']);eligible=G[cid]['commentary_reviewed'] is True
        record={**r,'validated_output':parsed,'strict_root_json_valid':parsed is not None,'evaluation_eligible':eligible,'evaluation_status':'eligible_reviewed_gold' if eligible else 'deferred_unreviewed','parser_note':'validated_output uses first complete root JSON; original parsed_output is diagnostic only and may salvage a nested object from truncated output'}
        exports.append(record);all_predictions.append(record)
    writel(R/(m+'_predictions.jsonl'),exports)
    for cid,e in E[m].items():
        flow,natural,note=subjective[m][cid]
        s={'mode':m,'clip_id':cid,'rally_flow_reference_text_score_0_2':flow,'korean_naturalness_text_score_1_5':natural,'rationale':note,'assessor':'Codex AI-assisted text/reference assessment','human_video_review_status':'미검수','video_grounded_accuracy_verified':False,'extra_unverified_claims':extra_manual.get((m,cid),[])}
        subject_rows.append(s)
        all_evals.append({**e,'ai_assisted_subjective':s,'human_rally_flow_score':None,'human_naturalness_score':None,'human_hallucination_verdict':None})
    rows=[s for s in subject_rows if s['mode']==m]
    summary[m]['ai_assisted_subjective']={'rally_flow_mean_0_2':statistics.mean(s['rally_flow_reference_text_score_0_2'] for s in rows),'naturalness_mean_1_5':statistics.mean(s['korean_naturalness_text_score_1_5'] for s in rows),'human_review_status':'미검수','note':'Subjective AI-assisted text/reference ratings; not verified event-level video accuracy'}
    successful=[r for r in P[m].values() if r['status']=='success']
    summary[m]['runtime_all_18']={'generation_seconds_mean':statistics.mean(r['generation_seconds'] for r in successful),'generation_seconds_total':sum(r['generation_seconds'] for r in successful),'elapsed_seconds':results[m]['elapsed_seconds'],'generated_tokens_mean':statistics.mean(r['generation_stats']['generated_tokens'] for r in successful),'sampled_device_peak_mib':max(r['memory']['sampled_device_peak_mib'] for r in successful),'torch_peak_allocated_gib':max(r['memory']['peak_allocated_bytes'] for r in successful)/2**30,'torch_peak_reserved_gib':max(r['memory']['peak_reserved_bytes'] for r in successful)/2**30}
    summary[m]['predicted_finish_distribution_reviewed']=dict(Counter(e['predicted_finish_type'] or 'unparsed' for e in E[m].values()))
    summary[m]['per_type_reference_set_counts']={t:{'gold_clips':sum(t in e['reference_shot_types'] for e in E[m].values()),'predicted_clips':sum(t in e['predicted_shot_types'] for e in E[m].values()),'matched_clips':sum(t in e['reference_shot_types'] and t in e['predicted_shot_types'] for e in E[m].values())} for t in ('서브','포핸드','백핸드','발리','스매시','슬라이스','로브','드롭샷')}
writel(R/'predictions_all.jsonl',all_predictions)
writel(R/'evaluation_reviewed11.jsonl',all_evals)
writel(R/'subjective_ai_assisted.jsonl',subject_rows)
writej(R/'comparison_summary.json',summary)
# Review-ready CSV: score cells blank, never pre-mark human-reviewed.
review_header=['mode','clip_id','video_path','frame_sheet','reference_commentary','generated_commentary_or_raw','ai_reference_flow_0_2','ai_naturalness_1_5','ai_rationale','human_review_status','human_winner_verdict','human_finish_verdict','human_shots_verdict','human_rally_flow_0_2','human_unsupported_information_verdict','human_naturalness_1_5','human_notes']
review_rows=[]
for s in subject_rows:
    m,cid=s['mode'],s['clip_id'];p=P[m][cid];e=E[m][cid]
    review_rows.append([m,cid,p['video_path'],p['frame_sheet'],e['reference_commentary'],e['predicted_commentary'] or p['output'],s['rally_flow_reference_text_score_0_2'],s['korean_naturalness_text_score_1_5'],s['rationale'],'미검수','','','','','','',''])
with (R/'human_review_11.csv').open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(review_header);w.writerows(review_rows)
# Excel contains all predictions; only reviewed eleven have gold/scores.
notes=[['항목','설명'],['범위','baseline 18 + improved 18; 객관적 정답 평가는 검수 완료 11개만'],['확인 불가','불명·파싱 실패에 정답 점수를 주지 않음. 정확도 분모에는 검수 정답 11개 포함'],['JSON 파싱','첫 루트 JSON이 완전해야 유효. 잘린 응답의 내부 객체를 답으로 사용하지 않음'],['타구 지표','observed_shots의 타구 종류 집합 일치율. 프레임 정렬 타구 인식 정확도가 아님'],['주관적 평가','AI가 정답 문장과 생성 문장을 비교한 참고 점수. 사람이 영상을 검수한 결과 아님'],['추가 주장','정답 미언급은 환각 증거가 아님. 영상으로 추가 확인 필요'],['미검수 7개','추론만 보존, 정답 텍스트 및 정답 기반 점수 비공개/보류'],['통제','동일 64프레임, 실제 448×256, 3584 visual tokens, 동일 고정 revision/NF4/BF16/SDPA, 1024토큰 greedy'],['독립성','같은 baseline 실패를 보고 프롬프트 설계. 탐색 실험이며 독립 최종 평가가 아님'],['사용법','baseline/improved 시트: 전체 응답. objective11: 검수 정답 비교. human_review11: 노란 셀에 사람 검수 기록. 영상/프레임 링크는 서버 경로이므로 서버 접근 또는 경로 변환 필요'],['보존','모든 산출물은 이 새 실험 폴더에 저장. 기존 파일 해시 검증 별도 기록']]
sheets=[{'name':'안내','rows':notes,'widths':[24,110],'row_height':54}]
comp=[['항목','baseline','improved','범위/주의']]
for key,label in [('winner','득점 선수 정확도'),('finish','종료 방식 정확도')]:
    comp.append([label,*[f"{summary[m][key]['correct']}/11 ({summary[m][key]['accuracy']:.1%})" for m in MODES],'검수 완료 11개, 확인 불가/파싱 실패 정답 처리 안 함'])
comp.extend([['타구 종류 micro F1',*[summary[m]['shot_type_set']['micro_f1'] for m in MODES],'11개 종류 집합 일치, 사건 정확도 아님'],['타구 종류 recall',*[summary[m]['shot_type_set']['micro_recall'] for m in MODES],'11개'],['랠리 흐름 AI 참고평균 /2',*[summary[m]['ai_assisted_subjective']['rally_flow_mean_0_2'] for m in MODES],'주관적 정답 문장 비교, 인간 영상 검수 미완료'],['한국어 자연스러움 AI평균 /5',*[summary[m]['ai_assisted_subjective']['naturalness_mean_1_5'] for m in MODES],'주관적 텍스트 평가'],['추론 성공',*[summary[m]['inference_success'] for m in MODES],'각 18개'],['완전 JSON',*[summary[m]['json_valid'] for m in MODES],'각 18개'],['출력 잘림',*[summary[m]['token_limit'] for m in MODES],'각 18개'],['평균 생성 시간(초)',*[summary[m]['runtime_all_18']['generation_seconds_mean'] for m in MODES],'18개, 토큰 수가 달라 동일 길이 속도 비교 아님'],['GPU 전체 관측 피크(MiB)',*[summary[m]['runtime_all_18']['sampled_device_peak_mib'] for m in MODES],'200ms 간격 관측, 순간 피크 누락 가능']])
sheets.append({'name':'비교','rows':comp,'widths':[32,26,26,70]})
for m in MODES:
    table=[['clip_id','평가 상태','추론 상태','득점 예측','종료 예측','해설','전체 응답 원문','관찰 타구','결과 근거','불확실성','완전 JSON','출력 토큰','EOS','상한 도달','생성 초','전체 GPU peak MiB','Torch peak GiB','영상','추출 프레임']]
    for cid,r in P[m].items():
        p=validated_parse(r['output']) or {};st=r['generation_stats']
        table.append([cid,'평가 가능(검수 완료)' if G[cid]['commentary_reviewed'] else '평가 보류(미검수)',r['status'],p.get('point_winner'),p.get('finish_type'),p.get('commentary'),r['output'],json.dumps(p.get('observed_shots'),ensure_ascii=False),p.get('result_evidence'),p.get('uncertain'),bool(p),st['generated_tokens'],st['ended_with_eos'],st['reached_token_limit'],r['generation_seconds'],r['memory'].get('sampled_device_peak_mib'),r['memory']['peak_allocated_bytes']/2**30,{'text':'영상 열기','link':Path(r['video_path']).as_uri()},{'text':'64프레임 보기','link':Path(r['frame_sheet']).as_uri()}])
    sheets.append({'name':m,'rows':table,'widths':[16,25,14,14,16,65,90,55,50,35,14,14,12,14,14,20,20,24,24],'freeze_cols':1,'row_height':130})
obj=[['mode','clip_id','정답 득점','예측 득점','득점 판정','정답 종료','예측 종료','종료 판정','정답 타구 종류','예측 타구 종류','종류 F1','정답 해설','생성 해설','자동 모순/추가 주장 후보','AI 흐름 /2','AI 자연스러움 /5','AI 근거','사람 검수 상태']]
for e in all_evals:
    s=e['ai_assisted_subjective'];obj.append([e['mode'],e['clip_id'],e['gold_point_winner'],e['predicted_point_winner'],e['winner_status'],e['gold_finish_type'],e['predicted_finish_type'],e['finish_status'],', '.join(e['reference_shot_types']),', '.join(e['predicted_shot_types']),e['type_f1'],e['reference_commentary'],e['predicted_commentary'],', '.join(e['reference_contradiction_and_unverified_candidates']),s['rally_flow_reference_text_score_0_2'],s['korean_naturalness_text_score_1_5'],s['rationale'],'미검수'])
sheets.append({'name':'objective11','rows':obj,'widths':[14,16,16,16,25,18,18,25,38,30,16,80,80,55,18,20,80,18],'freeze_cols':2,'row_height':120})
# Add human editable cells and explicit status, without pre-filling any human verdict.
human_sheet_rows=[review_header]
for row in review_rows:
    row=list(row);row[2]={'text':'영상 열기','link':Path(row[2]).as_uri()};row[3]={'text':'추출 프레임','link':Path(row[3]).as_uri()};human_sheet_rows.append(row)
sheets.append({'name':'human_review11','rows':human_sheet_rows,'widths':[14,16,24,24,80,80,18,18,80,20,24,24,24,24,32,26,80],'freeze_cols':2,'row_height':130,'editable_cols':list(range(10,18)),'validations':[{'range':'J2:J23','values':['미검수','검수 중','검수 완료']},*[{'range':c+'2:'+c+'23','values':['정확','부분 정확','부정확','확인 불가']} for c in ('K','L','M')],{'range':'O2:O23','values':['없음','있음','확인 불가']},{'range':'N2:N23','type':'decimal','min':0,'max':2},{'range':'P2:P23','type':'decimal','min':1,'max':5}]})
fr=[['clip_id','영상 초','원본 FPS','원본 크기','입력 크기','프레임 수','샘플 간 최대 초','프레임 번호','시각(초)','RGB SHA256']]
for cid,r in M.items():fr.append([cid,r['duration_seconds'],r['source_fps'],f"{r['source_width']}×{r['source_height']}",f"{r['width']}×{r['height']}",r['frames'],r['max_sample_gap_seconds'],json.dumps(r['source_indices']),json.dumps(r['sample_times_seconds']),r['sampled_rgb_sha256']])
sheets.append({'name':'입력통제18','rows':fr,'widths':[16,18,16,24,24,14,22,100,100,75],'row_height':90})
create_workbook(R/'tennis_commentary_evaluation.xlsx',sheets)
with zipfile.ZipFile(R/'tennis_commentary_evaluation.xlsx') as z:
    assert z.testzip() is None
    for name in z.namelist():
        if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
writej(R/'deliverable-validation.json',{'workbook_valid_zip':True,'all_xml_well_formed':True,'sheets':len(sheets),'predictions':len(all_predictions),'objective_rows_reviewed_only':len(all_evals),'unique_eligible_clips':len({r['clip_id'] for r in all_evals}),'unreviewed_scored':sum(G[r['clip_id']]['commentary_reviewed'] is not True for r in all_evals),'same_inputs_all_18':True,'human_verdicts_initially_blank':True})
print(json.dumps(summary,ensure_ascii=False,indent=2))
