_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,csv,re,hashlib,zipfile,shutil,xml.etree.ElementTree as ET
from collections import Counter
from append_workbook import append_sheets
O=Path(__file__).resolve().parent;R=Path((_WS + '/tennis-commentary/match-points-20261120-xN9aCS/review_package'));X=R/'candidate_review.xlsx'
plan=json.loads((O/'analysis_plan.json').read_text());strict=json.loads((O/'inference/results.json').read_text());natural=json.loads((O/'inference_observations/results.json').read_text());inspection=json.loads((O/'original_excel_inspection.json').read_text())
assert strict['status']=='completed' and natural['status']=='completed' and len(strict['records'])==len(natural['records'])==59
supplement={x['clip_id']:x for x in json.loads((O/'supplementary_visual_notes.json').read_text())}
sb={x['id']:x for x in strict['records']};nb={x['id']:x for x in natural['records']};assert set(sb)==set(nb)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def csvout(p,rows):
 with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def unknown(v):
 s=re.sub(r'[\s.!。,:：]','',str(v)).lower()
 return not s or s in ['판단불가','확인불가','미확인','없음','unknown','null','none','판단불가입니다','확인할수없습니다']
def structured(raw):
 for match in re.finditer(r'\{',raw):
  try:
   obj,_=json.JSONDecoder().raw_decode(raw[match.start():])
   if isinstance(obj,dict):return obj
  except (ValueError,TypeError):pass
 return {}
LABELS=['관찰 동작','가까운 선수','먼쪽 선수','샷 순서','종료 상황과 득점자','불확실 정보','리플레이와 중복','근거 시점']
def prose(raw):
 text=raw.replace('**','');pattern=r'(?m)^\s*(?:[-*]|\d+[.)])?\s*('+ '|'.join(re.escape(x).replace(r'\ ',r'\s*') for x in LABELS)+r')\s*[:：]\s*';matches=list(re.finditer(pattern,text));out={}
 for i,m in enumerate(matches):
  key=next((x for x in LABELS if re.sub(r'\s','',x)==re.sub(r'\s','',m.group(1))),m.group(1));out[key]=text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
 return out

def quality(rec):
 raw=rec['output'];flags=[]
 if rec['generation_stats']['reached_token_limit']:flags.append('토큰 한도 도달/잘림 가능')
 if '\ufffd' in raw:flags.append('문자 깨짐 U+FFFD')
 if re.search('[\u4e00-\u9fff]',raw):flags.append('중국어/한자 혼입 확인 필요')
 words=raw.split();run=1;longest=1
 for a,b in zip(words,words[1:]):run=run+1 if a==b else 1;longest=max(longest,run)
 if longest>=3:flags.append('동일 어절 반복')
 if re.search('공을 차|발로 공|발로 차',raw):flags.append('공 차기 표현: 동작 오인식 의심')
 return flags

def clipped(s,n=600):return s if len(s)<=n else s[:n]+'… (전체 원문 참조)'
rows=[];segment_rows=[];event_rows=[];diagnostics=[];coverage=[];prose_by_id={};strict_useful=0;natural_useful=0
for rec in natural['records']:
 prose_by_id[rec['id']]=prose(rec['output'])
for p in plan:
 cid=p['clip_id'];near=[];far=[];obs=[];shots=[];unc=[];model_shots=[];references=[];time_claims=[];replay_raw=[];flags=[];valid_events=[];last_prose={};cores=[];meaningful_natural=0
 for seg in p['segments']:
  ident=seg['id'];a=sb[ident];b=nb[ident];assert all(b['control_checks'].values());data=structured(a['output']);pr=prose_by_id[ident];last_prose=pr;core=(seg['core_start_frame'],seg['core_end_frame_exclusive']);cores.append(core)
  q1=quality(a);q2=quality(b)
  if not data:q1.append('JSON 구조 파싱 실패')
  if len(pr)<8:q2.append('자연어 항목 형식 누락')
  counts=Counter(v for v in pr.values() if not unknown(v))
  if any(n>=3 for n in counts.values()):q2.append('서로 다른 항목에 같은 문장 반복')
  if re.search('빠르게|빠르|강력|정확하게',b['output']):q2.append('측정 없는 속도/정확성 표현 검수')
  if re.search('공을.{0,12}떨어뜨|공이.{0,12}떨어',b['output']):q2.append('공 낙하/결과 서술의 직접 근거 검수')
  start=seg['start_clip_seconds'];end=seg['end_clip_seconds'];span=f'클립 {start:.3f}–{end:.3f}초';local_limit=(seg['end_frame_exclusive']-seg['start_frame']-1)/p['fps'];nonempty=[]
  for ev in data.get('events',[]) if isinstance(data.get('events',[]),list) else []:
   if not isinstance(ev,dict):continue
   factual=any(not unknown(ev.get(k,'')) for k in ['shot','position','movement'])
   if not factual:continue  # t=0 placeholders with all unknown fields are NOT evidence of a shot.
   t=ev.get('t');time_ok=isinstance(t,(int,float)) and not isinstance(t,bool) and 0<=t<=local_limit+1e-6
   event=dict(clip_id=cid,segment_id=ident,model_time_local_seconds=t,actor=ev.get('actor','판단불가'),shot=ev.get('shot','판단불가'),position=ev.get('position','판단불가'),movement=ev.get('movement','판단불가'),time_valid=time_ok,evidence_status='모델 주장/사람 미검증')
   if time_ok:
    ts=a['media']['segment_local_times_seconds'];k=min(range(len(ts)),key=lambda k:abs(ts[k]-t));event.update(nearest_sample_index=k,clip_seconds=a['media']['clip_times_seconds'][k],original_source_pts=a['media']['original_source_pts_seconds'][k],frame_png=str(Path(a['input_frame_directory'])/f'{k:03d}.png'),timestamp_note='모델 근사 시각의 가장 가까운 입력 표본; 타구 접촉 검증 시각 아님');valid_events.append(event)
   else:event.update(nearest_sample_index=None,clip_seconds=None,original_source_pts=None,frame_png='',timestamp_note='근거 시점 판단불가');q1.append('모델 사건 시각 누락/범위 오류')
   event_rows.append(event);nonempty.append(event)
  is_useful=bool(nonempty) or any(not unknown(data.get(k,'')) for k in ['near_player','far_player','ending','result_evidence']);strict_useful+=is_useful
  if not is_useful:q1.append('구조화 출력의 관찰 내용 전항목 판단불가')
  if not unknown(data.get('scorer','판단불가')):q1.append('모델 득점자 주장: 독립 영상 검증 전 불수용')
  meaningful=any(not unknown(pr.get(k,'')) for k in ['관찰 동작','가까운 선수','먼쪽 선수']);natural_useful+=meaningful;meaningful_natural+=bool(meaningful and not b['generation_stats']['reached_token_limit'] and not any('같은 문장 반복' in q for q in q2))
  if not meaningful:q2.append('자연어 관찰 설명 부족')
  time_text=pr.get('근거 시점','')
  nums=[float(v) for v in re.findall(r'(?<![A-Za-z])\d+(?:\.\d+)?',time_text)]
  if nums and any(t>(seg['end_frame_exclusive']-seg['start_frame']-1)/p['fps']+0.1 for t in nums):q2.append('모델 시각 기준 혼용/범위 복사 의심; 사건 시각으로 미채택')
  if nums and any(abs(t-start)<0.05 or abs(t-end)<0.05 for t in nums):q2.append('입력 범위에 가까운 시각; 개별 샷 근거로 미채택')
  if b['generation_stats']['reached_token_limit'] or any('같은 문장 반복' in q for q in q2):
   pr={k:('판단불가 (생성 잘림/반복으로 설명 미채택; 원문 시트 참조)' if k!='근거 시점' else v) for k,v in pr.items()}
  if '관찰 동작' not in pr and ('가까운 선수' in pr or '먼쪽 선수' in pr):pr['관찰 동작']='가까운 선수: '+pr.get('가까운 선수','판단불가')+' / 먼쪽 선수: '+pr.get('먼쪽 선수','판단불가')
  for dest,key in [(near,'가까운 선수'),(far,'먼쪽 선수'),(obs,'관찰 동작'),(model_shots,'샷 순서'),(unc,'불확실 정보'),(replay_raw,'리플레이와 중복')]:
   value=pr.get(key,'판단불가');dest.append(f'[{span}] {value}')
  time_claims.append(f'[{ident}] {pr.get("근거 시점","판단불가")}')
  frame_map=Path(a['input_frame_directory'])/'frame_map.json';sheet=Path(a['input_frame_directory'])/'input_sheet.jpg';source_a=a['media']['original_source_pts_seconds'][0];source_b=a['media']['original_source_pts_seconds'][-1]
  references.append(f'{ident}: {span}; 원본 표본 {source_a:.3f}–{source_b:.3f}초; 입력 f00–f63. 개별 샷 확정 시각 아님')
  flags.extend(f'{ident}: {v}' for v in q1+q2)
  segment_rows.append(dict(clip_id=cid,구간ID=ident,클립시작초=start,클립종료초=end,핵심시작초=core[0]/p['fps'],핵심종료초=core[1]/p['fps'],입력프레임수=64,입력크기=f'{a["media"]["width"]}x{a["media"]["height"]}',최대샘플간격초=max(y-x for x,y in zip(a['media']['clip_times_seconds'],a['media']['clip_times_seconds'][1:])),원본첫표본초=source_a,원본마지막표본초=source_b,AI입력프레임_링크=sheet.relative_to(O).as_posix(),모델원문_링크=(O/'inference_observations'/f'{ident}.txt').relative_to(O).as_posix(),구조화모델원문=a['output'],추가관찰모델원문=b['output'],형식및품질주의='; '.join(q1+q2),구조화종료사유=a['generation_stats']['finish_reason'],추가관찰종료사유=b['generation_stats']['finish_reason'],상태='AI 초안/검수 필요',split='미지정'))
  diagnostics.append(dict(id=ident,strict_json_parsed=bool(data),strict_has_observation=is_useful,natural_fields=list(pr),natural_has_observation=meaningful,strict_flags=q1,natural_flags=q2,same_input=all(b['control_checks'].values())))
 assert cores[0][0]==0 and cores[-1][1]==p['total_frames'] and all(a[1]==b[0] for a,b in zip(cores,cores[1:]))
 coverage.append(dict(clip_id=cid,frames=p['total_frames'],segments=len(cores),core_ranges=cores,complete_temporal_coverage=True))
 for ev in sorted(valid_events,key=lambda x:x['clip_seconds']):
  if not unknown(ev['shot']):shots.append(f'약 {ev["clip_seconds"]:.3f}초 {ev["actor"]}: {ev["shot"]} 후보 ({ev["segment_id"]}, 미검증)')
 shot_summary='\n'.join(shots) if shots else '판단불가: 구조화 모델이 근거 있는 세부 샷 순서를 제시하지 못함. 자연어 모델 후보는 별도 열 참조.'
 last_end=last_prose.get('종료 상황과 득점자','판단불가');warning='샷 종류·순서와 공 방향, 근접/먼쪽 역할·코트 선 위치, 최종 공 결과·득점자, 리플레이, 내용 중복을 원본 속도로 대조. 구간 겹침을 타구 수로 중복 계수하지 말 것.'
 if any('토큰 한도' in f for f in flags):warning='최우선: 잘린 구조화 출력 구간 재검수. '+warning
 if any('공 차기' in f for f in flags):warning='최우선: 공 차기 표현의 동작 오인식 의심. '+warning
 first=sb[p['segments'][0]['id']];meta=(O/'inference'/'input_frames'/cid/first['id']/'input_sheet.jpg').relative_to(O).as_posix()
 row=dict(clip_id=cid,원본영상=Path(p['source']).name,상태='AI 분석 초안 / 검수 필요',split='미지정',구간수=len(p['segments']),입력프레임수=64*len(p['segments']),AI_관찰동작_미검증='\n'.join(obs),AI_샷순서=shot_summary,추가관찰_모델샷후보_미확정='\n'.join(model_shots),AI_가까운선수위치이동_미검증='\n'.join(near),AI_먼쪽선수위치이동_미검증='\n'.join(far),AI_종료상황_모델초안='판단불가. 미검증 모델 원문: '+last_end,AI_포인트결과='판단불가: 최종 공 결과를 독립 검증하지 않음',AI_득점자='판단불가',AI_득점검증상태='점수판 숫자만으로 추정하지 않음. 영상 최종 결과와 점수 변화의 별도 대조 미완료',AI_불확실정보='\n'.join(unc)+'\n샘플 사이 모든 접촉/바운드와 전체 샷 순서 완전성은 판단불가. 모델의 판단불가는 동작 부재를 뜻하지 않음.',AI_원본리플레이판단='판단불가: 장면이 코트라는 이유로 원본 경기 진행 확정 안 함',모델_리플레이중복원문='\n'.join(replay_raw),AI_동일포인트중복가능성='판단불가: 영상별 전체 포인트 동일성 비교는 미완료. 바이트 중복/동일 원본 시간 중첩 0개는 내용 중복 부재 증명이 아님',AI_사용권고='세부 샷·득점 정답으로 직접 사용 보류. 사람이 영상과 대조한 후 관찰 동작 설명용으로 사용 검토' if meaningful_natural else '분석 설명 부족: 사람 원본 재검수 우선. 정답으로 사용 보류',AI_근거시점='\n'.join(references),모델_근거시점원문='\n'.join(time_claims),AI입력프레임_링크=meta,AI_품질주의='\n'.join(flags),사람이_수정확인할항목=warning,보조AI_부분시각점검=supplement[cid]['note'],보조AI_작성주체=supplement[cid]['author'],보조AI_한계=supplement[cid]['scope'],사람검수완료='아니오')
 rows.append(row)
assert len(rows)==18
csvout(O/'match_review_AI_draft.csv',rows);csvout(O/'segment_analysis.csv',segment_rows)
if event_rows:csvout(O/'model_event_claims.csv',event_rows)
(O/'analysis_diagnostics.json').write_text(json.dumps(dict(structured_observational_segments=strict_useful,natural_observational_segments=natural_useful,segments=diagnostics,coverage=coverage,events=event_rows),ensure_ascii=False,indent=2))
validation=append_sheets(X,O/'match_review_AI_draft.xlsx',[('AI 분석 초안',rows),('AI 구간별 원문',segment_rows)])
assert sha(X)==inspection['sha256'];validation.update(original_xlsx_sha256=inspection['sha256'],original_file_unchanged=True,original_human_values=inspection['human_values'],human_values_not_overwritten=True,old_split_cells_unchanged=True,new_split_all_unassigned=all(r['split']=='미지정' for r in rows))
(O/'excel_preservation_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2))
# Verify protected material and SHA-256 of all 18 original candidate MP4s.
protected=json.loads((O/'protected_before.json').read_text());changes=[];count=0
for root,old in protected.items():
 now={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in Path(root).rglob('*') if p.is_file()};count+=len(old)
 for p in old.keys()|now.keys():
  if old.get(p)!=now.get(p):changes.append(dict(path=p,before=old.get(p),after=now.get(p)))
assert not changes
hash_checks=[dict(clip_id=p['clip_id'],path=p['path'],sha256_matches=sha(p['path'])==p['sha256']) for p in plan];assert all(x['sha256_matches'] for x in hash_checks)
(O/'preservation_validation.json').write_text(json.dumps(dict(protected_roots=list(protected),protected_entries=count,metadata_changes=changes,original_clip_hash_checks=hash_checks,excel_preservation=validation),ensure_ascii=False,indent=2))
maxalloc=max(r['memory']['peak_allocated_bytes'] for result in [strict,natural] for r in result['records'])/2**20;maxreserved=max(r['memory']['peak_reserved_bytes'] for result in [strict,natural] for r in result['records'])/2**20
summary=dict(clips=18,segments_per_pass=59,frames_per_segment=64,frame_inputs_per_pass=3776,inference_passes=2,inference_calls=118,errors=len(strict['errors'])+len(natural['errors']),same_input_hash_verified_segments=59,all_clips_full_temporal_core_coverage=True,strict_observational_segments=strict_useful,natural_observational_segments=natural_useful,strict_token_limit=[r['id'] for r in strict['records'] if r['generation_stats']['reached_token_limit']],natural_token_limit=[r['id'] for r in natural['records'] if r['generation_stats']['reached_token_limit']],natural_unusable_segments=sum(bool(d['natural_flags'] and any('토큰 한도' in f or '같은 문장 반복' in f for f in d['natural_flags'])) for d in diagnostics),strict_json_parse_failures=sum(not d['strict_json_parsed'] for d in diagnostics),natural_format_missing=sum('자연어 항목 형식 누락' in d['natural_flags'] for d in diagnostics),scorers_confirmed=0,human_approved=0,status='AI 분석 초안 / 검수 필요',split=None,peak_torch_allocated_MiB=maxalloc,peak_torch_reserved_MiB=maxreserved,original_excel_unchanged=True,original_worksheets_and_links_preserved=True,protected_changes=0,new_training=False,new_downloads=False,new_packages=False)
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
report=f'''# 테니스 경기 포인트 18개 AI 분석 초안

작성일: 2026-11-20 (Asia/Seoul). 제출 기한: 2026-11-28 19:00 KST.
입력: {R}
결과: {O}

## 완료 범위와 결론

Qwen3-VL-4B-Instruct로 **18개 MP4 모두 실제 영상 프레임을 입력**해 분석했습니다. 최대 약 6.4초의 시간 순서 구간 **59개**, 구간당 64프레임입니다. 12프레임 대표 이미지를 추론 입력으로 사용하지 않았습니다. 긴 영상도 64장 전체 요약으로 끝내지 않고 구간별로 나눴습니다. 원본명/이전 관찰 메모는 모델에 주지 않았으며 입력 부분의 시간 범위와 전체 길이만 알려줬습니다.

첫 구조화 분석은 관찰 내용에 판단불가가 대부분이었습니다. 이를 영상에 샷/이동이 없다는 사실로 취급하지 않았습니다. 실제 보이는 동작 설명을 먼저 요청하는 자연어 보조 분석을 **같은 59개 입력**에 추가했습니다. 두 방식의 원문을 모두 보존했고 RGB 해시/프레임 인덱스/시각 일치를 59/59개 확인했습니다. 의미 있는 관찰 항목을 낸 구간은 구조화 {strict_useful}/59개, 자연어 {natural_useful}/59개입니다. 이 수는 비어 있지 않은 모델 설명 수이며 사실 정확도나 샷 탐지 성공률이 아닙니다.

최종 상태는 **18개 모두 AI 분석 초안 / 검수 필요**, split 미지정, 사람 승인 0개입니다. 득점자·포인트 결과는 **판단불가**로 유지했습니다. 모델이 점수/결과를 언급해도 최종 공 결과와 별도로 대조하지 못한 주장은 확정하지 않았습니다. 이름이나 점수판 숫자만으로 득점자를 정하지 않았습니다. 리플레이/내용 중복도 최종 판단불가이며 원본 경기 장면이라고 자동 승인하지 않았습니다.

## 파일과 사람 검수 보존

- match_review_AI_draft.xlsx: 기존 6개 시트를 그대로 보존하고 `AI 분석 초안` 18행, `AI 구간별 원문` 59행을 추가했습니다.
- match_review_AI_draft.csv: 후보 ID로 연결되는 AI 초안 18행입니다. 모든 후보의 시간 순서별 관찰 동작·샷 후보·가까운/먼쪽 위치·종료 원문·불확실 정보·리플레이/중복·사용 권고·근거 입력 시점과 검수 필요 사항을 포함합니다.
- segment_analysis.csv: 구간별 두 모델 원문/품질 표식/입력 프레임 링크입니다.
- inference/ 및 inference_observations/: 프롬프트·원문 TXT/JSON·토큰 종료 사유·패키지 버전·VRAM 로그를 보존했습니다. inference/input_frames/에는 모델에 실제 투입한 PNG 64장씩과 64프레임 모음·정확한 인덱스/원본 PTS 매핑을 저장했습니다.

기존 워크시트/스타일/하이퍼링크 등의 ZIP 내부 원본 파트는 바이트 단위로 그대로 보존했습니다. 변경한 기존 메타데이터 파트는 새 시트 등록에 필요한 workbook.xml, workbook.xml.rels, Content_Types뿐입니다. 사람 검수 셀과 기존 split/동영상·이미지 링크는 변경하지 않았습니다. 원본 Excel SHA-256도 그대로입니다. Excel의 기존 비어 있지 않은 사람 열 18개 값은 `미결정` 기본값이며, 이 값도 보존했습니다. 근거: excel_preservation_validation.json.

새 Excel의 상대 링크를 유지하려고 새 폴더에 clips/와 frames/ 사본을 만들었습니다. Windows에서 새 Excel만 따로 옮기면 상대 링크 파일이 없어질 수 있으므로 이 폴더 구조를 함께 옮겨야 합니다. 제공 ZIP을 전부 풀면 기존 영상/이미지 및 AI 입력 모음 링크를 사용할 수 있습니다. 실제 Office/Windows에서 실행한 것은 아니며 ZIP/XML/상대 링크 대상은 서버에서 검사했습니다.

## 추론 조건과 시간 근거

모델: {strict['model']}, revision {strict['revision']}. 기존 tennis-vlm-env, 로컬 캐시, NF4 이중 양자화, vision BF16, SDPA, seed 42, greedy를 재사용했습니다. 기존 forehand_vlm.py의 encode_video/generate를 수정 없이 호출했고 입력 표본 추출만 실행 프로세스에서 해당 구간으로 제한했습니다. 모델 기본 2B 로더나 LoRA를 호출하지 않았습니다.

각 클립을 약 6초 이하의 핵심 구간으로 균등 분할하고 인접 입력은 15프레임/0.5초 겹쳤습니다. 실제 최장 입력은 {max(s['end_clip_seconds']-s['start_clip_seconds'] for p in plan for s in p['segments']):.3f}초입니다. 모든 핵심 구간이 클립 처음~끝을 연속으로 덮는지 검사했습니다. 겹침은 문맥 보조이며 중복 타구로 계수하면 안 됩니다. 64장/구간, 실제 448×256, video token 3,584를 유지했습니다. 한 방식당 프레임 입력 3,776장(겹침 포함), 두 방식이 같은 표본을 재사용했으므로 서로 다른 7,552프레임을 본 것은 아닙니다.

구조화 출력 상한 1,024토큰, 자연어 상한 768토큰입니다. 총 118회 실행, 환경/추론 예외 {summary['errors']}건입니다. 구조화 토큰 한도 도달 {len(summary['strict_token_limit'])}개({', '.join(summary['strict_token_limit']) or '없음'}), 자연어 한도 도달 {len(summary['natural_token_limit'])}개입니다. JSON 파싱 불가 {summary['strict_json_parse_failures']}개, 자연어 필수 제목 일부 누락 {summary['natural_format_missing']}개를 별도 표시했습니다. 실행 완료는 내용 정확성의 보장이 아닙니다. 최대 Torch allocated {maxalloc:.1f}MiB, reserved {maxreserved:.1f}MiB입니다. GPU 메모리 한도로 입력을 몰래 축소하거나 실패 구간을 메타데이터로 채우지 않았습니다.

모델이 제시한 근사 사건 시각은 해당 구간 기준이며, 유효한 시각만 가장 가까운 실제 입력 프레임/클립 시각/원본 PTS와 연결합니다. `t=0`인데 샷·위치·이동이 모두 판단불가인 템플릿 복사 항목은 타구 근거로 채택하지 않았습니다. 입력 구간 범위는 실제로 본 프레임의 시간 근거이지 그 안의 특정 샷이 일어났다는 증명이 아닙니다. 모델 시각 자체가 판단불가이면 정밀 접촉 시각을 새로 만들어 넣지 않았습니다. 자연어 출력은 구간 내부 시각과 전체 클립 시각을 혼용하거나 입력 범위 전체를 복사하는 사례가 있어, 모델의 시각 문자열을 개별 샷 시점으로 채택하지 않았습니다.

## 영상별 요약

아래 내용은 모델 초안의 요약이며 검증된 경기 정답이 아닙니다. 전체 시계열 원문은 CSV/Excel의 구간별 원문에 있습니다.

'''
for row in rows:
 cid=row['clip_id'];observed=clipped(row['AI_관찰동작_미검증'],600);near=clipped(row['AI_가까운선수위치이동_미검증'],350);far=clipped(row['AI_먼쪽선수위치이동_미검증'],350)
 report+=f'### {cid} — {row["원본영상"]}\n\n입력 {row["구간수"]}구간/{row["입력프레임수"]}장. 상태: 검수 필요.\n\n- 보조 AI 표본 시각 점검(Qwen 원문 아님): {row["보조AI_부분시각점검"]}\n- Qwen 관찰 초안: {observed}\n- 샷 순서: {clipped(row["AI_샷순서"],400)}\n- 가까운 선수: {near}\n- 먼쪽 선수: {far}\n- 종료 초안: {clipped(row["AI_종료상황_모델초안"],400)}\n- 득점자/포인트 결과/원본·리플레이/내용 중복: 판단불가.\n- 사람 수정 항목: {row["사람이_수정확인할항목"]}\n\n'
report+='''## 보조 시각 점검의 출처\n\nQwen 출력에 반복/잘림과 과도한 판단불가가 있어, 이 대화의 AI가 실제 입력 PNG 중 초반/끝 8장씩을 별도로 시각 점검했습니다. 보조AI_부분시각점검 열은 그 부분 관찰이며 Qwen3-VL-4B가 산출한 사실로 돌려 쓰지 않았습니다. 서브 형태·후방/전방 이동 등 보이는 일부 표본만 기록했고 전체 샷 순서/승자/리플레이 확정에 사용하지 않았습니다. 사람 검수도 아닙니다. supplementary_visual_notes.json과 crosscheck/의 정확한 표본 인덱스/클립시각/원본 PTS를 보존했습니다.\n\n## 사람이 수정·확인해야 할 사항

1. 실제 영상에서 관찰 가능한 샷 종류와 부분 순서를 확인하세요. 라켓 스윙을 봤다는 설명과 포핸드/백핸드/슬라이스/발리의 확정은 다릅니다. 현재 구조화 샷 목록이 판단불가이면 자연어 후보만으로 정답을 채우지 마세요.
2. 화면 가까운/먼쪽 인물과 코트 선을 대조해 위치·이동을 확인하세요. 모델의 네트/베이스라인 표현과 시점 전환 전후 인물 연결은 오류가 있을 수 있습니다.
3. 마지막 공의 이동·접촉·바운드와 플레이 종료를 먼저 확인한 뒤 점수 변화는 별도로 검증하세요. 득점자·승자·인아웃·정확한 방향은 모르면 판단불가로 유지하세요.
4. 재방송 표식·반복 동작·속도 변화, 후보 간 실제 동작을 비교해 리플레이/동일 포인트를 확인하세요. 이번 단일 후보 구간 추론과 바이트/시간 검사는 완전한 내용 중복 비교가 아닙니다.
5. 타구 시각을 모델이 만들었거나 구간 겹침에서 같은 동작을 반복 서술한 것은 아닌지 확인하세요. 잘림·중국어 혼입·공 차기 표현 등 품질 표식이 있는 구간을 우선 검수하세요.

샘플링 해상도에서 공과 먼 선수의 라켓/손이 작고, 프레임 사이 모든 접촉을 추적하지 않았습니다. 모델이 자세한 해설을 썼어도 사람이 검증하기 전에는 정답이 아닙니다. 이 초안은 사람 검수 보조로 제공하며 자동 학습 데이터로 사용하지 않았습니다.

## 보존 및 미실행 작업

원본 Excel과 후보 MP4 18개 해시는 전후 일치했습니다. 기존 후보/원본 영상·프로젝트·학습 데이터·이전 실험 결과의 파일 목록/크기/수정시각에도 변경이 없습니다. preservation_validation.json을 참고하세요. 모든 신규 결과는 새 폴더에만 저장했습니다. 새 패키지 설치, 영상/모델 다운로드, 원본 또는 기존 검수표 수정, 데이터 분할, LoRA 학습은 진행하지 않았습니다.
'''
(O/'analysis_report.md').write_text(report)
(O/'README.md').write_text('''# AI 분석 초안 검수

ZIP 전체를 풀고 match_review_AI_draft.xlsx를 여세요. 기존 6개 시트는 보존됐고 AI 분석 초안/AI 구간별 원문이 추가됐습니다. clips/, frames/, inference/input_frames/의 상대 폴더 구조를 유지하면 영상/대표 이미지/실제 모델 입력 모음 링크를 사용할 수 있습니다.

모든 AI 결과는 검수 필요입니다. 샷·득점자·리플레이/중복이 판단불가이면 사람이 원본을 확인하기 전까지 확정하지 마세요. 기존 사람 검수 열은 덮어쓰지 않았습니다. 검수 결과를 새 Excel 파일로 저장하세요. split은 미지정이며 학습에 사용하지 않았습니다.

서버에는 실제 입력 PNG 64장씩도 보관했습니다. ZIP에는 실제 입력 64장 모음(input_sheet.jpg)과 frame_map.json을 포함하고 개별 PNG는 용량 때문에 제외했습니다. 시각 근거는 모델 사건 확인 시각이 아니라 실제 입력 표본 시각과 구별해서 읽어야 합니다.

추론 조건, 실패/잘림·판단불가 및 보존 검증은 analysis_report.md와 summary.json에 있습니다. 실제 Windows/Office 실행은 별도 확인이 필요합니다.
''')
# Optional portable delivery: required outputs and unchanged media links, frame sheets/maps, raw model outputs.
zip_path=O/'match_review_AI_draft_bundle.zip'
with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(O.rglob('*')):
  if not p.is_file() or p==zip_path:continue
  rel=p.relative_to(O)
  if p.suffix=='.png' or 'runtime_cache' in rel.parts:continue
  if rel.parts[0] in ['clips','frames','inference','inference_observations','crosscheck'] or p.name in ['match_review_AI_draft.xlsx','match_review_AI_draft.csv','analysis_report.md','README.md','segment_analysis.csv','model_event_claims.csv','analysis_plan.json','analysis_diagnostics.json','excel_preservation_validation.json','preservation_validation.json','summary.json','supplementary_visual_notes.json']:
   z.write(p,'match_review_AI_draft/'+rel.as_posix())
with zipfile.ZipFile(zip_path) as z:
 assert z.testzip() is None;assert sum(n.endswith('.mp4') for n in z.namelist())==18;assert sum(n.endswith('input_sheet.jpg') for n in z.namelist())==59
(O/'delivery.json').write_text(json.dumps(dict(zip_path=str(zip_path),zip_bytes=zip_path.stat().st_size,zip_MiB=zip_path.stat().st_size/2**20,zip_sha256=sha(zip_path),excel=str(O/'match_review_AI_draft.xlsx'),csv=str(O/'match_review_AI_draft.csv'),report=str(O/'analysis_report.md'),summary=summary),ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2));print('BUNDLE',zip_path,zip_path.stat().st_size)
