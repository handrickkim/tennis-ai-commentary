"""Exercise only ephemeral synthetic footage, never existing tennis source videos."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import tempfile,json,csv,ast
import numpy as np
import cv2
import workflow as w
from pathlib import PureWindowsPath
O=Path(__file__).resolve().parent;checks={};(O/'runs').mkdir(exist_ok=True)
def expect_fail(name,fn):
 try:fn()
 except ValueError as e:checks[name]=dict(passed=True,error=str(e));return
 raise AssertionError(name+' was not rejected')
def replace_csv(p,fields,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  q=csv.DictWriter(f,fieldnames=fields);q.writeheader();q.writerows(rows)
with tempfile.TemporaryDirectory(prefix='synthetic-selfcheck-',dir=O/'runs') as temp:
 temp=Path(temp);source=temp/'synthetic.mp4';v=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),30,(320,180));assert v.isOpened()
 for i in range(120):
  frame=np.zeros((180,320,3),dtype=np.uint8);cv2.rectangle(frame,(i%200+5,40),(i%200+35,80),(0,255,0),-1);v.write(frame)
 v.release();job=w.register(source,'SYNTHETIC_ONLY',runs=temp);checks['register']=len(list(job.glob('source_overview.jpg')))==1
 expect_fail('duplicate_source_rejected',lambda:w.register(source,'SYNTHETIC_ONLY',runs=temp))
 expect_fail('unsafe_output_rejected',lambda:w.inside((_WS + '/LLM/Tennis_VLM_Final'),O/'runs'))
 replace_csv(job/'segments.csv',w.SEGMENTS,[dict(clip_id='T001',start_seconds=0.5,end_seconds=3.5,selection_note='synthetic only')]);batch=w.extract(job,job/'segments.csv');manifest=w.readj(batch/'manifest.json');checks['extract_90_frames']=manifest['clips'][0]['frames']==90;checks['12frames_and_pts']=(batch/'frames/T001_12frames.jpg').is_file() and len(w.readj(batch/'frames/T001_source_pts.json'))==90
 replace_csv(job/'segments.csv',w.SEGMENTS,[dict(clip_id='T_OVERLAP',start_seconds=1,end_seconds=3,selection_note='overlapping different ID')]);expect_fail('overlap_rejected',lambda:w.extract(job,job/'segments.csv'))
 replace_csv(job/'segments.csv',w.SEGMENTS,[dict(clip_id='T002',start_seconds=-1,end_seconds=3,selection_note='invalid')]);expect_fail('negative_interval_rejected',lambda:w.extract(job,job/'segments.csv'))
 out=w.export_gold(batch);checks['unapproved_produces_zero_gold']=(out/'gold_unsplit.jsonl').read_text()==''
 rows=w.csvread(batch/'human_review.csv');r=rows[0];r.update(review_status='검수 완료',final_use='approved',reviewer='SYNTHETIC_TEST_ONLY',reviewed_at='2026-11-20T00:00:00+09:00',target_origin='human',match_confirmed='yes',match_evidence='synthetic code-path test, NOT real evidence',two_players_visible='yes',same_ball_exchange='yes',rally_start_included='unknown',rally_end_included='unknown',observed_shots='synthetic test',observed_positions='synthetic test',approved_commentary='합성 검증용 문장입니다.')
 replace_csv(batch/'human_review.csv',w.REVIEW,rows);expect_fail('approved_without_evidence_rejected',lambda:w.export_gold(batch))
 events=[]
 for kind in ['shot','position']:
  ev={k:'' for k in w.OBS};ev.update(clip_id='T001',start_seconds=0.1,end_seconds=0.8,kind=kind,observed_fact='synthetic placeholder',certainty='observed',commentary_sentence=r['approved_commentary']);events.append(ev)
 replace_csv(batch/'observations.csv',w.OBS,events);r['source_sha256']='tampered';replace_csv(batch/'human_review.csv',w.REVIEW,rows);expect_fail('provenance_tampering_rejected',lambda:w.export_gold(batch))
 r['source_sha256']=manifest['source']['sha256'];r['observed_result']='unseen winner';replace_csv(batch/'human_review.csv',w.REVIEW,rows);expect_fail('unseen_result_rejected',lambda:w.export_gold(batch))
 r['observed_result']='';replace_csv(batch/'human_review.csv',w.REVIEW,rows);out=w.export_gold(batch);gold=json.loads((out/'gold_unsplit.jsonl').read_text());checks['unsplit_preserved']=gold['metadata']['split'] is None;checks['partial_point_not_counted_complete']=gold['metadata']['complete_point'] is False
 # Reuse exact existing load_records function without importing torch/models or changing project files.
 tree=ast.parse(Path((_WS + '/LLM/Tennis_VLM_Final/forehand_vlm.py')).read_text());node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='load_records');scope={'Path':Path,'PureWindowsPath':PureWindowsPath,'json':json,'VIDEO_TAG':'<video>'};exec(compile(ast.Module(body=[node],type_ignores=[]),'existing_load_records','exec'),scope)
 parsed=scope['load_records'](out/'sft_unsplit.jsonl',None);checks['existing_project_jsonl_parser_compatible']=len(parsed)==1 and parsed[0][0].is_file()
 p=Path(manifest['clips'][0]['path']);p.write_bytes(p.read_bytes()+b'tampered');expect_fail('clip_corruption_rejected',lambda:w.export_gold(batch))
assert all((v.get('passed',False) if isinstance(v,dict) else v) for v in checks.values()),checks
(O/'selfcheck_results.json').write_text(json.dumps(dict(synthetic_only=True,real_sources_decoded=0,temporary_fixtures_removed=True,checks=checks),ensure_ascii=False,indent=2));print(json.dumps(checks,ensure_ascii=False,indent=2))
