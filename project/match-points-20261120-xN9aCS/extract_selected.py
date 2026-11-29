_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,hashlib
O=Path(__file__).resolve().parent;PREP=Path((_WS + '/tennis-commentary/match-data-prep-20261120-0tAVHH'))
# Local copy only: use the current frame when it exactly matches a requested timestamp.
p=O/'workflow.py';original=(PREP/'workflow.py').read_text();old="chosen,chosen_pts=(prev,last_pts) if prev is not None and last_pts<=a+j/fps else (frame,pts)";new="chosen,chosen_pts=(frame,pts) if abs(pts-(a+j/fps))<1e-7 else ((prev,last_pts) if prev is not None and last_pts<=a+j/fps else (frame,pts))";assert original.count(old)==1;p.write_text(original.replace(old,new))
(O/'workflow_reuse.json').write_text(json.dumps(dict(original=str(PREP/'workflow.py'),original_sha256=hashlib.sha256((PREP/'workflow.py').read_bytes()).hexdigest(),local_copy=str(p),local_copy_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),only_change=dict(before=old,after=new),purpose='Correct one-frame lag at exact PTS; preserve original prep tool unchanged'),ensure_ascii=False,indent=2))
import workflow as w
by={x['id']:x for x in w.readj(O/'source_inventory.json')}
# Frame indices derived from visual context review and frame-level scene boundaries, not generated action timestamps.
indices={'M01':[(272,862),(879,1447),(1451,1741),(2334,2530),(2896,3134)],'M02':[(84,457),(1339,2147),(2427,2914),(2994,3671),(3726,4144)],'M03':[(245,1063),(1617,2191),(2488,2813),(3894,4263)],'M04':[(438,1419),(1815,2345),(2378,2615),(3477,3727)]}
notes={
'M01_P01':'전체 코트에서 반복 교환과 좌우 이동, 후반 플레이 중단/이동. 방송 컷으로 시작 준비 일부 제한.',
'M01_P02':'서브·리턴 이후 긴 교환과 네트 쪽 접근, 포인트 후 이완. 15초 초과 단일 포인트 보존.',
'M01_P03':'코트 교대 이후 가까운 쪽 서브와 양쪽 교환. 끝 관중 화면 직전까지.',
'M01_P04':'먼쪽 서브와 가까운 쪽 리턴/이동, 짧은 교환. 다음 포인트 시작 전 종료.',
'M01_P05':'먼쪽 서브 이후 양쪽 교환과 전진, 멈춤. 관중 화면 제외.',
'M02_P01':'타이틀 종료 후 먼쪽 서브부터 반복 교환, 마지막 타구 이후 중단. 세트 그래픽 일부 중첩.',
'M02_P02':'먼쪽 서브 이후 긴 교환. 같은 포인트를 15초 단위로 나누지 않고 보존.',
'M02_P03':'먼쪽 서브, 가까운 쪽 전진과 먼쪽 수비, 이어지는 교환. 중간 화각 변화도 같은 구간 후보로 유지.',
'M02_P04':'서브부터 긴 교환, 가까운 쪽 네트 전진과 마지막 플레이. 후속 클로즈업 제외.',
'M02_P05':'서브 측면 준비→전체 코트 시점 전환. 타구 교환 후 멈춤. 관찰상 연속 서브 시점 전환이며 리플레이 확정 아님.',
'M03_P01':'측면 서브 준비→전체 코트. 긴 랠리로 이어져 초안의 인접 두 창을 하나로 합침.',
'M03_P02':'가까운 쪽 서브 이후 긴 교환. 다음 클로즈업 직전까지 보존.',
'M03_P03':'가까운 쪽 서브부터 교환과 네트 전진, 플레이 중단. 관중 화면 제외.',
'M03_P04':'서브부터 이어지는 교환과 마지막 움직임. 다음 땀 닦는 클로즈업/새 포인트는 제외.',
'M04_P01':'가까운 쪽 서브부터 30초 이상 이어지는 긴 교환. 초안의 두 창을 합쳐 한 포인트 후보로 보존.',
'M04_P02':'가까운 쪽 서브 이후 양쪽 교환, 전진/네트 근처 움직임, 플레이 중단.',
'M04_P03':'가까운 쪽 서브와 짧은 교환 후 중단. 앞뒤 클로즈업 제외.',
'M04_P04':'먼쪽 서브, 가까운 쪽 리턴과 이어지는 교환, 플레이 중단/이동. 후속 클로즈업 제외.'}
selections=[];jobs=[]
for sid,rs in indices.items():
 rows=[]
 for k,(a,b) in enumerate(rs,1):
  cid=f'{sid}_P{k:02d}';rows.append(dict(clip_id=cid,start_seconds=a/30,end_seconds=b/30,selection_note='AI 시각 표본 조사로 선정한 경기 포인트 후보; 사람 검수 전. '+notes[cid]));selections.append(dict(source_id=sid,clip_id=cid,source=by[sid]['source'],start_source_frame=a,end_source_frame_exclusive=b,start_seconds=a/30,end_seconds=b/30,duration_seconds=(b-a)/30,observation=notes[cid],status='검수 필요',split=None))
 job=Path(by[sid]['job']);plan=job/'selected_candidates.csv';w.csvwrite(plan,w.SEGMENTS,rows);print('EXTRACT',sid,len(rows),flush=True);batch=w.extract(job,plan);jobs.append(dict(source_id=sid,job=str(job),batch=str(batch)));(O/'extraction_jobs.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2));print('DONE',sid,batch,flush=True)
(O/'selected_candidates.json').write_text(json.dumps(selections,ensure_ascii=False,indent=2));print('TOTAL',len(selections),flush=True)
