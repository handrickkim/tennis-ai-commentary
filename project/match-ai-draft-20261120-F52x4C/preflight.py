_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,hashlib,math,zipfile,xml.etree.ElementTree as E,shutil
O=Path(__file__).resolve().parent;R=Path((_WS + '/tennis-commentary/match-points-20261120-xN9aCS'));P=R/'review_package';X=P/'candidate_review.xlsx'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
roots=[R,Path((_WS + '/tennis-commentary/match-videos')),Path((_WS + '/LLM/Tennis_VLM_Final')),Path((_WS + '/tennis-datasets')),Path((_WS + '/tennis-commentary/comparisons/prompt-20261120-uFXDPj'))]
(O/'protected_before.json').write_text(json.dumps({str(r):{str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in r.rglob('*') if p.is_file()} for r in roots}))
ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile(X) as z:
 assert z.testzip() is None;first=E.fromstring(z.read('xl/worksheets/sheet1.xml'));matrix=[]
 for row in first.find('s:sheetData',ns):
  vals=[]
  for c in row:
   vals.append(''.join(c.itertext()))
  matrix.append(vals)
 ids=[r[0] for r in matrix[1:]];assert len(ids)==18 and len(set(ids))==18
 headers=matrix[0];human_cols=[i for i,k in enumerate(headers) if k.startswith('사람_') or k in ['검수자','검수의견']];existing={r[0]:{headers[i]:r[i] for i in human_cols} for r in matrix[1:]}
 (O/'original_excel_inspection.json').write_text(json.dumps(dict(path=str(X),sha256=sha(X),candidate_ids=ids,original_part_sha256={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()},human_values=existing,nonempty_human_values=sum(bool(v) for r in existing.values() for v in r.values())),ensure_ascii=False,indent=2))
m=json.loads((P/'manifest.json').read_text());plan=[]
for c in m['candidates']:
 path=P/c['package_clip'];assert sha(path)==c['sha256'];n=c['decoded_frames'];fps=c['fps'];parts=math.ceil(n/fps/6);chunks=[]
 for i in range(parts):
  core_a=round(n*i/parts);core_b=round(n*(i+1)/parts);a=max(0,core_a-(8 if i else 0));b=min(n,core_b+(7 if i<parts-1 else 0));assert b-a>=64
  chunks.append(dict(id=f'{c["clip_id"]}_S{i+1:02d}',segment_index=i,start_frame=a,end_frame_exclusive=b,start_clip_seconds=a/fps,end_clip_seconds=b/fps,core_start_frame=core_a,core_end_frame_exclusive=core_b,frame_count=64,max_side=448))
 plan.append(dict(clip_id=c['clip_id'],path=str(path),sha256=c['sha256'],source=c['source'],source_start_seconds=c['start_seconds'],duration_seconds=c['duration_seconds'],fps=fps,total_frames=n,source_pts_path=str(P/c['package_source_pts']),segments=chunks))
 for key in ['package_clip','package_frames']:
  dest=O/c[key];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(P/c[key],dest)
assert set(ids)=={r['clip_id'] for r in plan}
(O/'analysis_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2));print('18 clips verified; segments',sum(len(r['segments']) for r in plan),'64 frames each; original human nonempty values',sum(bool(v) for r in existing.values() for v in r.values()));print('max segment seconds',max(s['end_clip_seconds']-s['start_clip_seconds'] for r in plan for s in r['segments']))
