from pathlib import Path
import json,csv,cv2
import workflow as w
O=Path(__file__).resolve().parent;jobs=w.readj(O/'extraction_jobs.json');job=next(x for x in jobs if x['source_id']=='M01');batch=Path(job['batch']);m=w.readj(batch/'manifest.json');r=next(x for x in m['clips'] if x['clip_id']=='M01_P04');before=dict(r);old=Path(r['path']);assert old.resolve().is_relative_to(O/'runs');a=2334;b=2530;n=b-a;end=b/30;source=Path(m['source']['path']);dest=old.with_name(f'M01_P04_{source.stem}_{a/30:010.3f}-{end:010.3f}.mp4');assert not dest.exists()
cap=w.capture(source);cap.set(cv2.CAP_PROP_POS_FRAMES,a);writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),30,(m['source']['metadata']['width'],m['source']['metadata']['height']));assert writer.isOpened();sample={round(i*(n-1)/11) for i in range(12)};frames=[];labels=[];mapping=[]
try:
 for j in range(n):
  ok,f=cap.read();assert ok;pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000;assert abs(pts-(a+j)/30)<1e-6;writer.write(f);mapping.append(dict(output_frame=j,clip_seconds=j/30,source_pts_seconds=pts))
  if j in sample:frames.append(f.copy());labels.append(f'clip {j/30:.3f}s / src {pts:.3f}s')
finally:cap.release();writer.release()
cap=w.capture(dest);count=0
while True:
 ok,_=cap.read()
 if not ok:break
 count+=1
cap.release();assert count==n
w.sheet_from_frames(frames,labels,r['representative_sheet']);(batch/'frames'/'M01_P04_source_pts.json').write_text(json.dumps(mapping))
r.update(path=str(dest),sha256=w.sha(dest),end_seconds=end,frames=n,duration_seconds=n/30,max_timestamp_resampling_error_seconds=0.0);r['selection_note']+=' 마지막 0.2초 디졸브 제외.';(batch/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))
for file in [batch/'human_review.csv',Path(job['job'])/'selected_candidates.csv']:
 rows=w.csvread(file)
 for row in rows:
  if row['clip_id']!='M01_P04':continue
  row['end_seconds']=end
  if 'clip_path' in row:row.update(clip_path=str(dest),clip_sha256=r['sha256'],duration_seconds=n/30)
 with file.open('w',encoding='utf-8-sig',newline='') as f:q=csv.DictWriter(f,fieldnames=list(rows[0]));q.writeheader();q.writerows(rows)
selections=w.readj(O/'selected_candidates.json')
for s in selections:
 if s['clip_id']=='M01_P04':s.update(end_source_frame_exclusive=b,end_seconds=end,duration_seconds=n/30)
(O/'selected_candidates.json').write_text(json.dumps(selections,ensure_ascii=False,indent=2));(O/'boundary_refinement.json').write_text(json.dumps(dict(clip_id='M01_P04',reason='Final output edge review found a dissolve in last 0.2 seconds; removed only from newly generated candidate',before=before,after=r,verified_frames=count),ensure_ascii=False,indent=2));old.unlink()
p=O/'extract_selected.py';p.write_text(p.read_text().replace('(2334,2536)','(2334,2530)'));print('Refined M01_P04',n,'frames',a/30,end)
