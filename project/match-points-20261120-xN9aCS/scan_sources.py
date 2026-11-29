_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,hashlib,shutil,time,csv
from collections import defaultdict
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;SRC=Path((_WS + '/tennis-commentary/match-videos'));PREP=Path((_WS + '/tennis-commentary/match-data-prep-20261120-0tAVHH'))
roots=[SRC,PREP,Path((_WS + '/tennis-commentary/rally-20261119-1uEd7X')),Path((_WS + '/tennis-commentary/comparisons/prompt-20261120-uFXDPj')),Path((_WS + '/LLM/Tennis_VLM_Final')),Path((_WS + '/tennis-datasets'))]
(O/'protected_before.json').write_text(json.dumps({str(r):{str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in r.rglob('*') if p.is_file()} for r in roots},ensure_ascii=False))
shutil.copy2(PREP/'workflow.py',O/'workflow.py');import workflow as w
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',15)
records=[]
for i,p in enumerate(sorted(SRC.glob('*.mp4')),1):
 sid=f'M{i:02d}';job=w.register(p,'match_session_'+sid,note='새 경기 업로드. 실제 시각 판독 및 리플레이/경기 맥락 검수 전');meta=w.readj(job/'source.json');d=O/'scout'/sid;d.mkdir(parents=True)
 cap=w.capture(p);fps=cap.get(cv2.CAP_PROP_FPS);expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));count=0;samples=[];cuts=[];prev=None;lastpts=None;pts_errors=[];t0=time.perf_counter()
 while True:
  ok,f=cap.read()
  if not ok:break
  pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
  if lastpts is not None and pts<=lastpts:pts_errors.append([count,lastpts,pts])
  if count%15==0:
   thumb=cv2.resize(f,(384,216));name=f'{count:06d}.jpg';cv2.imwrite(str(d/name),thumb,[cv2.IMWRITE_JPEG_QUALITY,91]);samples.append(dict(index=count,pts_seconds=pts,image=str(d/name)))
   small=cv2.resize(f,(96,54));hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV);hist=cv2.calcHist([hsv],[0,1],None,[16,8],[0,180,0,256]);cv2.normalize(hist,hist)
   if prev is not None:
    dist=cv2.compareHist(prev,hist,cv2.HISTCMP_BHATTACHARYYA)
    if dist>0.43:cuts.append(dict(pts=pts,hist_distance=dist))
   prev=hist
  count+=1;lastpts=pts
 cap.release()
 # Triage sheets at 2-second intervals; source images at 0.5s are retained for boundary review.
 sparse=samples[::4];pages=[]
 for k in range(0,len(sparse),30):
  page=sparse[k:k+30];canvas=Image.new('RGB',(1536,5*174+30),'#202020');draw=ImageDraw.Draw(canvas);draw.text((5,3),f'{sid} {p.name}',font=font,fill='white')
  for j,s in enumerate(page):
   x=j%6*256;y=30+j//6*174;canvas.paste(Image.open(s['image']).resize((256,144)),(x,y));draw.text((x+4,y+145),f'{s["pts_seconds"]:.2f}s',font=font,fill='white')
  dest=d/f'overview_{k//30+1:02d}.jpg';canvas.save(dest,quality=91);pages.append(str(dest))
 record=dict(id=sid,source=str(p),job=str(job),sha256=meta['sha256'],bytes=meta['bytes'],fps=fps,width=meta['metadata']['width'],height=meta['metadata']['height'],expected_frames=expected,decoded_frames=count,duration_seconds=count/fps,last_pts_seconds=lastpts,decode_status='success' if count==expected and not pts_errors else 'needs_investigation',pts_errors=pts_errors,sample_interval_seconds=.5,samples=samples,cut_hints=cuts,overview_sheets=pages,scan_seconds=time.perf_counter()-t0)
 records.append(record);(O/'source_inventory.json').write_text(json.dumps(records,ensure_ascii=False,indent=2));print(sid,p.name,count,'/',expected,record['decode_status'], 'pages',len(pages),flush=True)
print('COMPLETE',flush=True)
