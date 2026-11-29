from pathlib import Path
import hashlib,json,math,shutil,time
import cv2,numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent
old=Path(json.loads((R/'experiment-plan.json').read_text())['previous_experiment'])
cv2.setNumThreads(2)
A=[];B=[];audit=[]
for name in ['visual_inputs_B','frame_sheets_A','frame_sheets_B']:(R/name).mkdir(exist_ok=False)
for line in (old/'input-manifest.jsonl').read_text().splitlines():
 row=json.loads(line);cid=row['clip_id'];path=Path(row['video_path']);t=time.perf_counter()
 h=hashlib.sha256(path.read_bytes()).hexdigest();assert h==row['video_sha256']
 original=np.load(row['pixels_path'],allow_pickle=False);assert hashlib.sha256(original.tobytes()).hexdigest()==row['sampled_rgb_sha256']
 a=dict(row);a['frame_sheet']=str(R/'frame_sheets_A'/(cid+'.jpg'));shutil.copyfile(row['frame_sheet'],a['frame_sheet']);A.append(a)
 n=row['source_frame_count'];fps=row['source_fps'];start=max(1,n-math.ceil(4.0*fps))
 prefix=np.linspace(0,start-1,16).round().astype(int).tolist();tail=np.linspace(start,n-1,48).round().astype(int).tolist();indices=prefix+tail
 assert len(set(indices))==64 and indices==sorted(indices) and indices[-1]==n-1
 cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);assert cap.isOpened()
 assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n and cap.get(cv2.CAP_PROP_FPS)==fps
 arrays=[]
 try:
  for index in indices:
   cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read();assert ok,(cid,index)
   size=(row['width'],row['height']);arrays.append(cv2.cvtColor(cv2.resize(frame,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
 finally:cap.release()
 pixels=np.ascontiguousarray(np.stack(arrays).transpose(0,3,1,2));dest=R/'visual_inputs_B'/(cid+'.npy');np.save(dest,pixels,allow_pickle=False)
 sheet=Image.new('RGB',(1280,8*116+28),'#202020');draw=ImageDraw.Draw(sheet);draw.text((4,4),cid+' B: 16 PREFIX + 48 LAST 4s; ACTUAL INPUT, NO GOLD OVERLAYS',fill='white')
 for j,array in enumerate(arrays):
  x=j%8*160;y=28+j//8*116;sheet.paste(Image.fromarray(array).resize((160,96)),(x,y));draw.text((x+2,y+97),f'{indices[j]} / {indices[j]/fps:.2f}s',fill='white')
 sheetpath=R/'frame_sheets_B'/(cid+'.jpg');sheet.save(sheetpath,quality=91)
 b={**row,'source_indices':indices,'sample_times_seconds':[i/fps for i in indices],'max_sample_gap_seconds':max((v-u)/fps for u,v in zip(indices,indices[1:])),'sampled_rgb_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(),'pixels_path':str(dest),'frame_sheet':str(sheetpath),'preparation_seconds':time.perf_counter()-t};B.append(b)
 a_tail=[i for i in row['source_indices'] if i>=start]
 ta=[(v-u)/fps for u,v in zip(a_tail,a_tail[1:])];tb=[(v-u)/fps for u,v in zip(tail,tail[1:])]
 audit.append({'clip_id':cid,'duration_seconds':n/fps,'tail_start_frame':start,'tail_start_seconds':start/fps,'tail_end_seconds':(n-1)/fps,'A_tail_frame_count':len(a_tail),'B_tail_frame_count':48,'A_tail_mean_gap_seconds':float(np.mean(ta)) if ta else None,'B_tail_mean_gap_seconds':float(np.mean(tb)),'A_global_max_gap_seconds':a['max_sample_gap_seconds'],'B_prefix_max_gap_seconds':max((v-u)/fps for u,v in zip(prefix,prefix[1:])),'B_global_max_gap_seconds':b['max_sample_gap_seconds'],'A_sampled_rgb_sha256':a['sampled_rgb_sha256'],'B_sampled_rgb_sha256':b['sampled_rgb_sha256'],'B_different_rgb':a['sampled_rgb_sha256']!=b['sampled_rgb_sha256']})
 print(cid,'A_tail',len(a_tail),'B_tail',48,'B_gap',round(float(np.mean(tb)),4),flush=True)
for mode,rows in [('A_uniform',A),('B_endfocus',B)]:
 with (R/(mode+'-manifest.jsonl')).open('x') as f:
  for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
with (R/'sampling-audit.json').open('x') as f:json.dump(audit,f,ensure_ascii=False,indent=2)
assert len(A)==len(B)==18 and all(r['B_different_rgb'] for r in audit)
print('DONE: 18 paired inputs; labels not read.')
