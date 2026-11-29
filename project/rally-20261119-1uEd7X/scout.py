_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,hashlib,csv,concurrent.futures
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;P=Path((_WS + '/LLM/Tennis_VLM_Final'));R=Path((_WS + '/tennis-datasets/forehand-review'));A=Path((_WS + '/video-audits/2026-11-19-decode-0J2TKc'))
def snap(root):return {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in root.rglob('*') if p.is_file()}
(O/'protected_before.json').write_text(json.dumps({str(p):snap(p) for p in [P,R]}))
rows=[json.loads(s) for s in (A/'decode_results.jsonl').read_text().splitlines()];inv=json.loads((A/'inventory.json').read_text());inv={r['path']:r for r in inv}
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',16)
def run(pair):
 i,r=pair;p=Path(r['path']);assert p.is_file();h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 assert h.hexdigest()==inv[str(p)]['sha256_before']
 r['scout_id']=f'S{i:03d}';r['sha256']=h.hexdigest();r['eligible_length']=r['duration_seconds']>=5
 if not r['eligible_length']:return r
 cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);samples=[]
 for j,idx in enumerate(np.linspace(0,r['reported_frames']-1,12).round().astype(int)):
  cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx));ok,f=cap.read();assert ok,p
  t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000;thumb=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB));thumb.thumbnail((384,216));samples.append((t,thumb))
 cap.release();im=Image.new('RGB',(1536,784),'#202020');d=ImageDraw.Draw(im);d.text((8,3),r['scout_id']+' '+p.name,font=font,fill='white')
 for j,(t,f) in enumerate(samples):
  x=j%4*384;y=32+j//4*250;im.paste(f,(x+(384-f.width)//2,y));d.text((x+5,y+216),f'{t:.3f} s',font=font,fill='white')
 target=O/'scout'/f'{r["scout_id"]}_{p.stem}.jpg';target.parent.mkdir(exist_ok=True);im.save(target,quality=89);r['overview']=str(target);r['sample_pts']=[t for t,_ in samples]
 return r
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 results=list(pool.map(run,enumerate(rows,1)))
(O/'inventory_134.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
for r in results:
 if r['eligible_length']:print(r['scout_id'],r['path'],r['duration_seconds'],flush=True)
print('total',len(results),'long',sum(r['eligible_length'] for r in results),flush=True)
