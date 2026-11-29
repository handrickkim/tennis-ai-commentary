from pathlib import Path
import json,cv2
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',15);allclips=[]
for job in json.loads((O/'extraction_jobs.json').read_text()):
 m=json.loads((Path(job['batch'])/'manifest.json').read_text());clips=m['clips'];im=Image.new('RGB',(1536,30+len(clips)*178),'#202020');d=ImageDraw.Draw(im);d.text((4,3),job['source_id']+' OUTPUT first/last frames',font=font,fill='white')
 for i,c in enumerate(clips):
  cap=cv2.VideoCapture(c['path']);n=c['frames'];mapping=json.loads((Path(job['batch'])/'frames'/f'{c["clip_id"]}_source_pts.json').read_text());indices=[0,6,15,n-16,n-7,n-1]
  assert c['max_timestamp_resampling_error_seconds']<1e-5
  for j,k in enumerate(indices):
   cap.set(cv2.CAP_PROP_POS_FRAMES,k);ok,f=cap.read();assert ok;x=j*256;y=30+i*178;im.paste(Image.fromarray(cv2.cvtColor(cv2.resize(f,(256,144)),cv2.COLOR_BGR2RGB)),(x,y));d.text((x+2,y+145),f'{c["clip_id"]} src {mapping[k]["source_pts_seconds"]:.3f}',font=font,fill='white')
  cap.release();allclips.append(c)
 im.save(O/f'{job["source_id"]}_output_edges.jpg',quality=92)
print('clips',len(allclips),'seconds',sum(c['duration_seconds'] for c in allclips),'min',min(c['duration_seconds'] for c in allclips),'max',max(c['duration_seconds'] for c in allclips),'frames',sum(c['frames'] for c in allclips))
