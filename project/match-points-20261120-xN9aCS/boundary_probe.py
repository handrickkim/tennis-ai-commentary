from pathlib import Path
import json
import cv2,numpy as np
O=Path(__file__).resolve().parent;srcs={x['id']:x for x in json.loads((O/'source_inventory.json').read_text())}
ranges={'M01':[(9,28.7),(28.7,48),(48,58.4),(78,84.9),(97,104.3)],'M02':[(2.8,15.2),(45.2,71.8),(80.8,97.3),(99.2,122.4),(124.7,137.8)],'M03':[(8.6,35.1),(53.9,73.9),(82.9,93.9),(129.2,143.1)],'M04':[(14.8,47.6),(60.8,78.2),(79.2,87.4),(115.8,124.8)]}
result=[]
for sid,rs in ranges.items():
 cap=cv2.VideoCapture(srcs[sid]['source'])
 for k,(a,b) in enumerate(rs,1):
  for edge,t in [('start',a),('end',b)]:
   cap.set(cv2.CAP_PROP_POS_MSEC,max(0,t-.7)*1000);prev=None;deltas=[]
   while True:
    ok,f=cap.read()
    if not ok:break
    pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
    if pts>t+.7:break
    small=cv2.resize(f,(160,90)).astype(np.float32)
    if prev is not None:deltas.append([round(pts,6),round(float(abs(small-prev).mean()),3)])
    prev=small
   top=sorted(deltas,key=lambda x:-x[1])[:3];result.append(dict(id=f'{sid}_P{k:02d}',edge=edge,proposed=t,largest_deltas=top))
   print(sid,k,edge,t,top,flush=True)
 cap.release()
(O/'boundary_probe.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(O/'selected_ranges_draft.json').write_text(json.dumps(ranges,indent=2))
