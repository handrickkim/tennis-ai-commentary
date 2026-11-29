from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;plan=json.loads((O/'analysis_plan.json').read_text());r=json.loads((O/'inference/results.json').read_text());by={x['id']:x for x in r['records']};(O/'crosscheck').mkdir(exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',14);evidence=[]
for page in range(6):
 im=Image.new('RGB',(1536,3*164),'#202020');d=ImageDraw.Draw(im)
 for j,p in enumerate(plan[page*3:page*3+3]):
  a=by[p['segments'][0]['id']];b=by[p['segments'][-1]['id']];d.text((3,j*164),p['clip_id']+' first/last ACTUAL MODEL INPUTS; supplementary AI visual check',font=font,fill='white');samples=[]
  for k,(rec,idx) in enumerate([(a,0),(a,8),(a,16),(a,32),(b,0),(b,16),(b,40),(b,63)]):
   path=Path(rec['input_frame_directory'])/f'{idx:03d}.png';x=k*192;y=j*164+21;im.paste(Image.open(path).resize((192,108)),(x,y));t=rec['media']['clip_times_seconds'][idx];orig=rec['media']['original_source_pts_seconds'][idx];d.text((x+1,y+109),f'clip {t:.3f} src {orig:.3f}',font=font,fill='white');samples.append(dict(segment_id=rec['id'],input_frame=idx,clip_seconds=t,original_source_pts_seconds=orig,png=str(path)))
  evidence.append(dict(clip_id=p['clip_id'],samples=samples))
 im.save(O/'crosscheck'/f'page_{page+1:02d}.jpg',quality=93)
(O/'crosscheck'/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2));print('Crosscheck: actual decoded model input PNGs, not old 12-frame representatives')
