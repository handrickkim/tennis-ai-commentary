from pathlib import Path
import json,cv2
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;plan=json.loads((O/'analysis_plan.json').read_text());D=O/'scoreboard_audit';D.mkdir(exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',16);evidence=[]
for page in range(6):
 im=Image.new('RGB',(1536,3*210),'#202020');d=ImageDraw.Draw(im)
 for j,p in enumerate(plan[page*3:page*3+3]):
  d.text((4,j*210),p['clip_id']+' FIRST/LAST SCOREBOARD ONLY; NOT WINNER EVIDENCE',font=font,fill='white');cap=cv2.VideoCapture(p['path']);samples=[]
  for k,idx in enumerate([0,p['total_frames']-1]):
   cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,f=cap.read();assert ok;h,w=f.shape[:2];crop=f[int(h*.80):,0:int(w*.40)];img=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));img.thumbnail((750,165));im.paste(img.resize((750,165)),(k*768,j*210+25));d.text((k*768+3,j*210+190),f'clip {idx/p["fps"]:.3f}s / frame {idx}',font=font,fill='white');png=D/f'{p["clip_id"]}_{"first" if k==0 else "last"}.png';Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)).save(png);samples.append(dict(frame=idx,clip_seconds=idx/p['fps'],crop_png=str(png)))
  cap.release();evidence.append(dict(clip_id=p['clip_id'],samples=samples,page=f'scoreboard_audit/page_{page+1:02d}.jpg',purpose='분리된 숫자 표본 대조. 선수 신원/득점자/승자 추정 근거로 단독 사용하지 않음'))
 im.save(D/f'page_{page+1:02d}.jpg',quality=94)
(D/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2));print('Scoreboard first/last snapshots only; separate from end-of-play assessment')
