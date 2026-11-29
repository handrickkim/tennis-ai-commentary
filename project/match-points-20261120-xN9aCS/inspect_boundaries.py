from pathlib import Path
import json,cv2
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;by={x['id']:x for x in json.loads((O/'source_inventory.json').read_text())};font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',17)
groups=[('Q1','M01',47.8,48.9),('Q2','M01',28.5,29.6),('Q3','M02',124.1,125.75),('Q4','M03',8,9.1),('Q5','M03',128.8,130.45),('Q6','M03',73.5,74.6),('Q7','M03',141.9,143.55)]
for name,sid,a,b in groups:
 cap=cv2.VideoCapture(by[sid]['source']);im=Image.new('RGB',(1536,784),'#202020');d=ImageDraw.Draw(im);d.text((3,3),name+' '+sid,font=font,fill='white')
 for j in range(12):
  idx=round((a+(b-a)*j/11)*30);cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,f=cap.read();assert ok;pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000;x=j%4*384;y=32+j//4*250;im.paste(Image.fromarray(cv2.cvtColor(cv2.resize(f,(384,216)),cv2.COLOR_BGR2RGB)),(x,y));d.text((x+3,y+217),f'{pts:.4f}s',font=font,fill='white')
 cap.release();im.save(O/'selection_context'/f'{name}_boundary.jpg',quality=92)
