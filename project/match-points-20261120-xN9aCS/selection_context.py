from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;inv=json.loads((O/'source_inventory.json').read_text());by={x['id']:x for x in inv}
windows={'M01':[(9,26),(26,46.5),(47,65.5),(77,87),(97,105.5)],'M02':[(3,15.5),(45,71.5),(81,91.5),(99,123.5),(125,139.5)],'M03':[(9,23.5),(24,35.5),(54,73.5),(83,93.5),(125,145.5)],'M04':[(15,29.5),(30,47.5),(61,77.5),(78,87.5),(115,125.5)]}
(O/'selection_context').mkdir();font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',17)
for sid,ranges in windows.items():
 for k,(a,b) in enumerate(ranges,1):
  im=Image.new('RGB',(1536,4*250+32),'#202020');d=ImageDraw.Draw(im);d.text((5,3),f'{sid}_P{k:02d} context: proposed {a}-{b}s, NOT final boundaries',font=font,fill='white')
  for j in range(16):
   t=max(0,a-1)+(b-a+2)*j/15;s=min(by[sid]['samples'],key=lambda x:abs(x['pts_seconds']-t));x=j%4*384;y=32+j//4*250;im.paste(Image.open(s['image']),(x,y));d.text((x+5,y+217),f'source {s["pts_seconds"]:.3f}s',font=font,fill='white')
  im.save(O/'selection_context'/f'{sid}_P{k:02d}.jpg',quality=92)
(O/'proposed_context_windows.json').write_text(json.dumps(windows,indent=2))
