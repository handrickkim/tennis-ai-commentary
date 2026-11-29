_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,csv,os
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;R=Path((_WS + '/tennis-commentary/rally-20261119-1uEd7X'));C=Path((_WS + '/tennis-commentary/comparisons/prompt-20261120-uFXDPj'))
roots=[R,C,Path((_WS + '/LLM/Tennis_VLM_Final')),Path((_WS + '/tennis-datasets'))]
snapshot={str(root):{str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in root.rglob('*') if p.is_file()} for root in roots}
(O/'protected_before.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2))
inv=json.loads((R/'inventory_134.json').read_text());prior={r['path']:r for r in json.loads(Path((_WS + '/video-audits/2026-11-19-decode-0J2TKc/inventory.json')).read_text())};rows=[]
for r in inv:
 p=Path(r['path']);st=p.stat() if p.is_file() else None;a=prior[str(p)]
 rows.append(dict(id=r['scout_id'],path=str(p),exists=p.is_file(),readable=os.access(p,os.R_OK),bytes=st.st_size if st else None,size_matches_original=bool(st and st.st_size==a['bytes']),mtime_matches_original=bool(st and st.st_mtime_ns==a['mtime_ns']),prior_full_decode=r['status'],prior_sha256=r['sha256'],duration_seconds=r['duration_seconds'],previous_category=r['screening_category'],existing_overview=r.get('overview',''),final_match_status='실제 경기 포인트 확인 안 됨',limitation='5초 미만: 완결 랠리 확보 대상에서 제외. 경기 유래 여부까지 부정한 것은 아님' if not r['eligible_length'] else '기존 12개 시간 표본 재사용; 표본 사이 전체 구간의 경기 존재 여부는 미확정'))
with (O/'existing_134_final_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(O/'triage').mkdir();long=[r for r in inv if r['eligible_length']];font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',15)
for page in range((len(long)+5)//6):
 canvas=Image.new('RGB',(1536,6*184),'#202020');d=ImageDraw.Draw(canvas)
 for i,r in enumerate(long[page*6:page*6+6]):
  d.text((6,i*184),f'{r["scout_id"]} {Path(r["path"]).name} ({r["duration_seconds"]:.1f}s)',font=font,fill='white');im=Image.open(r['overview'])
  for j,k in enumerate([0,2,4,7,9,11]):
   x=k%4*384;y=32+k//4*250;tile=im.crop((x,y,x+384,y+216)).resize((256,144));canvas.paste(tile,(j*256,i*184+22));d.text((j*256+3,i*184+166),f'{r["sample_pts"][k]:.2f}s',font=font,fill='white')
 canvas.save(O/'triage'/f'overview_{page+1:02d}.jpg',quality=90)
summary=dict(total=len(inv),present=sum(r['exists'] for r in rows),readable=sum(r['readable'] for r in rows),size_matches=sum(r['size_matches_original'] for r in rows),mtime_matches=sum(r['mtime_matches_original'] for r in rows),prior_decode_success=sum(r['prior_full_decode']=='success' for r in rows),category_counts=Counter(r['previous_category'] for r in rows),short_files=87,existing_overviews=47,new_video_decoding=False,confirmed_match_points=0,conclusion='기존 표본 조사에서 확인된 실제 경기 포인트 0개. 134개 전체에 경기 장면이 없음을 프레임 단위로 증명한 것은 아님.')
(O/'existing_audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
