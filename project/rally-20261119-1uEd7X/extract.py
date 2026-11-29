from pathlib import Path
import json,csv,hashlib,collections
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;inv=json.loads((O/'inventory_134.json').read_text());by={r['scout_id']:r for r in inv};font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',17)
# Visually selected continuous practice-exchange excerpts. Not independent scored match points.
selection=[('S023',.9,14.3),('S023',17.7,28.0),('S023',38.7,50.3),('S025',1.5,14.6),('S025',16.8,29.3),('S026',.3,15.3),('S026',19.8,26.6),('S027',.8,6.2),('S027',10.9,25.9),('S028',47.8,53.0),('S029',2.8,12.2)]
rows=[]
for i,(sid,a,b) in enumerate(selection,1):
 s=by[sid];name=Path(s['path']).stem;ident=f'R{i:03d}';path=O/'clips'/f'{ident}_{name}_{a:07.3f}-{b:07.3f}.mp4';path.parent.mkdir(exist_ok=True)
 row=dict(id=ident,source=s['path'],source_scout_id=sid,start_seconds=a,end_seconds=b,duration_seconds=b-a,clip=str(path),source_width=s['width'],source_height=s['height'],output_fps=30,category='연습 랠리 구간 후보',match_confirmed=False,independent_complete_point_confirmed=False,status='검수 필요',split='미지정',session_group='alca_alcaraz_possible' if sid=='S023' else 'sinner_screen_possible' if sid in ['S026','S029'] else 'zverev_ao_possible' if sid=='S027' else sid,observed='네트 양쪽 인물, 가까운 선수의 반복 타구와 상대측의 대응 움직임. 코트 내 이동과 준비 자세 변화.',uncertain='선수 신원, 정확한 타구 수, 모든 공의 연속 궤적, 득점/인아웃/승패 및 실제 경기 여부 미확정. 같은 공을 연속 교환하는지 최종 검수 필요.',quality='중간: 상대 선수와 공이 작아 식별에 한계',representative=i in [2,4,6,9,11])
 if sid=='S023':row['quality']+='; 일부 측면 이동에서 가까운 선수도 화면 경계에 접근'
 if sid=='S028':row['quality']='낮음: 브라우저 UI, 작은 영상 창, 프레임 간격 불균일';row['uncertain']+='; 상대가 연속 반환하는 랠리인지 피딩인지 특히 확인 필요'
 if sid=='S029':row['quality']+='; 광각 및 하단 자막'
 rows.append(row)
for sid in dict.fromkeys(r['source_scout_id'] for r in rows):
 items=[r for r in rows if r['source_scout_id']==sid];src=by[sid];cap=cv2.VideoCapture(src['path'],cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);state=[]
 for r in items:
  n=round(r['duration_seconds']*30);writer=cv2.VideoWriter(r['clip'],cv2.VideoWriter_fourcc(*'mp4v'),30,(src['width'],src['height']));assert writer.isOpened();state.append(dict(row=r,n=n,next=0,writer=writer,sample=set(np.linspace(0,n-1,24).round().astype(int)),frames=[],map=[]))
 previous=None;pt=0;index=-1;pi=-1
 def emit(st,frame,t,idx):
  j=st['next'];st['writer'].write(frame)
  if j in st['sample']:st['frames'].append((j,t,cv2.resize(frame,(640,360))))
  st['map'].append([j,idx,t]);st['next']+=1
 while True:
  ok,f=cap.read()
  if not ok:break
  index+=1;t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
  for st in state:
   r=st['row']
   while st['next']<st['n'] and r['start_seconds']+st['next']/30<t-1e-8:
    emit(st,previous if previous is not None else f,pt if previous is not None else t,pi if previous is not None else index)
  previous=f;pt=t;pi=index
 cap.release()
 for st in state:
  while st['next']<st['n']:emit(st,previous,pt,pi)
  st['writer'].release();r=st['row'];sheets=[]
  for page in range(2):
   im=Image.new('RGB',(1536,784),'#202020');d=ImageDraw.Draw(im);d.text((8,3),r['id']+' '+Path(r['source']).name,font=font,fill='white')
   for j,(outidx,t,f) in enumerate(st['frames'][page*12:page*12+12]):
    x=j%4*384;y=32+j//4*250;im.paste(Image.fromarray(cv2.cvtColor(cv2.resize(f,(384,216)),cv2.COLOR_BGR2RGB)),(x,y));d.text((x+4,y+216),f'clip {outidx/30:.3f}s / src {t:.3f}s',font=font,fill='white')
   dest=O/'frames'/f'{r["id"]}_page{page+1}.jpg';dest.parent.mkdir(exist_ok=True);im.save(dest,quality=92);sheets.append(str(dest))
  r['representative_sheets']=sheets;r['output_frames']=st['n'];r['sha256']=hashlib.sha256(Path(r['clip']).read_bytes()).hexdigest()
  test=cv2.VideoCapture(r['clip']);decoded=0
  while True:
   ok,_=test.read()
   if not ok:break
   decoded+=1
  test.release();assert decoded==st['n'];r['decoded_frames_verified']=decoded
  (O/'frames'/f'{r["id"]}_source_frame_map.json').write_text(json.dumps(st['map']))
  print(r['id'],r['source'],r['start_seconds'],r['end_seconds'],decoded,flush=True)
for r in inv:
 sid=r['scout_id'];p=r['path']
 if not r['eligible_length']:category='5秒未満の単一打球/派生クリップ';reason='길이 5초 미만. 5~15초 랠리 추출 대상으로 부적합. 기존 포핸드/처리 클립은 랠리 수에 산입하지 않음.'
 elif sid in [s for s,_,_ in selection]:category='practice_exchange_candidate';reason='두 인물의 대응과 반복 타구가 보이는 연습 구간 후보. 실제 경기/정확한 연속 교환은 미확정.'
 elif sid=='S024':category='possible_duplicate_practice_session';reason='Alca와 동일 세션/내용 중복 가능성. 다양성 확보를 위해 이번 추출에서 별도 산입하지 않음.'
 elif sid=='S070':category='possible_duplicate_practice_recording';reason='Captures/Zverev와 유사한 촬영 원본의 재녹화 가능성. 독립 랠리로 산입하지 않음.'
 elif sid in ['S061','S062','S064','S065','S067','S068','S069']:category='portrait_reencoded_drill';reason='작은 가로 영상을 세로 캔버스에 재녹화. 먼 선수/공 식별이 어려운 자세 연습 자료.'
 elif sid=='S134':category='single_player_drill';reason='가까운 선수 자세 중심. 상대가 영상에 보이지 않아 상호작용 검증 불가.'
 else:category='drill_feeding_or_short_exchange_mixed';reason='대기/자체 피딩/개별 타구가 혼재. 개요 프레임만으로 실제 연속 랠리인지 확인되지 않아 미선정.'
 if category.startswith('5'):category='short_single_stroke_or_processed'
 r.update(screening_category=category,screening_reason=reason,match_confirmed=False)
(O/'inventory_134.json').write_text(json.dumps(inv,ensure_ascii=False,indent=2));(O/'rally_candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
for name,data,keys in [('screening_134.csv',inv,['scout_id','path','duration_seconds','width','height','fps','sha256','screening_category','screening_reason','match_confirmed']),('rally_candidates.csv',rows,list(rows[0]))]:
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(data)
print('DONE',collections.Counter(r['screening_category'] for r in inv),flush=True)
