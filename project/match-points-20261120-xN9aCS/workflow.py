"""Offline, append-only preparation of NEW tennis match footage; no model operations."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import argparse,csv,hashlib,json,math,re,sys,tempfile,uuid
from datetime import datetime,timezone
import cv2
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
OLD=Path((_WS + '/tennis-commentary/rally-20261119-1uEd7X/inventory_134.json'))
PROMPT='<video>영상에서 실제로 관찰되는 테니스 동작과 경기 흐름을 시간 순서대로 한국어로 짧게 중계하세요. 선수는 화면 가까운 쪽/먼쪽으로 지칭하고, 명확히 보이는 샷과 위치만 설명하세요. 확인되지 않는 공의 접촉, 점수, 선수 이름, 승자, 득점 결과는 추측하지 마세요. 관찰 한계는 별도로 밝히세요.'
SEGMENTS=['clip_id','start_seconds','end_seconds','selection_note']
REVIEW=['clip_id','source_id','source_path','source_sha256','session_group','clip_path','clip_sha256','start_seconds','end_seconds','duration_seconds','split','review_status','reviewer','reviewed_at','target_origin','match_confirmed','match_evidence','two_players_visible','same_ball_exchange','rally_start_included','rally_end_included','observed_shots','observed_positions','result_visibility','observed_result','result_evidence_start','result_evidence_end','uncertain_information','quality_limitations','approved_commentary','final_use','review_notes']
OBS=['clip_id','start_seconds','end_seconds','kind','player_screen_position','shot_type','court_position','observed_fact','certainty','commentary_sentence','uncertainty_note']

def now():return datetime.now(timezone.utc).isoformat()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def writej(p,obj):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def csvwrite(p,fields,rows=()):
 with Path(p).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def csvread(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def safe_id(s):
 if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',s):raise ValueError('ID/group must be ASCII letters, digits, _ or -, max 80 characters')
 return s
def inside(p,root):
 p=Path(p).resolve()
 if not p.is_relative_to(root.resolve()):raise ValueError('Output/job must be under '+str(root))
 return p
def capture(p):
 cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
 if not cap.isOpened():raise ValueError('Cannot open video: '+str(p))
 return cap
def metadata(p):
 cap=capture(p)
 try:
  fps=cap.get(cv2.CAP_PROP_FPS);frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  if not (math.isfinite(fps) and fps>0 and frames>0 and w>0 and h>0):raise ValueError('Invalid container metadata')
  return dict(fps=fps,reported_frames=frames,width=w,height=h,duration_estimate_seconds=frames/fps,duration_note='OpenCV frame_count/fps estimate; VFR and final boundary require human confirmation')
 finally:cap.release()
def sheet_from_frames(frames,labels,path):
 im=Image.new('RGB',(1280,3*207),'#181818');draw=ImageDraw.Draw(im)
 for i,(f,label) in enumerate(zip(frames,labels)):
  tile=Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB));tile.thumbnail((320,180));x=i%4*320;y=i//4*207;im.paste(tile,(x,y));draw.text((x+3,y+181),label,fill='white')
 im.save(path,quality=90)
def overview(p,dest):
 cap=capture(p);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));frames=[];labels=[];sample=[]
 try:
  for i in range(12):
   idx=round(i*(count-1)/11);cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,f=cap.read()
   if not ok:raise ValueError('Overview frame read failed: '+str(idx))
   pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000;frames.append(f);labels.append(f'frame {idx} / {pts:.3f}s');sample.append(dict(requested_frame=idx,reported_pts_seconds=pts))
 finally:cap.release()
 sheet_from_frames(frames,labels,dest);return sample

def register(source,group,note='',runs=None):
 runs=inside(runs or ROOT/'runs',ROOT);source=Path(source).resolve();safe_id(group)
 if not source.is_file():raise ValueError('Source does not exist')
 digest=sha(source);duplicates=[]
 for r in readj(OLD):
  if r['sha256']==digest:duplicates.append(r['path'])
 if runs.exists():
  for p in runs.glob('*/source.json'):
   if readj(p)['sha256']==digest:duplicates.append(str(p))
 if duplicates:raise ValueError('Exact duplicate source; do not re-register: '+json.dumps(duplicates,ensure_ascii=False))
 meta=metadata(source);source_id='SRC_'+digest[:16];job=runs/source_id
 if job.exists():raise ValueError('Job already exists')
 job.mkdir(parents=True)
 record=dict(schema_version='1.0',source_id=source_id,path=str(source),original_name=source.name,sha256=digest,bytes=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns,session_group=group,registration_note=note,registered_at=now(),match_status='사람 검수 필요',split='미지정',metadata=meta)
 try:
  record['overview_samples']=overview(source,job/'source_overview.jpg');writej(job/'source.json',record);csvwrite(job/'segments.csv',SEGMENTS)
 except Exception as e:
  writej(job/'registration_error.json',dict(error=str(e)));raise
 return job

def extract(job,segments):
 job=inside(job,ROOT/'runs');src=readj(job/'source.json');source=Path(src['path'])
 if sha(source)!=src['sha256']:raise ValueError('Source changed since registration')
 planned=csvread(segments)
 if not planned:raise ValueError('No HUMAN-selected ranges; fill segments.csv first')
 existing=[]
 for batch in job.glob('batch-*/manifest.json'):
  existing.extend(readj(batch)['clips'])
 validated=[];ids={x['clip_id'] for x in existing}
 for row in planned:
  cid=safe_id(row['clip_id']);a=float(row['start_seconds']);b=float(row['end_seconds'])
  if cid in ids:raise ValueError('Duplicate clip_id: '+cid)
  if not all(map(math.isfinite,[a,b])) or not 0<=a<b<=src['metadata']['duration_estimate_seconds']:raise ValueError('Invalid interval: '+cid)
  for other in existing+validated:
   if max(a,other['start_seconds'])<min(b,other['end_seconds'])-1e-6:raise ValueError('Overlapping candidate: '+cid+' / '+other['clip_id'])
  validated.append(dict(clip_id=cid,start_seconds=a,end_seconds=b,selection_note=row['selection_note']));ids.add(cid)
 batch=job/('batch-'+uuid.uuid4().hex[:10]);batch.mkdir();(batch/'clips').mkdir();(batch/'frames').mkdir();clips=[];reviews=[]
 try:
  for row in validated:
   cid=row['clip_id'];a=row['start_seconds'];b=row['end_seconds'];fps=30;n=round((b-a)*fps)
   if n<12:raise ValueError('Interval too short for review sheet')
   target=batch/'clips'/f'{cid}_{source.stem}_{a:010.3f}-{b:010.3f}.mp4'
   writer=cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*'mp4v'),fps,(src['metadata']['width'],src['metadata']['height']))
   if not writer.isOpened():raise ValueError('MP4 writer unavailable')
   cap=capture(source);cap.set(cv2.CAP_PROP_POS_MSEC,max(0,a-1)*1000);j=0;prev=None;last_pts=None;mapping=[];samples=[];labels=[];sample_indices={round(i*(n-1)/11) for i in range(12)}
   try:
    while j<n:
     ok,frame=cap.read()
     if not ok:raise ValueError('Source ends before requested interval')
     pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
     if not math.isfinite(pts) or (last_pts is not None and pts<=last_pts):raise ValueError('Nonmonotonic/unavailable PTS; do not guess VFR timing')
     if last_pts is None and pts>a+1/fps+1e-3:raise ValueError('Seek overshot start; manual timing repair required')
     while j<n and a+j/fps<=pts+1e-8:
      chosen,chosen_pts=(frame,pts) if abs(pts-(a+j/fps))<1e-7 else ((prev,last_pts) if prev is not None and last_pts<=a+j/fps else (frame,pts))
      writer.write(chosen);mapping.append(dict(output_frame=j,clip_seconds=j/fps,source_pts_seconds=chosen_pts))
      if j in sample_indices:samples.append(chosen.copy());labels.append(f'clip {j/fps:.3f}s / src {chosen_pts:.3f}s')
      j+=1
     prev=frame;last_pts=pts
   finally:cap.release();writer.release()
   cap=capture(target);decoded=0
   try:
    while True:
     ok,_=cap.read()
     if not ok:break
     decoded+=1
   finally:cap.release()
   if decoded!=n:raise ValueError('Output decode count mismatch')
   framepath=batch/'frames'/f'{cid}_12frames.jpg';sheet_from_frames(samples,labels,framepath);writej(batch/'frames'/f'{cid}_source_pts.json',mapping)
   out=dict(**row,path=str(target),sha256=sha(target),fps=30,frames=n,duration_seconds=n/fps,representative_sheet=str(framepath),max_timestamp_resampling_error_seconds=max(abs(a+x['clip_seconds']-x['source_pts_seconds']) for x in mapping),status='사람 검수 필요',split='미지정');clips.append(out)
   review={k:'' for k in REVIEW};review.update(clip_id=cid,source_id=src['source_id'],source_path=src['path'],source_sha256=src['sha256'],session_group=src['session_group'],clip_path=str(target),clip_sha256=out['sha256'],start_seconds=a,end_seconds=b,duration_seconds=n/fps,split='미지정',review_status='사람 검수 필요',match_confirmed='unknown',two_players_visible='unknown',same_ball_exchange='unknown',rally_start_included='unknown',rally_end_included='unknown',result_visibility='unknown',final_use='pending',quality_limitations='30fps mp4v/no audio; sampled sheet cannot confirm every contact; inspect resampling error in manifest')
   reviews.append(review)
  writej(batch/'manifest.json',dict(source=src,clips=clips,created_at=now(),no_automatic_action_classification=True));csvwrite(batch/'human_review.csv',REVIEW,reviews);csvwrite(batch/'observations.csv',OBS)
 except Exception as e:
  # Failed batches are evidence, never considered completed or automatically exported.
  writej(batch/'FAILED.json',dict(error=str(e),completed_clips=clips));raise
 return batch

def export_gold(batch,review=None,observations=None):
 batch=inside(batch,ROOT/'runs');manifest=readj(batch/'manifest.json');src=manifest['source'];clips={x['clip_id']:x for x in manifest['clips']}
 if (batch/'FAILED.json').exists():raise ValueError('Failed extraction batch')
 reviews=csvread(review or batch/'human_review.csv');events=csvread(observations or batch/'observations.csv');approved=[];rejects=[];seen=set()
 if sha(src['path'])!=src['sha256']:raise ValueError('Registered source changed')
 for ev in events:
  if ev['clip_id'] not in clips:raise ValueError('Observation references unknown clip')
 for row in reviews:
  cid=row['clip_id']
  if cid not in clips or cid in seen:raise ValueError('Unknown/duplicate reviewed clip')
  seen.add(cid);clip=clips[cid]
  if row['review_status']!='검수 완료' or row['final_use']!='approved':rejects.append(dict(clip_id=cid,reason='Not human-approved'));continue
  for key,expected in [('source_id',src['source_id']),('source_path',src['path']),('source_sha256',src['sha256']),('session_group',src['session_group']),('clip_path',clip['path']),('clip_sha256',clip['sha256']),('split','미지정')]:
   if row[key]!=str(expected):raise ValueError('Immutable provenance/split mismatch: '+cid+' '+key)
  for key in ['start_seconds','end_seconds','duration_seconds']:
   if abs(float(row[key])-clip[key])>1e-6:raise ValueError('Timing changed: '+cid)
  if any(not row[k].strip() for k in ['reviewer','reviewed_at','match_evidence','approved_commentary','observed_shots','observed_positions']):raise ValueError('Missing human evidence/target: '+cid)
  if row['target_origin']!='human' or any(row[k]!='yes' for k in ['match_confirmed','two_players_visible','same_ball_exchange']):raise ValueError('Human target and match/exchange evidence required: '+cid)
  if any(row[k] not in ['yes','no','unknown'] for k in ['rally_start_included','rally_end_included']):raise ValueError('Invalid boundary label')
  if row['result_visibility'] not in ['visible','not_visible','unknown']:raise ValueError('Invalid result label')
  if row['result_visibility']!='visible' and row['observed_result'].strip():raise ValueError('Unseen result must not be filled as observed')
  valid_events=[]
  for ev in [x for x in events if x['clip_id']==cid]:
   a=float(ev['start_seconds']);b=float(ev['end_seconds'])
   if not 0<=a<=b<=clip['duration_seconds'] or not all(map(math.isfinite,[a,b])):raise ValueError('Invalid clip-relative evidence time')
   if ev['kind'] not in ['shot','position','outcome','other'] or ev['certainty'] not in ['observed','uncertain']:raise ValueError('Invalid observation category')
   if ev['certainty']=='observed' and not ev['observed_fact'].strip():raise ValueError('Empty observed fact')
   if ev['commentary_sentence'] and (ev['certainty']!='observed' or ev['commentary_sentence'] not in row['approved_commentary']):raise ValueError('Commentary claim must map to observed evidence')
   valid_events.append({**ev,'start_seconds':a,'end_seconds':b})
  for kind in ['shot','position']:
   if not any(x['kind']==kind and x['certainty']=='observed' and x['commentary_sentence'] for x in valid_events):raise ValueError('Need shot/position evidence linked to target: '+cid)
  if row['result_visibility']=='visible':
   a=float(row['result_evidence_start']);b=float(row['result_evidence_end'])
   if not row['observed_result'].strip() or not 0<=a<=b<=clip['duration_seconds'] or not any(x['kind']=='outcome' and x['certainty']=='observed' and x['commentary_sentence'] for x in valid_events):raise ValueError('Visible outcome needs evidence and target linkage')
  if sha(clip['path'])!=clip['sha256']:raise ValueError('Clip missing/corrupted: '+cid)
  messages=[dict(role='user',content=PROMPT),dict(role='assistant',content=row['approved_commentary'].strip())]
  approved.append(dict(schema_version='1.0',id=cid,messages=messages,videos=[clip['path']],metadata=dict(source_id=src['source_id'],source_path=src['path'],source_sha256=src['sha256'],clip_sha256=clip['sha256'],start_seconds=clip['start_seconds'],end_seconds=clip['end_seconds'],session_group=src['session_group'],split=None,review_status='human_approved',target_origin='human',reviewer=row['reviewer'],reviewed_at=row['reviewed_at'],complete_point=all(row[k]=='yes' for k in ['rally_start_included','rally_end_included']),fully_observed_point=all(row[k]=='yes' for k in ['rally_start_included','rally_end_included']) and row['result_visibility']=='visible',observed_shots=row['observed_shots'],observed_positions=row['observed_positions'],result_visibility=row['result_visibility'],observed_result=row['observed_result'] or None,uncertain_information=row['uncertain_information'],quality_limitations=row['quality_limitations'],observations=valid_events)))
 if seen!=set(clips):raise ValueError('Review must contain every extracted clip, including rejected/pending rows')
 out=batch/('export-'+uuid.uuid4().hex[:10]);out.mkdir()
 for name,data in [('gold_unsplit.jsonl',approved),('sft_unsplit.jsonl',[{k:r[k] for k in ['messages','videos']} for r in approved])]:
  with (out/name).open('x',encoding='utf-8') as f:
   for r in data:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 writej(out/'export_report.json',dict(approved=len(approved),complete_points=sum(r['metadata']['complete_point'] for r in approved),fully_observed_points=sum(r['metadata']['fully_observed_point'] for r in approved),not_approved=rejects,split=None,training_started=False,warning='Structural/evidence-link validation only; human must verify ALL target claims. Not a semantic truth checker.'))
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('register');q.add_argument('--source',required=True);q.add_argument('--session-group',required=True);q.add_argument('--note',default='')
 q=sub.add_parser('extract');q.add_argument('--job',type=Path,required=True);q.add_argument('--segments',type=Path,required=True)
 q=sub.add_parser('export');q.add_argument('--batch',type=Path,required=True);q.add_argument('--review',type=Path);q.add_argument('--observations',type=Path)
 a=p.parse_args()
 if a.command=='register':out=register(a.source,a.session_group,a.note)
 elif a.command=='extract':out=extract(a.job,a.segments)
 else:out=export_gold(a.batch,a.review,a.observations)
 print(out)
if __name__=='__main__':
 try:main()
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);sys.exit(1)
