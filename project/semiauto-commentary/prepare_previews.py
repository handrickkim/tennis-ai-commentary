"""Make browser-compatible VP8/WebM copies using existing OpenCV. Never edit source videos."""
from pathlib import Path
import hashlib,json,os,sys,time
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OPENCV_FFMPEG_WRITER_OPTIONS','threads;2|deadline;realtime|cpu-used;5')
import cv2
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from server import DEFAULT_DATASET

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8*1024**2),b''):h.update(part)
    return h.hexdigest()

def main():
    cv2.setNumThreads(2);out=ROOT/'previews';out.mkdir(exist_ok=True)
    old=json.loads((out/'manifest.json').read_text()) if (out/'manifest.json').is_file() else {'records':[]}
    previous={r['clip_id']:r for r in old['records']};records=[];start=time.perf_counter()
    rows=[json.loads(s) for s in DEFAULT_DATASET.read_text().splitlines() if s.strip()]
    for row in rows:
        cid=row['clip_id'];source=Path(row['video_path']);target=out/(cid+'.webm');source_sha=sha(source)
        if target.exists():
            p=previous.get(cid)
            if not p or p['source_sha256']!=source_sha or p['preview_sha256']!=sha(target):raise RuntimeError(cid+': 기존 미리보기 확인 필요. 덮어쓰지 않았습니다.')
            records.append(p);print(cid,'reused',flush=True);continue
        began=time.perf_counter();cap=cv2.VideoCapture(str(source),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);assert cap.isOpened(),cid
        fps=cap.get(cv2.CAP_PROP_FPS);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));scale=min(1,1280/max(w,h));size=(max(2,int(w*scale)//2*2),max(2,int(h*scale)//2*2));tmp=out/(cid+'.partial.webm')
        writer=cv2.VideoWriter(str(tmp),cv2.CAP_FFMPEG,cv2.VideoWriter_fourcc(*'VP80'),fps,size);assert writer.isOpened(),cid
        count=0
        try:
            while True:
                ok,frame=cap.read()
                if not ok:break
                if (w,h)!=size:frame=cv2.resize(frame,size,interpolation=cv2.INTER_AREA)
                writer.write(frame);count+=1
        finally:cap.release();writer.release()
        assert count==n,(cid,count,n)
        check=cv2.VideoCapture(str(tmp),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);ok,first=check.read();actual_n=int(check.get(cv2.CAP_PROP_FRAME_COUNT));check.release();assert ok and actual_n==n,(cid,actual_n,n)
        tmp.replace(target);st=source.stat();p={'clip_id':cid,'source_path':str(source),'source_sha256':source_sha,'source_size':st.st_size,'source_mtime_ns':st.st_mtime_ns,'preview_path':str(target),'preview_sha256':sha(target),'preview_bytes':target.stat().st_size,'codec':'VP8','container':'WebM','mime':'video/webm','source_width':w,'source_height':h,'width':size[0],'height':size[1],'fps':fps,'source_frame_count':n,'preview_frame_count':count,'audio':'video-only preview; source unchanged','generation_seconds':time.perf_counter()-began,'uses_GPU':False};records.append(p)
        manifest={'purpose':'Browser-compatible derived previews, not new model inputs','source_videos_unchanged':True,'new_packages_installed':False,'records':records,'total_seconds':time.perf_counter()-start}
        temp=out/'manifest.tmp.json';temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2));temp.replace(out/'manifest.json');print(cid,count,size,round(p['generation_seconds'],2),'sec',flush=True)
    assert len(records)==18;print('ALL18 browser preview copies ready.',flush=True)
if __name__=='__main__':main()
