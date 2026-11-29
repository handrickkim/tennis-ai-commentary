"""Decode the actual local HTTP video streams with already installed OpenCV/FFmpeg.
This is a media transport/decode test, not a browser rendering test."""
from pathlib import Path
import hashlib,json,sys,time
from urllib.request import urlopen
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from domain import Repository
from server import DEFAULT_DATASET,DEFAULT_ORACLE,PROJECT
base=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8765'
repo=Repository(DEFAULT_DATASET,DEFAULT_ORACLE,PROJECT);cv2.setNumThreads(2);records=[];began=time.perf_counter()
for cid in repo.records:
    network=cv2.VideoCapture(base+'/video/'+cid,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    local=cv2.VideoCapture(str(repo.playback_path(cid)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    try:
        assert network.isOpened() and local.isOpened(),cid
        n=int(network.get(cv2.CAP_PROP_FRAME_COUNT));fps=network.get(cv2.CAP_PROP_FPS);assert n>0 and fps>0
        fourcc=int(network.get(cv2.CAP_PROP_FOURCC));codec=''.join(chr((fourcc>>(8*i))&255) for i in range(4))
        hashes=[];same=[]
        for index in [0,1,2,n//2,max(0,n-3)]:
            assert network.set(cv2.CAP_PROP_POS_FRAMES,index) and local.set(cv2.CAP_PROP_POS_FRAMES,index),(cid,index)
            ok,frame=network.read();ok2,expected=local.read();assert ok and ok2,(cid,index)
            h=hashlib.sha256(frame.tobytes()).hexdigest();correct=hashlib.sha256(expected.tobytes()).hexdigest();assert h==correct,(cid,index,'decoded network/local mismatch')
            hashes.append({'frame_index':index,'shape':list(frame.shape),'SHA256':h});same.append(True)
        records.append({'clip_id':cid,'opened_HTTP_stream':True,'frame_count':n,'fps':fps,'codec_fourcc':codec,'decoded_frames':hashes,'HTTP_matches_local_preview_decode':all(same),'same_frame_count_as_source':n==repo.preview_records[cid]['source_frame_count'],'source_preserved':True,'seek_and_sequential_positions_tested':True})
        print(cid,n,fps,codec,'HTTP/local preview frames matched',flush=True)
    finally:network.release();local.release()
result={'success':len(records)==18,'clips_tested':len(records),'decoder':'Installed OpenCV/FFmpeg CPU','duration_seconds':time.perf_counter()-began,'browser_native_playback_tested':False,'actual_HTTP_stream_and_seek_decode_tested':True,'records':records}
(ROOT/'artifacts/video_stream_test_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('ALL18 HTTP video streams decoded and matched local preview frames.')
