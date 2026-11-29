_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import hashlib,json,time,sys
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
cv2.setNumThreads(2)
inputs=[json.loads(line) for line in (ROOT/"input-paths.jsonl").read_text().splitlines() if line.strip()]
(ROOT/"visual_inputs").mkdir(exist_ok=False)
(ROOT/"frame_sheets").mkdir(exist_ok=False)
manifest=[]
for row in inputs:
    start=time.perf_counter();path=Path(row["video_path"]);cid=row["clip_id"]
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    assert cap.isOpened(),cid
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    assert fps>0 and n>=64,(cid,n,fps)
    indices=np.linspace(0,n-1,64).round().astype(int).tolist();arrays=[]
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read();assert ok,(cid,index)
            h,w=frame.shape[:2];scale=448/max(w,h);size=tuple(max(32,round(axis*scale/32)*32) for axis in (w,h))
            arrays.append(cv2.cvtColor(cv2.resize(frame,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
    finally:cap.release()
    pixels=np.ascontiguousarray(np.stack(arrays).transpose(0,3,1,2))
    pixel_path=ROOT/"visual_inputs"/(cid+".npy")
    np.save(pixel_path,pixels,allow_pickle=False)
    sheet=Image.new("RGB",(1280,8*116+28),"#202020");draw=ImageDraw.Draw(sheet)
    draw.text((4,4),cid+" ACTUAL INPUT 64 FRAMES; NO LABEL OVERLAYS",fill="white")
    for j,array in enumerate(arrays):
        x=j%8*160;y=28+j//8*116
        sheet.paste(Image.fromarray(array).resize((160,96)),(x,y))
        draw.text((x+2,y+97),f'{indices[j]} / {indices[j]/fps:.2f}s',fill="white")
    sheet_path=ROOT/"frame_sheets"/(cid+".jpg");sheet.save(sheet_path,quality=91)
    rec={**row,"frames":64,"max_side":448,"source_frame_count":n,"source_fps":fps,"duration_seconds":n/fps,
      "source_width":width,"source_height":height,"width":size[0],"height":size[1],"source_indices":indices,
      "sample_times_seconds":[i/fps for i in indices],"max_sample_gap_seconds":max(b-a for a,b in zip([i/fps for i in indices],[i/fps for i in indices][1:])),
      "sampled_rgb_sha256":hashlib.sha256(pixels.tobytes()).hexdigest(),"pixels_path":str(pixel_path),
      "frame_sheet":str(sheet_path),"preparation_seconds":time.perf_counter()-start}
    manifest.append(rec);print(cid,n,round(n/fps,3),size,flush=True)
with (ROOT/"input-manifest.jsonl").open("x") as f:
    for row in manifest:f.write(json.dumps(row,ensure_ascii=False)+"\n")
with (ROOT/"inference-config.json").open("x") as f:json.dump({"model":"Qwen/Qwen3-VL-4B-Instruct","revision":"ebb281ec70b05090aa6165b016eac8ec08e71b17","cache_dir":(_WS + "/.cache/tennis-vlm/huggingface/hub"),"frames":64,"max_side":448,"max_new_tokens":1024,"seed":42,"do_sample":False},f,indent=2)
gold=[json.loads(x) for x in (ROOT/"dataset-snapshot.jsonl").read_text().splitlines() if x.strip()]
validation={"total":18,"paths_present":len(manifest),"64_sample_frames_decoded":len(manifest)*64,
 "reviewed_ids":[r["clip_id"] for r in gold if r["commentary_reviewed"] is True],"pending_ids":[r["clip_id"] for r in gold if r["commentary_reviewed"] is False],
 "video_path_review_flags_consistent":all(r["commentary_reviewed"] is r["evaluation_eligible"] for r in gold),
 "forbidden_fields_in_inference_manifest":sorted(set().union(*(set(r) for r in manifest))&{"shot_sequence","commentary","point_winner","finish_type","commentary_reviewed","evaluation_eligible"})}
assert not validation["forbidden_fields_in_inference_manifest"]
(ROOT/"dataset-validation.json").write_text(json.dumps(validation,ensure_ascii=False,indent=2))
print(json.dumps(validation,ensure_ascii=False))

