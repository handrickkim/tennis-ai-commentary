_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import os,json,sys,time,subprocess,traceback,hashlib,importlib.metadata,socket
O=Path(__file__).resolve().parent;OUT=O/'inference_observations';OUT.mkdir(exist_ok=True)
MODEL='Qwen/Qwen3-VL-4B-Instruct';REV='ebb281ec70b05090aa6165b016eac8ec08e71b17';CACHE=(_WS + '/.cache/tennis-vlm/huggingface/hub')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_MODULES_CACHE=str(OUT/'runtime_cache/modules'),CUDA_CACHE_PATH=str(OUT/'runtime_cache/cuda'),TRITON_CACHE_DIR=str(OUT/'runtime_cache/triton'),TOKENIZERS_PARALLELISM='false')
def deny(*a,**k):raise RuntimeError('Network disabled during offline video analysis')
socket.socket.connect=deny;socket.create_connection=deny
base_prompt='실제 입력 영상 프레임을 보고 사람이 고칠 한국어 관찰 초안을 쓰세요. 정확한 샷 종류가 안 보여도 실제 보이는 준비 자세, 라켓 스윙, 좌우 이동, 전진 또는 멈춤은 설명할 수 있습니다. 보이는 동작부터 짧게 쓰세요. 일반적인 테니스 지식으로 빈 동작을 채우지 마세요.\n가까운 쪽 선수와 먼쪽 선수를 구분하고 코트 선과의 관계가 분명할 때만 위치를 쓰세요. 시점이 달라지면 같은 인물이라고 임의 연결하지 마세요. 여러 타구가 보이면 관찰된 순서만 쓰되 포핸드/백핸드/발리/공 방향을 식별할 수 없으면 그 항목을 판단불가로 두세요. 모든 샷을 확인했다고 하지 마세요.\n입력은 전체 포인트의 일부일 수 있습니다. 영상의 마지막 부분이 아닐 때 포인트가 끝났다고 하지 마세요. 공의 최종 결과가 직접 보이지 않으면 득점자는 판단불가입니다. 점수판 숫자, 선수 표정, 자막/파일명의 이름으로 승자나 득점자를 추측하지 마세요. 재방송 표식·반복·속도 변화가 불명확하면 리플레이 여부도 판단불가입니다. 다른 후보를 비교하지 않았으므로 동일 포인트 중복은 판단불가입니다.\n아래 제목으로 각각 짧은 한 문장만 쓰세요. JSON이나 예시 복사는 필요 없습니다. 같은 말을 반복하지 마세요.\n관찰 동작:\n가까운 선수:\n먼쪽 선수:\n샷 순서:\n종료 상황과 득점자:\n불확실 정보:\n리플레이와 중복:\n근거 시점: 이 입력 부분을 0초로 한 대략 시각을 알면 쓰고, 정확한 동작 시각을 알 수 없으면 판단불가라고 쓰세요.'
(OUT/'prompt.txt').write_text(base_prompt)
reference=json.loads((O/'inference/results.json').read_text());assert reference['status']=='completed';baseline_by_id={x['id']:x for x in reference['records']}
plan=json.loads((O/'analysis_plan.json').read_text());tasks=[(r,s) for r in plan for s in r['segments']]
result=dict(status='running',model=MODEL,revision=REV,cache_dir=CACHE,offline=True,adapter=None,quantization='NF4 double quantization; vision BF16',attention='sdpa',seed=42,frames_per_segment=64,max_side=448,max_new_tokens=768,do_sample=False,segmentation='balanced cores <=6 seconds; adjacent inputs overlap 15 frames / 0.5 seconds',prompt=base_prompt,prompt_sha256=hashlib.sha256(base_prompt.encode()).hexdigest(),expected_segments=len(tasks),records=[],errors=[])
def save():(OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
monitor=mf=me=None
try:
 other=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
 if other:raise RuntimeError('Other GPU process: '+other)
 mf=(OUT/'gpu-samples.csv').open('w');me=(OUT/'gpu-monitor.stderr.log').open('w');monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=500'],stdout=mf,stderr=me)
 print('Importing existing environment',flush=True)
 import torch,bitsandbytes as bnb,cv2,numpy as np
 from PIL import Image,ImageDraw
 from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
 sys.path.insert(0,(_WS + '/LLM/Tennis_VLM_Final'));import forehand_vlm as core
 torch.set_num_threads(2);torch.manual_seed(42);assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>8*1024**3
 result['packages']={n:importlib.metadata.version(n) for n in ['torch','transformers','bitsandbytes','accelerate','opencv-python','Pillow']};result['gpu']=torch.cuda.get_device_name(0);result['gpu_total_bytes']=torch.cuda.mem_get_info()[1]
 t=time.perf_counter();processor=AutoProcessor.from_pretrained(MODEL,revision=REV,cache_dir=CACHE,local_files_only=True)
 quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['model.visual','lm_head'])
 model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,revision=REV,cache_dir=CACHE,local_files_only=True,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.config.text_config.use_cache=True
 result['model_load_seconds']=time.perf_counter()-t;result['actual_quantized_layers']=sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules());assert result['actual_quantized_layers']==252;assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules());assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
 print('MODEL READY; tasks',len(tasks),flush=True);save()
 for number,(row,seg) in enumerate(tasks,1):
  ident=seg['id'];path=Path(row['path']);t=time.perf_counter();batch=pixels=None
  try:
   a=seg['start_frame'];b=seg['end_frame_exclusive'];n=b-a;indices=np.linspace(0,n-1,64).round().astype(int).tolist();global_indices=[a+i for i in indices];cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);assert cap.isOpened();arrays=[]
   try:
    for idx in global_indices:
     cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,f=cap.read();assert ok,(ident,idx);h,w=f.shape[:2];scale=448/max(w,h);size=tuple(max(32,round(axis*scale/32)*32) for axis in (w,h));f=cv2.resize(f,size,interpolation=cv2.INTER_AREA);arrays.append(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
   finally:cap.release()
   pixels=torch.from_numpy(np.stack(arrays)).permute(0,3,1,2).contiguous();vmeta=core.VideoMetadata(total_num_frames=n,fps=row['fps'],duration=n/row['fps'],frames_indices=indices)
   pts_map=json.loads(Path(row['source_pts_path']).read_text());info=dict(source_indices=global_indices,segment_local_indices=indices,source_fps=row['fps'],width=size[0],height=size[1],sampled_rgb_sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),segment_local_times_seconds=[i/row['fps'] for i in indices],clip_times_seconds=[i/row['fps'] for i in global_indices],original_source_pts_seconds=[pts_map[i]['source_pts_seconds'] for i in global_indices])
   frameout=O/'inference'/'input_frames'/row['clip_id']/ident
   ref=baseline_by_id[ident]
   controls={k:info[k]==ref['media'][k] for k in ['source_indices','segment_local_indices','width','height','sampled_rgb_sha256','clip_times_seconds','original_source_pts_seconds']}
   assert all(controls.values()),controls
   assert (frameout/'input_sheet.jpg').is_file()
   note=f'\n입력 부분: 전체 클립 기준 {a/row["fps"]:.3f}~{b/row["fps"]:.3f}초, 전체 길이 {row["duration_seconds"]:.3f}초. 이 부분은 {seg["segment_index"]+1}/{len(row["segments"])}이며 마지막 부분 여부는 {seg["segment_index"]==len(row["segments"])-1}입니다. 근거 시점은 이 부분의 0~{(n-1)/row["fps"]:.3f}초 범위의 대략 시각이며 모르면 판단불가로 쓰세요.'
   prompt=base_prompt+note;core.sample_video=lambda *args,**kwargs:(pixels,vmeta,dict(info));torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();batch,media=core.encode_video(processor,(path,prompt,''),64,448);input_tokens=int(batch['input_ids'].shape[-1]);assert input_tokens<6500 and media['video_tokens']==3584
   if torch.cuda.mem_get_info()[0]<2*1024**3:raise RuntimeError('Insufficient free GPU memory before batch')
   batch={k:v.to('cuda:0') for k,v in batch.items()};torch.cuda.synchronize();prep=time.perf_counter()-t;print(f'{number}/{len(tasks)} GENERATING {ident} clip={a/30:.3f}-{b/30:.3f} tokens={input_tokens}',flush=True);t=time.perf_counter();answer,stats=core.generate(model,processor,batch,768,with_stats=True);torch.cuda.synchronize();elapsed=time.perf_counter()-t;assert answer.strip()
   rec=dict(control_checks=controls,id=ident,clip_id=row['clip_id'],clip=str(path),clip_sha256=row['sha256'],segment=seg,frames=64,max_side=448,input_tokens=input_tokens,media=media,output=answer,generation_stats=stats,preprocess_seconds=prep,generation_seconds=elapsed,memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),free_bytes=torch.cuda.mem_get_info()[0]),input_frame_directory=str(frameout))
   result['records'].append(rec);(OUT/(ident+'.txt')).write_text(answer+'\n');(OUT/(ident+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2));save();print('DONE',ident,stats['finish_reason'],stats['generated_tokens'],round(elapsed,2),'sec',flush=True)
  except Exception as exc:
   result['errors'].append(dict(id=ident,clip_id=row['clip_id'],error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc()));save();print('ERROR',ident,traceback.format_exc(),flush=True)
  finally:
   batch=None;pixels=None;torch.cuda.empty_cache()
 result['status']='completed' if len(result['records'])==len(tasks) else 'partial_or_blocked'
except Exception as exc:
 result['status']='blocked';result['errors'].append(dict(stage='preflight_or_load',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
finally:
 save()
 if monitor is not None:monitor.terminate();monitor.wait(timeout=10)
 if mf:mf.close()
 if me:me.close()
print('FINAL',result['status'],len(result['records']),flush=True)
