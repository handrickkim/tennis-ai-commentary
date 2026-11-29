_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import os,json,sys,time,subprocess,traceback,hashlib,importlib.metadata,socket
O=Path(__file__).resolve().parent;OUT=O/'inference';OUT.mkdir(exist_ok=True)
CACHE=(_WS + '/.cache/tennis-vlm/huggingface/hub');MODEL='Qwen/Qwen3-VL-4B-Instruct';REV='ebb281ec70b05090aa6165b016eac8ec08e71b17'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_MODULES_CACHE=str(OUT/'runtime_cache/modules'),CUDA_CACHE_PATH=str(OUT/'runtime_cache/cuda'),TRITON_CACHE_DIR=str(OUT/'runtime_cache/triton'),TOKENIZERS_PARALLELISM='false')
def deny(*a,**k):raise RuntimeError('Network is disabled for this offline inference')
socket.socket.connect=deny;socket.create_connection=deny
prompt='''이 테니스 영상을 시간 순서대로 보고 한국어 중계 초안을 작성하세요. 네트 양쪽에서 실제로 보이는 선수들의 이동, 준비, 라켓 스윙과 공의 반환을 중심으로 짧고 자연스럽게 2~4문장으로 설명하세요. 반복 스윙만 보이거나 두 선수의 연속 교환을 확인하기 어려우면 그 한계를 말하세요. 연습 장면이면 연습 또는 랠리 연습으로 표현하세요. 선수 이름, 점수, 세트, 승자, 득점, 인/아웃, 정확한 타구 수, 구속, 회전이나 전술 의도는 영상에 명확한 근거가 없으면 추측하지 마세요. 옆 코트나 대기 인물을 랠리 참가자로 혼동하지 마세요. 화면 자막의 선수 이름이나 날짜를 영상 사실로 옮기지 마세요.\n출력 형식:\n중계: ...\n불확실: 공이나 상대 선수의 가시성 때문에 확인하기 어려운 내용을 1문장으로 적으세요.'''
(OUT/'prompt.txt').write_text(prompt)
result=dict(status='running',model=MODEL,revision=REV,cache_dir=CACHE,offline=True,adapter=None,quantization='NF4 double quantization; vision BF16',attention='sdpa',seed=42,frames_primary=64,max_side_primary=448,max_new_tokens=384,do_sample=False,prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),records=[],errors=[])
def save(): (OUT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
monitor=None;mf=None;me=None
try:
 other=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
 if other:raise RuntimeError('GPU is in use by another compute process: '+other)
 mf=(OUT/'gpu-samples.csv').open('w');me=(OUT/'gpu-monitor.stderr.log').open('w');monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],stdout=mf,stderr=me)
 print('Importing existing environment',flush=True)
 import torch,bitsandbytes as bnb
 from PIL import Image,ImageDraw
 from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
 sys.path.insert(0,(_WS + '/LLM/Tennis_VLM_Final'));import forehand_vlm as core
 torch.set_num_threads(2);torch.manual_seed(42)
 assert torch.cuda.is_available();assert torch.cuda.mem_get_info()[0]>8*1024**3
 result['packages']={n:importlib.metadata.version(n) for n in ['torch','transformers','bitsandbytes','accelerate','opencv-python','Pillow']};result['gpu']=torch.cuda.get_device_name(0);result['gpu_total_bytes']=torch.cuda.mem_get_info()[1]
 print('Loading cached Qwen3-VL-4B offline (no adapter)',flush=True);t=time.perf_counter()
 processor=AutoProcessor.from_pretrained(MODEL,revision=REV,cache_dir=CACHE,local_files_only=True)
 quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['model.visual','lm_head'])
 model=Qwen3VLForConditionalGeneration.from_pretrained(MODEL,revision=REV,cache_dir=CACHE,local_files_only=True,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.config.text_config.use_cache=True
 result['model_load_seconds']=time.perf_counter()-t;result['actual_quantized_layers']=sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules());assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules());assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
 selected=[r for r in json.loads((O/'rally_candidates.json').read_text()) if r['representative']];assert len(selected)==5
 print('Model ready',result['model_load_seconds'],flush=True);save()
 for row in selected:
  path=Path(row['clip']);ident=row['id'];error=None
  for frames,side in [(64,448),(32,320)]:
   try:
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t=time.perf_counter();print('Encoding',ident,frames,side,flush=True)
    batch,media=core.encode_video(processor,(path,prompt,''),frames,side)
    assert int(batch['input_ids'].shape[-1])<5000
    free,total=torch.cuda.mem_get_info()
    if free<2*1024**3:raise RuntimeError('Less than 2 GiB free VRAM before batch transfer')
    input_tokens=int(batch['input_ids'].shape[-1]);batch={k:v.to('cuda:0') for k,v in batch.items()};torch.cuda.synchronize();prep=time.perf_counter()-t
    print('Generating',ident,'video_tokens',media['video_tokens'],flush=True);t=time.perf_counter();answer,stats=core.generate(model,processor,batch,384,with_stats=True);torch.cuda.synchronize();elapsed=time.perf_counter()-t
    mem=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),free_bytes=torch.cuda.mem_get_info()[0]);assert answer.strip()
    pixels,_,saved_media=core.sample_video(path,frames,side);assert saved_media['sampled_rgb_sha256']==media['sampled_rgb_sha256'];frameout=OUT/'input_frames'/ident;frameout.mkdir(parents=True,exist_ok=True)
    for j,pixel in enumerate(pixels):Image.fromarray(pixel.permute(1,2,0).numpy()).save(frameout/f'{j:03d}.png')
    media['sample_times_seconds']=[i/media['source_fps'] for i in media['source_indices']];media['max_sample_gap_seconds']=max(b-a for a,b in zip(media['sample_times_seconds'],media['sample_times_seconds'][1:]));media['source_clock_seconds']=[row['start_seconds']+t for t in media['sample_times_seconds']]
    rec=dict(id=ident,clip=str(path),frames=frames,max_side=side,input_tokens=input_tokens,media=media,output=answer,generation_stats=stats,preprocess_seconds=prep,generation_seconds=elapsed,memory=mem)
    result['records'].append(rec);(OUT/(ident+'.txt')).write_text(answer+'\n');(OUT/(ident+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2));save();print(ident,stats,mem,flush=True);del batch,pixels;error=None;break
   except torch.cuda.OutOfMemoryError as exc:
    error=str(exc);result['errors'].append(dict(id=ident,frames=frames,max_side=side,error='CUDA OOM: '+error));save()
    if 'batch' in locals():del batch
    torch.cuda.empty_cache()
   except Exception as exc:
    error=type(exc).__name__+': '+str(exc);result['errors'].append(dict(id=ident,frames=frames,max_side=side,error=error,traceback=traceback.format_exc()));save();break
  if error:print('FAILED',ident,error,flush=True)
 result['status']='completed' if len(result['records'])==5 else 'partial_or_blocked'
except Exception as exc:
 result['status']='blocked';result['errors'].append(dict(stage='load_or_preflight',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
finally:
 save()
 if monitor is not None:monitor.terminate();monitor.wait(timeout=10)
 if mf:mf.close()
 if me:me.close()
print('FINAL',result['status'],len(result['records']),flush=True)
