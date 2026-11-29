_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import os,json,sys,time,subprocess,traceback,hashlib,importlib.metadata,socket
O=Path(__file__).resolve().parent;OUT=O/'inference';OUT.mkdir(exist_ok=True)
MODEL='Qwen/Qwen3-VL-4B-Instruct';REV='ebb281ec70b05090aa6165b016eac8ec08e71b17';CACHE=(_WS + '/.cache/tennis-vlm/huggingface/hub')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',HF_MODULES_CACHE=str(OUT/'runtime_cache/modules'),CUDA_CACHE_PATH=str(OUT/'runtime_cache/cuda'),TRITON_CACHE_DIR=str(OUT/'runtime_cache/triton'),TOKENIZERS_PARALLELISM='false')
def deny(*a,**k):raise RuntimeError('Network disabled during offline video analysis')
socket.socket.connect=deny;socket.create_connection=deny
base_prompt='''당신은 영상 근거를 기록하는 검수 보조자입니다. 입력 영상의 실제 프레임만 보고 한국어 JSON을 작성하세요. 미리 알려진 경기 내용은 없습니다. 파일명, 자막의 이름, 점수판 숫자만으로 동작이나 득점자를 추론하지 마세요.
규칙:
1. 분명히 구분되는 타구만 시간 순서로 최대 4개 기록하세요. 라켓 스윙만 보이고 샷 종류가 불분명하면 shot을 판단불가로 쓰세요. 공의 방향, 접촉, 바운드, 득점이 보이지 않으면 추측하지 마세요. 모든 샷을 관찰했다고 주장하지 마세요.
2. 선수는 화면 가까운 선수/먼쪽 선수로 지칭하세요. 측면 화면이면 측면 선수라고 하며 화면 전환 전후 같은 사람이라고 임의 연결하지 마세요. 코트 선과 인물의 실제 관계가 분명할 때만 베이스라인/네트 위치를 기록하세요. 두 선수의 위치와 이동이 안 보이면 각각 판단불가로 쓰세요.
3. 시간 t는 이 입력 부분의 시작이 0초인 상대 초입니다. 정확한 타구 순간을 모르면 t=null, 관찰된 대략 시점만 숫자로 쓰세요. 시각을 만들어 채우지 마세요.
4. 중간 구간의 끝을 전체 포인트 종료로 단정하지 마세요. 마지막 타구 뒤 공의 결과가 직접 보이지 않으면 종료 상황/득점자는 판단불가입니다. 스코어보드 숫자 변화와 선수 표정만으로 득점자를 정하지 마세요. 명백한 직접 영상 근거가 있을 때만 scorer와 그 근거를 쓰세요.
5. 전체 코트 화면이라는 이유만으로 실시간 원본이라고 단정하지 마세요. 리플레이 표식/반복 동작/속도 변화 등 근거가 없으면 replay=판단불가입니다. 다른 후보를 보지 않았으므로 중복은 판단불가입니다.
6. 같은 문장 반복, 과장, 근거 없는 속도/전술 설명을 피하세요. 사람이 검수한 정답으로 표시하지 마세요. 값은 짧게 적고 JSON 이외의 글은 출력하지 마세요.
다음 형식만 출력하세요. events는 실제 관찰된 항목만, 없으면 []입니다. null 또는 판단불가를 허용합니다.
{"events":[{"t":null,"actor":"판단불가","shot":"판단불가","position":"판단불가","movement":"판단불가"}],"near_player":"판단불가","far_player":"판단불가","ending":"판단불가","scorer":"판단불가","result_evidence":"판단불가","unknown":"판단불가","replay":"판단불가","replay_evidence":"판단불가","duplicate":"판단불가","suitability":"사람 검수 필요"}'''
(OUT/'prompt.txt').write_text(base_prompt)
plan=json.loads((O/'analysis_plan.json').read_text());tasks=[(r,s) for r in plan for s in r['segments']]
result=dict(status='running',model=MODEL,revision=REV,cache_dir=CACHE,offline=True,adapter=None,quantization='NF4 double quantization; vision BF16',attention='sdpa',seed=42,frames_per_segment=64,max_side=448,max_new_tokens=1024,do_sample=False,segmentation='balanced cores <=6 seconds; adjacent inputs overlap 15 frames / 0.5 seconds',prompt=base_prompt,prompt_sha256=hashlib.sha256(base_prompt.encode()).hexdigest(),expected_segments=len(tasks),records=[],errors=[])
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
   frameout=OUT/'input_frames'/row['clip_id']/ident;frameout.mkdir(parents=True,exist_ok=True);sheet=Image.new('RGB',(1536,8*126+25),'#202020');draw=ImageDraw.Draw(sheet);draw.text((4,3),ident+' ACTUAL MODEL INPUT; local t; no scoreboard inference',fill='white')
   for j,array in enumerate(arrays):
    im=Image.fromarray(array);im.save(frameout/f'{j:03d}.png');x=j%8*192;y=25+j//8*126;thumb=im.resize((192,108));sheet.paste(thumb,(x,y));draw.text((x+2,y+109),f'f{j:02d} t={indices[j]/row["fps"]:.3f}',fill='white')
   sheet.save(frameout/'input_sheet.jpg',quality=91);(frameout/'frame_map.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
   note=f'\n입력 부분: 전체 클립 기준 {a/row["fps"]:.3f}~{b/row["fps"]:.3f}초, 전체 길이 {row["duration_seconds"]:.3f}초. 이 부분은 {seg["segment_index"]+1}/{len(row["segments"])}이며 마지막 부분 여부는 {seg["segment_index"]==len(row["segments"])-1}입니다. JSON의 t는 이 부분의 0~{(n-1)/row["fps"]:.3f}초 범위 또는 null만 사용하세요.'
   prompt=base_prompt+note;core.sample_video=lambda *args,**kwargs:(pixels,vmeta,dict(info));torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();batch,media=core.encode_video(processor,(path,prompt,''),64,448);input_tokens=int(batch['input_ids'].shape[-1]);assert input_tokens<6500 and media['video_tokens']==3584
   if torch.cuda.mem_get_info()[0]<2*1024**3:raise RuntimeError('Insufficient free GPU memory before batch')
   batch={k:v.to('cuda:0') for k,v in batch.items()};torch.cuda.synchronize();prep=time.perf_counter()-t;print(f'{number}/{len(tasks)} GENERATING {ident} clip={a/30:.3f}-{b/30:.3f} tokens={input_tokens}',flush=True);t=time.perf_counter();answer,stats=core.generate(model,processor,batch,1024,with_stats=True);torch.cuda.synchronize();elapsed=time.perf_counter()-t;assert answer.strip()
   rec=dict(id=ident,clip_id=row['clip_id'],clip=str(path),clip_sha256=row['sha256'],segment=seg,frames=64,max_side=448,input_tokens=input_tokens,media=media,output=answer,generation_stats=stats,preprocess_seconds=prep,generation_seconds=elapsed,memory=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),free_bytes=torch.cuda.mem_get_info()[0]),input_frame_directory=str(frameout))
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
