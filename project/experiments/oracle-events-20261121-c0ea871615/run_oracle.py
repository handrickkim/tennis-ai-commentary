"""Three reviewed event inputs, two Oracle conditions, six calls only."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import hashlib,importlib.metadata,json,os,subprocess,sys,time,traceback
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from natural_language_checks import inspect_natural
from output_validation import validate_output

def render_event(e):
 lines=['샷/서브 시도 순서:']
 for s in e['shot_sequence']:
  prefix=f"{s['attempt']}차 서브 시도" if 'attempt' in s else f"{s['order']}구"
  value=s['shot']+(f" (결과: {s['result']})" if 'result' in s else '')
  lines.append(f"{prefix}: {s['player_position']} 선수 — {value}")
 lines.extend([f"득점 선수: {e['point_winner']} 선수",f"종료 방식: {e['finish_type']}"])
 return '\n'.join(lines)

def main():
 cfg=json.loads((R/'inference-config.json').read_text());events=[json.loads(s) for s in (R/'oracle-events.jsonl').read_text().splitlines()];manifest={r['clip_id']:r for r in map(json.loads,(R/'input-manifest.jsonl').read_text().splitlines())};common=(R/'common_prompt.txt').read_text()
 assert len(events)==len(manifest)==3 and set(manifest)=={'M03_P04','M04_P02','M04_P03'}
 assert all(set(e)=={'clip_id','shot_sequence','point_winner','finish_type'} for e in events)
 for e in events:assert all(set(s)<={'order','attempt','player_position','shot','result'} for s in e['shot_sequence'])
 for name in ('A_events_text','B_events_video'):(R/name).mkdir(exist_ok=False)
 (R/'model_inputs').mkdir(exist_ok=False)
 records=[];errors=[];mf=ef=monitor=None;started=time.perf_counter();gen={'do_sample':False,'max_new_tokens':256,'repetition_penalty':1.0,'use_cache':True}
 def save():
  p=R/'results.tmp.json';p.write_text(json.dumps({'experiment_type':'ORACLE_EVENTS_PROVIDED_NOT_VIDEO_ONLY','config':cfg,'generation':gen,'records':records,'errors':errors},ensure_ascii=False,indent=2));p.replace(R/'results.json')
 try:
  assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(),'Other GPU compute process'
  mf=(R/'gpu-samples.csv').open('x');ef=(R/'gpu-monitor.stderr.log').open('x');monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],stdout=mf,stderr=ef)
  import torch,numpy as np,bitsandbytes as bnb
  from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
  sys.path.insert(0,(_WS + '/LLM/Tennis_VLM_Final'));import forehand_vlm as core
  torch.set_num_threads(2);torch.manual_seed(cfg['seed']);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False);assert torch.cuda.mem_get_info()[0]>8*1024**3
  proc=AutoProcessor.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False)
  quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['model.visual','lm_head'])
  print('LOADING pinned Oracle4B',flush=True)
  model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.config.text_config.use_cache=True
  assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules());assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
  actual={'model':cfg['model'],'revision':cfg['revision'],'GPU':torch.cuda.get_device_name(0),'CUDA':torch.version.cuda,'nf4_linear':sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules()),'visual_dtype':sorted({str(p.dtype) for p in model.model.visual.parameters()}),'attention':model.config.text_config._attn_implementation,'generation_config_inherited':model.generation_config.to_dict(),'packages':{n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','bitsandbytes','accelerate','opencv-python','numpy','Pillow')}}
  (R/'loaded_model.json').write_text(json.dumps(actual,ensure_ascii=False,indent=2))
  for event in events:
   cid=event['clip_id'];row=manifest[cid];event_text=render_event(event);text=common+event_text
   assert cid not in text
   (R/'model_inputs'/(cid+'.txt')).write_text(text)
   for cond in ('A_events_text','B_events_video'):
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip().splitlines();assert all(int(p)==os.getpid() for p in active if p.strip()),'Other GPU compute process appeared'
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();offset=(R/'gpu-samples.csv').stat().st_size;t=time.perf_counter();arr=pixels=None;media=None;diag=None
    if cond=='A_events_text':
     messages=[{'role':'user','content':[{'type':'text','text':text}]}];templ=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True);batch=dict(proc.tokenizer(templ,return_tensors='pt',add_special_tokens=False));assert not any('pixel' in k or 'video' in k for k in batch)
    else:
     arr=np.load(row['pixels_path'],allow_pickle=False);assert hashlib.sha256(arr.tobytes()).hexdigest()==row['sampled_rgb_sha256'];pixels=torch.from_numpy(arr)
     meta=core.VideoMetadata(total_num_frames=row['source_frame_count'],fps=row['source_fps'],duration=row['duration_seconds'],frames_indices=row['source_indices']);info={k:row[k] for k in ('source_indices','source_fps','width','height','sampled_rgb_sha256','sample_times_seconds','max_sample_gap_seconds')};core.sample_video=lambda *a,**kw:(pixels,meta,dict(info))
     batch,media=core.encode_video(proc,(Path(row['video_path']),text,''),64,448);assert media['video_tokens']==3584;pv=batch['pixel_values_videos'].contiguous();diag={'encoded_pixel_sha256':hashlib.sha256(pv.view(torch.uint8).numpy().tobytes()).hexdigest()};pv=None
     messages=[{'role':'user','content':[{'type':'video'},{'type':'text','text':text}]}]
    assert 'labels' not in batch;prefix=batch['input_ids'][0].tolist();assert proc.decode(prefix,skip_special_tokens=False,clean_up_tokenization_spaces=False).endswith('<|im_start|>assistant\n');description={k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in batch.items()}
    batch={k:v.to('cuda:0') for k,v in batch.items()};torch.cuda.synchronize();prep=time.perf_counter()-t;t=time.perf_counter();print('GENERATE',cid,cond,'input',len(prefix),flush=True)
    with torch.inference_mode():ids=model.generate(**batch,**gen)
    torch.cuda.synchronize();seconds=time.perf_counter()-t;assert torch.equal(ids[0,:len(prefix)],batch['input_ids'][0]);new=ids[0,len(prefix):];answer=proc.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False);raw=proc.decode(new,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos];last=int(new[-1]) if len(new) else None;stats={'generated_tokens':len(new),'last_token_id':last,'eos_token_ids':eos,'ended_with_eos':last in eos,'reached_token_limit':len(new)>=gen['max_new_tokens'],'finish_reason':'eos' if last in eos else ('token_limit' if len(new)>=gen['max_new_tokens'] else 'other')}
    mem={'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'torch_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
    with (R/'gpu-samples.csv').open('rb') as f:f.seek(offset);lines=f.read().decode().splitlines()
    vals=[]
    for line in lines:
     try:vals.append(int(line.split(',')[1]))
     except (ValueError,IndexError):pass
    mem['sampled_device_peak_mib']=max(vals) if vals else None
    rec={'experiment_type':'ORACLE_EVENTS_PROVIDED_NOT_VIDEO_ONLY','clip_id':cid,'condition':cond,'execution_status':'completed','provided_events':event,'event_text':event_text,'input_text':text,'input_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'messages':messages,'text_only':cond=='A_events_text','media':media,'input_diagnostics':diag,'batch':description,'input_tokens':len(prefix),'input_token_ids':prefix,'generated_token_ids':new.tolist(),'prefix_trim_verified':True,'output':answer,'raw_with_special_tokens':raw,'generation_settings':gen,'generation_stats':stats,'preprocess_seconds':prep,'generation_seconds':seconds,'memory':mem,'nonempty_check':validate_output(answer,'natural_language'),'natural_language_checks':inspect_natural(answer,stats,require_short_commentary=True)}
    records.append(rec)
    with (R/'predictions.jsonl').open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    (R/cond/(cid+'.txt')).write_text(answer);(R/cond/(cid+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2));save();print('DONE',cid,cond,stats['generated_tokens'],stats['finish_reason'],flush=True)
    batch=ids=new=arr=pixels=None;torch.cuda.empty_cache()
 except Exception as e:
  errors.append({'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
 finally:
  if monitor:monitor.terminate();monitor.wait(timeout=10)
  if mf:mf.close()
  if ef:ef.close()
  save();(R/'elapsed.json').write_text(json.dumps({'seconds':time.perf_counter()-started}))
 return 1 if errors else 0
if __name__=='__main__':raise SystemExit(main())
