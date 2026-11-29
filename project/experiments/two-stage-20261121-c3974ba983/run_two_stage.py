"""Offline two-stage inference. Never reads gold or baseline outputs."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import hashlib,importlib.metadata,json,os,subprocess,sys,time,traceback
R=Path(__file__).resolve().parent
def parse(text):
 start=text.find('{')
 if start<0:return None,'No root JSON'
 try:
  v,end=json.JSONDecoder().raw_decode(text[start:])
  return (v,None) if isinstance(v,dict) else (None,'Not an object')
 except json.JSONDecodeError as e:return None,str(e)
def main():
 cfg=json.loads((R/'inference-config.json').read_text());rows=[json.loads(s) for s in (R/'input-manifest.jsonl').read_text().splitlines()]
 allowed={'clip_id','video_path','video_sha256','frames','max_side','source_frame_count','source_fps','duration_seconds','source_width','source_height','width','height','source_indices','sample_times_seconds','max_sample_gap_seconds','sampled_rgb_sha256','pixels_path','frame_sheet','preparation_seconds'}
 assert len(rows)==18 and all(set(r)<=allowed for r in rows)
 prompts={s:(R/(s+'_prompt.txt')).read_text() for s in ('stage1','stage2')}
 assert all(not any(r['clip_id'] in p for r in rows) for p in prompts.values())
 for stage in prompts:(R/stage).mkdir(exist_ok=False)
 results={s:{'mode':s,'status':'running','config':cfg,'prompt':prompts[s],'prompt_sha256':hashlib.sha256(prompts[s].encode()).hexdigest(),'records':[],'errors':[]} for s in prompts}
 def save(stage):
  tmp=R/stage/'results.tmp.json';tmp.write_text(json.dumps(results[stage],ensure_ascii=False,indent=2));tmp.replace(R/stage/'results.json')
 def finish(stage,record):
  record['mode']=stage;results[stage]['records'].append(record)
  with (R/stage/'predictions.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
  with (R/stage/(record['clip_id']+'.json')).open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2)
  if record.get('output') is not None:
   with (R/stage/(record['clip_id']+'.txt')).open('x') as f:f.write(record['output']+'\n')
  save(stage)
 monitor=mf=errfile=None;started=time.perf_counter();torch=None
 try:
  assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(),'Other GPU compute process'
  mf=(R/'gpu-samples.csv').open('x');errfile=(R/'gpu-monitor.stderr.log').open('x')
  monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],stdout=mf,stderr=errfile)
  import torch,numpy as np,bitsandbytes as bnb
  from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
  sys.path.insert(0,(_WS + '/LLM/Tennis_VLM_Final'));import forehand_vlm as core
  torch.set_num_threads(2);torch.manual_seed(cfg['seed'])
  assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
  assert torch.cuda.mem_get_info()[0]>8*1024**3
  print('LOADING one NF4 model for both stages',flush=True);load=time.perf_counter()
  proc=AutoProcessor.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False)
  quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['model.visual','lm_head'])
  model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.config.text_config.use_cache=True;torch.cuda.synchronize()
  assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules())
  assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
  env={'model_load_seconds':time.perf_counter()-load,'packages':{n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','bitsandbytes','accelerate','opencv-python','numpy','Pillow')},'actual_model':{'nf4_linear_layers':sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules()),'visual_dtype':sorted({str(p.dtype) for p in model.model.visual.parameters()}),'attention':model.config.text_config._attn_implementation,'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda},'generation_config_inherited':model.generation_config.to_dict(),'processor_config':proc.video_processor.to_dict()}
  for stage in results:results[stage].update(env);save(stage)
  def check_gpu():
   pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip().splitlines()
   if any(int(x.strip())!=os.getpid() for x in pids if x.strip()):raise RuntimeError('Other GPU compute process appeared')
  def generate(batch,cap):
   torch.cuda.synchronize();t=time.perf_counter();answer,stats=core.generate(model,proc,batch,cap,with_stats=True);torch.cuda.synchronize()
   assert answer.strip()
   return answer,stats,time.perf_counter()-t
  def memory(offset):
   mem={'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'free_bytes_after':torch.cuda.mem_get_info()[0]}
   with (R/'gpu-samples.csv').open('rb') as f:f.seek(offset);lines=f.read().decode().splitlines()
   values=[]
   for line in lines:
    try:values.append((int(line.split(',')[1]),int(line.split(',')[2])))
    except (ValueError,IndexError):pass
   if values:mem.update(sampled_device_peak_mib=max(x[0] for x in values),sampled_min_free_mib=min(x[1] for x in values))
   return mem
  stopped=False
  for number,row in enumerate(rows,1):
   cid=row['clip_id'];obs=None
   for stage in ('stage1','stage2'):
    batch=pixels=array=None
    record={'clip_id':cid,'status':'running','prompt_sha256':results[stage]['prompt_sha256']}
    if stopped or (stage=='stage2' and obs is None):
     record.update(status='not_attempted',error='GPU/resource stop' if stopped else 'No stage1 model output');finish(stage,record);continue
    try:
     check_gpu();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();offset=(R/'gpu-samples.csv').stat().st_size;t=time.perf_counter()
     if stage=='stage1':
      array=np.load(row['pixels_path'],allow_pickle=False);assert hashlib.sha256(array.tobytes()).hexdigest()==row['sampled_rgb_sha256']
      pixels=torch.from_numpy(array);meta=core.VideoMetadata(total_num_frames=row['source_frame_count'],fps=row['source_fps'],duration=row['duration_seconds'],frames_indices=row['source_indices'])
      info={k:row[k] for k in ('source_indices','source_fps','width','height','sampled_rgb_sha256','sample_times_seconds','max_sample_gap_seconds')}
      core.sample_video=lambda *args,**kw:(pixels,meta,dict(info))
      batch,media=core.encode_video(proc,(Path(row['video_path']),prompts[stage],''),cfg['frames'],cfg['max_side'])
      assert 'labels' not in batch and media['prompt']==prompts[stage]
      pv=batch['pixel_values_videos'].contiguous();diag={'pixel_tensor_sha256':hashlib.sha256(pv.view(torch.uint8).numpy().tobytes()).hexdigest(),'pixel_shape':list(pv.shape),'pixel_min':float(pv.min()),'pixel_max':float(pv.max())};pv=None
      record.update(video_path=row['video_path'],video_sha256=row['video_sha256'],frames=64,max_side=448,media=media,input_diagnostics=diag,frame_sheet=row['frame_sheet'])
     else:
      text=prompts[stage]+obs
      messages=[{'role':'user','content':[{'type':'text','text':text}]}]
      templ=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
      batch=dict(proc.tokenizer(templ,return_tensors='pt',add_special_tokens=False))
      assert set(batch)<= {'input_ids','attention_mask','token_type_ids'} and not any('pixel' in k or 'video' in k for k in batch)
      record.update(input_observation_raw=obs,input_observation_sha256=hashlib.sha256(obs.encode()).hexdigest(),input_text=text,text_only_input=True,batch_keys=list(batch))
     assert batch['input_ids'].shape[-1]<6500
     record['input_tokens']=int(batch['input_ids'].shape[-1]);batch={k:v.to('cuda:0') for k,v in batch.items()};torch.cuda.synchronize();record['preprocess_seconds']=time.perf_counter()-t
     cap=cfg[stage+'_max_new_tokens'];print(number,'/18',stage,cid,'GENERATE',record['input_tokens'],'cap',cap,flush=True)
     answer,stats,seconds=generate(batch,cap);parsed,error=parse(answer)
     record.update(status='success',output=answer,parsed_output=parsed,parse_error=error,generation_stats=stats,generation_seconds=seconds,memory=memory(offset))
     if stage=='stage1':obs=answer
     print('DONE',stage,cid,stats['generated_tokens'],stats['finish_reason'],round(seconds,2),flush=True)
    except Exception as e:
     record.update(status='failed',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());results[stage]['errors'].append({'clip_id':cid,'error':str(e),'type':type(e).__name__});print(traceback.format_exc(),flush=True)
     if isinstance(e,torch.cuda.OutOfMemoryError) or 'compute process' in str(e):stopped=True
    finally:
     batch=pixels=array=None
     torch.cuda.empty_cache()
    finish(stage,record)
  for stage in results:results[stage]['status']='completed' if all(r['status']=='success' for r in results[stage]['records']) else 'partial'
 except Exception as e:
  for stage in results:results[stage]['status']='failed';results[stage]['errors'].append({'stage':'setup','error':str(e),'traceback':traceback.format_exc()})
  print(traceback.format_exc(),flush=True)
 finally:
  if monitor is not None:monitor.terminate();monitor.wait(timeout=10)
  if mf:mf.close()
  if errfile:errfile.close()
  for stage in results:results[stage]['elapsed_pipeline_seconds']=time.perf_counter()-started;save(stage)
 print('FINAL', {s:results[s]['status'] for s in results},flush=True)
 return 0 if all(results[s]['status']=='completed' for s in results) else 1
if __name__=='__main__':raise SystemExit(main())
