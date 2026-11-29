"""Two clips only, exact requested natural-language prompts. No gold reads."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import argparse,hashlib,importlib.metadata,json,os,subprocess,sys,time,traceback
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from natural_language_checks import inspect_natural
from output_validation import validate_output

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--condition',default='G0_existing_greedy',choices=['G0_existing_greedy','G1_repeat_control']);args=ap.parse_args()
 cfg=json.loads((R/'inference-config.json').read_text());prompts=json.loads((R/'prompts.json').read_text());rows=[json.loads(s) for s in (R/'input-manifest.jsonl').read_text().splitlines()]
 assert len(rows)==2 and {r['clip_id'] for r in rows}=={'M03_P04','M04_P03'}
 allowed={'clip_id','video_path','video_sha256','frames','max_side','source_frame_count','source_fps','duration_seconds','source_width','source_height','width','height','source_indices','sample_times_seconds','max_sample_gap_seconds','sampled_rgb_sha256','pixels_path','frame_sheet','preparation_seconds'};assert all(set(r)<=allowed for r in rows)
 out=R/args.condition;out.mkdir(exist_ok=False)
 for stage in prompts:(out/stage).mkdir()
 gen={'do_sample':False,'max_new_tokens':cfg['max_new_tokens'],'use_cache':True,'repetition_penalty':1.0}
 if args.condition=='G1_repeat_control':
  assert (R/'G0_existing_greedy/results.json').exists();gen.update(repetition_penalty=1.1,no_repeat_ngram_size=4)
 records=[];errors=[];monitor=mf=ef=None;model=None;started=time.perf_counter()
 def save():
  p=out/'results.tmp.json';p.write_text(json.dumps({'condition':args.condition,'scope':'two clips only','config':cfg,'generation_overrides':gen,'records':records,'errors':errors},ensure_ascii=False,indent=2));p.replace(out/'results.json')
 try:
  assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(),'Other GPU compute process'
  mf=(out/'gpu-samples.csv').open('x');ef=(out/'gpu-monitor.stderr.log').open('x');monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],stdout=mf,stderr=ef)
  import torch,numpy as np,bitsandbytes as bnb
  from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
  sys.path.insert(0,(_WS + '/LLM/Tennis_VLM_Final'));import forehand_vlm as core
  torch.set_num_threads(2);torch.manual_seed(cfg['seed']);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False);assert torch.cuda.mem_get_info()[0]>8*1024**3
  proc=AutoProcessor.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False)
  quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['model.visual','lm_head'])
  print('LOADING',args.condition,flush=True)
  model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.config.text_config.use_cache=True
  assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules());assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
  actual={'model':cfg['model'],'revision':cfg['revision'],'nf4_linear_layers':sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules()),'visual_dtype':sorted({str(p.dtype) for p in model.model.visual.parameters()}),'attention':model.config.text_config._attn_implementation,'GPU':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'inherited_generation_config':model.generation_config.to_dict(),'processor_config':proc.video_processor.to_dict(),'packages':{n:importlib.metadata.version(n) for n in ('torch','torchvision','transformers','bitsandbytes','accelerate','opencv-python','numpy','Pillow')}}
  (out/'loaded_model.json').write_text(json.dumps(actual,ensure_ascii=False,indent=2))
  def run(row,stage,observation=None):
   active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip().splitlines();assert all(int(x)==os.getpid() for x in active if x.strip()),'Other GPU compute process appeared'
   torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();offset=(out/'gpu-samples.csv').stat().st_size;t=time.perf_counter();array=pixels=None;info={}
   instruction=prompts[stage];text=instruction if observation is None else instruction+'\n\n'+observation
   if stage!='B_commentary':
    array=np.load(row['pixels_path'],allow_pickle=False);assert hashlib.sha256(array.tobytes()).hexdigest()==row['sampled_rgb_sha256'];pixels=torch.from_numpy(array)
    meta=core.VideoMetadata(total_num_frames=row['source_frame_count'],fps=row['source_fps'],duration=row['duration_seconds'],frames_indices=row['source_indices']);info={k:row[k] for k in ('source_indices','source_fps','width','height','sampled_rgb_sha256','sample_times_seconds','max_sample_gap_seconds')}
    core.sample_video=lambda *a,**kw:(pixels,meta,dict(info));batch,media=core.encode_video(proc,(Path(row['video_path']),text,''),64,448)
    pv=batch['pixel_values_videos'].contiguous();info['encoded_pixel_sha256']=hashlib.sha256(pv.view(torch.uint8).numpy().tobytes()).hexdigest();pv=None
    messages=[{'role':'user','content':[{'type':'video'},{'type':'text','text':text}]}]
    assert media['video_tokens']==3584
   else:
    assert observation is not None
    messages=[{'role':'user','content':[{'type':'text','text':text}]}];templ=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True);batch=dict(proc.tokenizer(templ,return_tensors='pt',add_special_tokens=False));media=None
    assert set(batch)<={'input_ids','attention_mask','token_type_ids'}
   assert 'labels' not in batch;prefix=batch['input_ids'][0].tolist();assert proc.decode(prefix,skip_special_tokens=False,clean_up_tokenization_spaces=False).endswith('<|im_start|>assistant\n');desc={k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in batch.items()}
   batch={k:v.to('cuda:0') for k,v in batch.items()};torch.cuda.synchronize();prep=time.perf_counter()-t;t=time.perf_counter();print('GENERATE',args.condition,row['clip_id'],stage,'input',len(prefix),flush=True)
   with torch.inference_mode():ids=model.generate(**batch,**gen)
   torch.cuda.synchronize();seconds=time.perf_counter()-t;assert torch.equal(ids[0,:len(prefix)],batch['input_ids'][0]);new=ids[0,len(prefix):];answer=proc.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False);raw=proc.decode(new,skip_special_tokens=False,clean_up_tokenization_spaces=False)
   eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos];last=int(new[-1]) if len(new) else None;stats={'generated_tokens':len(new),'last_token_id':last,'eos_token_ids':eos,'ended_with_eos':last in eos,'reached_token_limit':len(new)>=gen['max_new_tokens'],'finish_reason':'eos' if last in eos else ('token_limit' if len(new)>=gen['max_new_tokens'] else 'other')}
   mem={'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'torch_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
   with (out/'gpu-samples.csv').open('rb') as f:f.seek(offset);lines=f.read().decode().splitlines()
   vals=[]
   for line in lines:
    try:vals.append(int(line.split(',')[1]))
    except (ValueError,IndexError):pass
   mem['sampled_device_peak_mib']=max(vals) if vals else None
   record={'condition':args.condition,'clip_id':row['clip_id'],'stage':stage,'execution_status':'completed','instruction':instruction,'input_text':text,'messages':messages,'input_observation_raw':observation,'input_observation_sha256':hashlib.sha256(observation.encode()).hexdigest() if observation is not None else None,'text_only_input':stage=='B_commentary','media':media,'input_diagnostics':info,'batch':desc,'input_tokens':len(prefix),'input_token_ids':prefix,'generated_token_ids':new.tolist(),'prefix_trim_verified':True,'output':answer,'raw_with_special_tokens':raw,'generation_settings':gen,'generation_stats':stats,'preprocess_seconds':prep,'generation_seconds':seconds,'memory':mem,'nonempty_check':validate_output(answer,'natural_language'),'natural_language_checks':inspect_natural(answer,stats,require_short_commentary=stage!='B_observation')}
   records.append(record)
   with (out/'predictions.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
   (out/stage/(row['clip_id']+'.txt')).write_text(answer)
   (out/stage/(row['clip_id']+'.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2));save();print('DONE',row['clip_id'],stage,stats['generated_tokens'],stats['finish_reason'],flush=True)
   batch=ids=new=array=pixels=None;torch.cuda.empty_cache();return answer
  for row in rows:
   run(row,'A_direct');obs=run(row,'B_observation');run(row,'B_commentary',obs)
 except Exception as error:
  errors.append({'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
 finally:
  if monitor:monitor.terminate();monitor.wait(timeout=10)
  if mf:mf.close()
  if ef:ef.close()
  save();(out/'elapsed.json').write_text(json.dumps({'seconds':time.perf_counter()-started}))
 return 1 if errors else 0
if __name__=='__main__':raise SystemExit(main())
