"""Sequential diagnostic probes; no gold data imported, no model downloads."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time,traceback
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R))
from output_validation import validate_output

def main():
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['A','B','C']);phase=ap.parse_args().phase
 assert (R/'cpu_existing_analysis.json').is_file() and (R/'cpu_video_input_verification.json').is_file()
 if phase=='B':assert json.loads((R/'gate_A.json').read_text())['continue_to_B'] is True
 if phase=='C':assert json.loads((R/'gate_B.json').read_text())['continue_to_C'] is True
 out=R/('probe_'+phase);out.mkdir(exist_ok=False);cfg=json.loads((R/'inference-config.json').read_text());plan=json.loads((R/'diagnostic-plan.json').read_text());records=[];errors=[]
 def save():
  tmp=out/'results.tmp.json';tmp.write_text(json.dumps({'phase':phase,'purpose':'Pipeline diagnostic, excluded from model performance evaluation','records':records,'errors':errors},ensure_ascii=False,indent=2));tmp.replace(out/'results.json')
 monitor=mf=ef=None;torch=None
 try:
  assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(),'Other GPU compute process'
  mf=(out/'gpu-samples.csv').open('x');ef=(out/'gpu-monitor.stderr.log').open('x');monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits','--loop-ms=200'],stdout=mf,stderr=ef)
  import torch,numpy as np,bitsandbytes as bnb
  from PIL import Image
  from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
  sys.path.insert(0,(_WS + '/LLM/Tennis_VLM_Final'));import forehand_vlm as core
  torch.set_num_threads(2);torch.manual_seed(42);assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>8*1024**3
  proc=AutoProcessor.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False)
  quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['model.visual','lm_head'])
  model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa');model.eval();model.config.text_config.use_cache=True
  assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules())
  visual_events=[]
  def summarise_tensor(t):return {'shape':list(t.shape),'dtype':str(t.dtype),'finite':bool(torch.isfinite(t).all()),'std':float(t.float().std()) if t.numel()>1 else None}
  def hook(module,args,output):
   item={'input':summarise_tensor(args[0]) if args and isinstance(args[0],torch.Tensor) else None,'output_type':type(output).__name__}
   if isinstance(output,torch.Tensor):item['output']=summarise_tensor(output)
   else:
    for key in ('last_hidden_state','pooler_output'):
     v=getattr(output,key,None)
     if isinstance(v,torch.Tensor):item[key]=summarise_tensor(v)
   visual_events.append(item)
  handle=model.model.visual.register_forward_hook(hook)
  metadata={'model':cfg['model'],'revision':cfg['revision'],'nf4_linear':sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules()),'visual_dtype':sorted({str(p.dtype) for p in model.model.visual.parameters()}),'attention':model.config.text_config._attn_implementation,'inherited_generation_config':model.generation_config.to_dict(),'device':torch.cuda.get_device_name(0)}
  (out/'loaded_model.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
  def check_gpu():
   active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip().splitlines()
   assert all(int(x.strip())==os.getpid() for x in active if x.strip()),'Other GPU compute process appeared'
  def run(name,batch,messages,rendered,cap,kind,extra=None):
   check_gpu();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start_vis=len(visual_events);offset=(out/'gpu-samples.csv').stat().st_size
   desc={k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in batch.items()};prefix=batch['input_ids'][0].tolist();decoded_prompt=proc.decode(prefix,skip_special_tokens=False,clean_up_tokenization_spaces=False)
   assert decoded_prompt.endswith('<|im_start|>assistant\n')
   batch={k:v.to('cuda:0') for k,v in batch.items()};torch.cuda.synchronize();t=time.perf_counter()
   with torch.inference_mode():ids=model.generate(**batch,do_sample=False,max_new_tokens=cap,use_cache=True)
   torch.cuda.synchronize();seconds=time.perf_counter()-t
   assert torch.equal(ids[0,:len(prefix)],batch['input_ids'][0]),'Generated prefix differs: unsafe trimming'
   new=ids[0,len(prefix):];raw_special=proc.decode(new,skip_special_tokens=False,clean_up_tokenization_spaces=False);text=proc.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False)
   eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos];end=int(new[-1]) if len(new) else None;stat={'generated_tokens':len(new),'last_token_id':end,'eos_token_ids':eos,'ended_with_eos':end in eos,'reached_token_limit':len(new)>=cap,'finish_reason':'eos' if end in eos else ('token_limit' if len(new)>=cap else 'other')}
   mem={'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'torch_peak_reserved_bytes':torch.cuda.max_memory_reserved()}
   with (out/'gpu-samples.csv').open('rb') as f:f.seek(offset);lines=f.read().decode().splitlines()
   values=[]
   for line in lines:
    try:values.append(int(line.split(',')[1]))
    except (ValueError,IndexError):pass
   mem['sampled_device_peak_mib']=max(values) if values else None
   record={'name':name,'phase':phase,'messages':messages,'rendered_prompt_before_multimodal_expansion':rendered,'decoded_full_input':decoded_prompt,'input_tokens':len(prefix),'input_token_ids':prefix,'generated_token_ids':new.tolist(),'decoded_raw_with_special_tokens':raw_special,'output':text,'prefix_trimming_verified':True,'batch':desc,'generation_settings':{'do_sample':False,'max_new_tokens':cap,'use_cache':True,'seed':42},'generation_stats':stat,'generation_seconds':seconds,'memory':mem,'validation':validate_output(text,kind),'visual_forward_calls':visual_events[start_vis:],'extra':extra}
   records.append(record)
   with (out/'predictions.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
   (out/(name+'.txt')).write_text(text+'\n');save();print(name,stat,json.dumps(text,ensure_ascii=False),flush=True)
   del ids,new,batch
   torch.cuda.empty_cache();return record
  if phase=='A':
   fixture={'server_position':'판단불가','observed_shots':[{'t':None,'actor':'아래쪽','shot':'백핸드'},{'t':None,'actor':'위쪽','shot':'로브'}],'last_shot':{'t':None,'actor':'위쪽','shot':'로브'},'finish_type':'판단불가','point_winner':'판단불가','confirmed_rally_shot_count':None,'uncertainty':'공의 낙점과 포인트 결과는 확인되지 않음'}
   (out/'fictional_observation.json').write_text(json.dumps(fixture,ensure_ascii=False,indent=2));data=json.dumps(fixture,ensure_ascii=False)
   old=(Path(plan['recent'])/'stage2_prompt.txt').read_text()+data
   simple='다음은 실제 경기와 관계없이 사람이 만든 가상의 테니스 관찰입니다. 이 내용만 이용해 자연스러운 한국어 중계 두 문장을 쓰세요. JSON은 출력하지 마세요. 관찰되지 않은 결과나 타구를 추가하지 말고, 결과를 모른다는 점을 문장으로 밝혀 주세요.\n'+data
   for name,text,kind in [('fiction_old_schema',old,'stage2'),('fiction_plain_commentary',simple,'natural_language')]:
    messages=[{'role':'user','content':[{'type':'text','text':text}]}];templ=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True);batch=dict(proc.tokenizer(templ,return_tensors='pt',add_special_tokens=False));assert not any('pixel' in k for k in batch)
    run(name,batch,messages,templ,256,kind,{'fixture':'fictional_observation.json','performance_evaluation_excluded':True})
  elif phase=='B':
   selected=json.loads((R/'selected_frames.json').read_text());images=[Image.open(x['image_path']).convert('RGB') for x in selected]
   text='두 사진에 보이는 경기 종목, 코트와 선수들의 모습을 각각 간단히 설명하세요. 득점이나 포인트 종료 결과는 판단하지 마세요. 한국어로 짧게 답하세요.'
   messages=[{'role':'user','content':[{'type':'image'} for _ in images]+[{'type':'text','text':text}]}];templ=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
   batch=dict(proc(text=[templ],images=images,do_resize=False,return_tensors='pt'));tok=proc.tokenizer.convert_tokens_to_ids('<|image_pad|>');count=int((batch['input_ids']==tok).sum());expected=int(batch['image_grid_thw'].prod(dim=1).sum())//proc.image_processor.merge_size**2;assert count==expected and count>0
   run('two_existing_frames',batch,messages,templ,192,'natural_language',{'selected_frames':selected,'image_pad_count':count,'expected_image_tokens':expected})
  else:
   rows=[json.loads(s) for s in (R/'input-manifest.jsonl').read_text().splitlines()];prompt=(R/'video_test_prompt.txt').read_text()
   for row in rows:
    if row['clip_id'] not in ('M03_P04','M04_P03'):continue
    arr=np.load(row['pixels_path'],allow_pickle=False);assert hashlib.sha256(arr.tobytes()).hexdigest()==row['sampled_rgb_sha256'];pixels=torch.from_numpy(arr);meta=core.VideoMetadata(total_num_frames=row['source_frame_count'],fps=row['source_fps'],duration=row['duration_seconds'],frames_indices=row['source_indices']);info={k:row[k] for k in ('source_indices','source_fps','width','height','sampled_rgb_sha256','sample_times_seconds','max_sample_gap_seconds')};core.sample_video=lambda *a,**kw:(pixels,meta,dict(info));batch,media=core.encode_video(proc,(Path(row['video_path']),prompt,''),64,448)
    messages=[{'role':'user','content':[{'type':'video'},{'type':'text','text':prompt}]}];templ=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    run(row['clip_id'],batch,messages,templ,256,'natural_language',media)
    arr=pixels=batch=None;torch.cuda.empty_cache()
  handle.remove()
 except Exception as error:
  errors.append({'type':type(error).__name__,'error':str(error),'traceback':traceback.format_exc()});print(traceback.format_exc(),flush=True)
 finally:
  if monitor:monitor.terminate();monitor.wait(timeout=10)
  if mf:mf.close()
  if ef:ef.close()
  save()
 return 1 if errors else 0
if __name__=='__main__':raise SystemExit(main())
