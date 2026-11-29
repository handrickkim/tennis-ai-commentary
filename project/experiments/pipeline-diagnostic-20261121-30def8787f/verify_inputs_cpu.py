_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import hashlib,json,re,shutil,sys
import numpy as np,torch
from PIL import Image
from transformers import AutoProcessor
R=Path(__file__).resolve().parent;plan=json.loads((R/'diagnostic-plan.json').read_text());recent=Path(plan['recent']);cfg=json.loads((R/'inference-config.json').read_text());rows=[json.loads(s) for s in (R/'input-manifest.jsonl').read_text().splitlines()]
assert not torch.cuda.is_initialized()
proc=AutoProcessor.from_pretrained(cfg['model'],revision=cfg['revision'],cache_dir=cfg['cache_dir'],local_files_only=True,trust_remote_code=False)
(R/'frame_sheets').mkdir();(R/'selected_frames').mkdir();(R/'cpu_encoded_inputs').mkdir()
metadata=[];selected=[]
for row in rows:
 a=np.load(row['pixels_path'],allow_pickle=False);cid=row['clip_id'];idx=row['source_indices'];fps=row['source_fps']
 assert a.dtype==np.uint8 and a.shape==(64,3,256,448)
 assert hashlib.sha256(a.tobytes()).hexdigest()==row['sampled_rgb_sha256']
 assert idx==sorted(set(idx)) and len(idx)==64 and idx==np.linspace(0,row['source_frame_count']-1,64).round().astype(int).tolist()
 assert np.allclose(row['sample_times_seconds'],np.array(idx)/fps)
 h=hashlib.sha256()
 with Path(row['video_path']).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 assert h.hexdigest()==row['video_sha256']
 dest=R/'frame_sheets'/(cid+'.jpg');shutil.copyfile(row['frame_sheet'],dest)
 rec={**row,'verified_array_dtype':str(a.dtype),'verified_array_shape':list(a.shape),'verified_contiguous':a.flags.c_contiguous,'RGB_min':int(a.min()),'RGB_max':int(a.max()),'unique_frame_hashes':len({hashlib.sha256(frame.tobytes()).hexdigest() for frame in a}),'verified_video_sha256':h.hexdigest(),'diagnostic_frame_sheet':str(dest),'no_video_reextraction':True}
 metadata.append(rec)
 if cid in ('M03_P04','M04_P03'):
  j=8;path=R/'selected_frames'/(cid+f'_sample{j:02d}_frame{idx[j]:04d}.png');rgb=np.ascontiguousarray(a[j].transpose(1,2,0));Image.fromarray(rgb).save(path)
  selected.append({'clip_id':cid,'sample_index':j,'source_frame_index':idx[j],'time_seconds':idx[j]/fps,'image_path':str(path),'RGB_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),'source_pixel_path':row['pixels_path'],'size':[448,256],'purpose':'Simple player/court image test only; no point outcome requested'})
with (R/'verified_frame_metadata.jsonl').open('x') as f:
 for row in metadata:f.write(json.dumps(row,ensure_ascii=False)+'\n')
(R/'selected_frames.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2))
# Rebuild existing stage2 input templates without loading a model.
source=json.loads((recent/'stage2/results.json').read_text())['records'];rolechecks=[]
for r in source:
 messages=[{'role':'user','content':[{'type':'text','text':r['input_text']}]}]
 templ=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
 batch=proc.tokenizer(templ,return_tensors='pt',add_special_tokens=False)
 decoded=proc.tokenizer.decode(batch['input_ids'][0],skip_special_tokens=False,clean_up_tokenization_spaces=False)
 c={'clip_id':r['clip_id'],'messages_roles':['user'],'assistant_generation_prefix':templ.endswith('<|im_start|>assistant\n'),'real_newline_after_role':'<|im_start|>user\n' in templ,'no_literal_backslash_n_for_roles':'<|im_start|>user'+chr(92)+'n' not in templ,'input_tokens':batch['input_ids'].shape[-1],'matches_saved_input_tokens':batch['input_ids'].shape[-1]==r['input_tokens'],'tokenizer_roundtrip_exact':decoded==templ,'no_pixel_keys':not any('pixel' in k for k in batch)}
 assert all(c[k] for k in ('assistant_generation_prefix','real_newline_after_role','no_literal_backslash_n_for_roles','matches_saved_input_tokens','tokenizer_roundtrip_exact','no_pixel_keys'))
 rolechecks.append(c)
 if r['clip_id']=='M04_P02':
  (R/'rendered_existing_stage2_prompt.txt').write_text(templ)
  (R/'rendered_existing_stage2_token_ids.json').write_text(json.dumps(batch['input_ids'][0].tolist()))
(R/'message_role_and_token_audit.json').write_text(json.dumps(rolechecks,ensure_ascii=False,indent=2))
# Explicit encoded video checks for requested C clips; frames are reused, never decoded anew.
sys.path.insert(0,(_WS + '/LLM/Tennis_VLM_Final'));import forehand_vlm as core
prompt='영상에서 서브하는 선수의 화면 위치, 명확히 구별되는 타구, 마지막으로 보이는 상황을 간단히 설명하세요. 종료 방식을 확인할 수 없으면 판단불가라고 하세요. 보이지 않는 정보는 추측하지 마세요.'
(R/'video_test_prompt.txt').write_text(prompt)
video_checks=[]
for row in rows:
 if row['clip_id'] not in ('M03_P04','M04_P03'):continue
 arr=np.load(row['pixels_path'],allow_pickle=False);pixels=torch.from_numpy(arr);meta=core.VideoMetadata(total_num_frames=row['source_frame_count'],fps=row['source_fps'],duration=row['duration_seconds'],frames_indices=row['source_indices']);info={k:row[k] for k in ('source_indices','source_fps','width','height','sampled_rgb_sha256','sample_times_seconds','max_sample_gap_seconds')}
 core.sample_video=lambda *a,**kw:(pixels,meta,dict(info));batch,media=core.encode_video(proc,(Path(row['video_path']),prompt,''),64,448)
 vid=proc.tokenizer.convert_tokens_to_ids('<|video_pad|>');img=proc.tokenizer.convert_tokens_to_ids('<|image_pad|>');ids=batch['input_ids'][0];pv=batch['pixel_values_videos'].contiguous();text=proc.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
 c={'clip_id':row['clip_id'],'tensor_devices':sorted({str(t.device) for t in batch.values()}),'batch':{k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in batch.items()},'video_grid_thw':media['video_grid_thw'],'video_tokens':int((ids==vid).sum()),'image_tokens':int((ids==img).sum()),'encoded_pixel_sha256':hashlib.sha256(pv.view(torch.uint8).numpy().tobytes()).hexdigest(),'normalized_min':float(pv.min()),'normalized_max':float(pv.max()),'source_fps':row['source_fps'],'source_frame_indices':row['source_indices'],'timestamp_labels':re.findall(r'<([0-9.]+) seconds>',text),'real_user_role':text.startswith('<|im_start|>user\n'),'assistant_generation_prefix':text.endswith('<|im_start|>assistant\n'),'sampling_and_resizing_disabled_inside_processor':True}
 assert c['video_grid_thw']==[32,16,28] and c['video_tokens']==3584 and c['image_tokens']==0 and c['tensor_devices']==['cpu'] and len(c['timestamp_labels'])==32
 original=json.loads((Path(plan['baseline'])/'A_uniform'/(row['clip_id']+'.json')).read_text())
 c['encoded_pixels_match_A']=c['encoded_pixel_sha256']==original['input_diagnostics']['pixel_tensor_sha256'];assert c['encoded_pixels_match_A']
 (R/'cpu_encoded_inputs'/(row['clip_id']+'.txt')).write_text(text)
 (R/'cpu_encoded_inputs'/(row['clip_id']+'.json')).write_text(json.dumps(c,ensure_ascii=False,indent=2));video_checks.append(c)
assert not torch.cuda.is_initialized()
result={'stage':'CPU verification complete before GPU tests','frames_verified18':len(metadata),'existing_frames_reused':True,'no_video_frames_reextracted':True,'actual_GPU_context_initialized':False,'role_roundtrip_checks18':len(rolechecks),'video_encodings_checked':video_checks,'official_comparison':{'message_role_user_and_assistant_prefix':'matches official usage','video_metadata_original_fps_frame_indices':'matches installed official processor timestamp API','normalized_RGB_uint8_once':'matches pinned config image_mean/std=0.5, range[-1,1]','patch_size16_merge2_factor32':'matches pinned config;448x256 valid','resize_disabled_after_manual_resize':'consistent with Qwen official preprocessed-tensor example'},'action_visibility_note':'Contact sheets and two exact-input PNGs are saved. Poses/serve/racket motion can be inspected; ball contact/bounce/net crossing are not guaranteed to be visible in uniform64 at448x256.'}
(R/'cpu_video_input_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='video_encodings_checked'},ensure_ascii=False))
