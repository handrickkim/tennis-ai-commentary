"""Offline matched-prompt video inference; this process never reads gold labels."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import argparse,hashlib,importlib.metadata,json,os,subprocess,sys,time,traceback

ROOT=Path(__file__).resolve().parent
def parse_output(text):
    start=text.find("{")
    if start<0:return None,"No root JSON object"
    try:
        parsed,end=json.JSONDecoder().raw_decode(text[start:])
        if not isinstance(parsed,dict):return None,"Not an object"
        return parsed,None
    except json.JSONDecodeError as error:return None,str(error)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--mode",choices=("A_uniform","B_endfocus"),required=True)
    args=parser.parse_args();out=ROOT/args.mode;out.mkdir(exist_ok=False)
    cfg=json.loads((ROOT/"inference-config.json").read_text())
    rows=[json.loads(line) for line in (ROOT/(args.mode+"-manifest.jsonl")).read_text().splitlines() if line.strip()]
    allowed={"clip_id","video_path","video_sha256","frames","max_side","source_frame_count","source_fps","duration_seconds","source_width","source_height","width","height","source_indices","sample_times_seconds","max_sample_gap_seconds","sampled_rgb_sha256","pixels_path","frame_sheet","preparation_seconds"}
    assert all(set(row)<=allowed for row in rows) and len(rows)==18
    prompt=(ROOT/"baseline_prompt.txt").read_text()
    assert not any(row["clip_id"] in prompt for row in rows)
    prompt_sha=hashlib.sha256(prompt.encode()).hexdigest()
    result={"status":"running","mode":args.mode,"config":cfg,"prompt":prompt,"prompt_sha256":prompt_sha,
      "input_policy":"Only frozen video frames, FPS/duration metadata and the same generic request for every clip; no gold file read, no answer labels.",
      "records":[],"errors":[]}
    monitor=mf=me=None;torch=None
    started=time.perf_counter()
    def save():
        temporary=out/"results.json.tmp";temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2));temporary.replace(out/"results.json")
    try:
        other=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip()
        if other:raise RuntimeError("Another compute process is using this GPU: "+other)
        mf=(out/"gpu-samples.csv").open("x");me=(out/"gpu-monitor.stderr.log").open("x")
        monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits","--loop-ms=200"],stdout=mf,stderr=me)
        import torch,bitsandbytes as bnb,numpy as np
        from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
        sys.path.insert(0,(_WS + "/LLM/Tennis_VLM_Final"));import forehand_vlm as core
        torch.set_num_threads(2);torch.manual_seed(cfg["seed"])
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        assert torch.cuda.mem_get_info()[0]>8*1024**3
        result["packages"]={n:importlib.metadata.version(n) for n in ("torch","torchvision","transformers","bitsandbytes","accelerate","opencv-python","numpy","Pillow")}
        print("LOADING",args.mode,flush=True);load_start=time.perf_counter()
        processor=AutoProcessor.from_pretrained(cfg["model"],revision=cfg["revision"],cache_dir=cfg["cache_dir"],local_files_only=True,trust_remote_code=False)
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=["model.visual","lm_head"])
        model=Qwen3VLForConditionalGeneration.from_pretrained(cfg["model"],revision=cfg["revision"],cache_dir=cfg["cache_dir"],local_files_only=True,trust_remote_code=False,quantization_config=quant,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
        model.eval();model.config.text_config.use_cache=True;torch.cuda.synchronize()
        result["model_load_seconds"]=time.perf_counter()-load_start
        result["generation_config_inherited"]=model.generation_config.to_dict()
        result["processor_config"]=processor.video_processor.to_dict()
        assert not any(isinstance(m,bnb.nn.Linear4bit) for m in model.model.visual.modules())
        assert {str(p.device) for p in model.parameters()}=={"cuda:0"}
        result["actual_model"]={"nf4_linear_layers":sum(isinstance(m,bnb.nn.Linear4bit) for m in model.modules()),"visual_dtype":sorted({str(p.dtype) for p in model.model.visual.parameters()}),"attention":model.config.text_config._attn_implementation,"gpu":torch.cuda.get_device_name(0),"cuda":torch.version.cuda}
        save()
        stop=False
        for number,row in enumerate(rows,1):
            cid=row["clip_id"];batch=pixels=None;record={"clip_id":cid,"mode":args.mode,"video_path":row["video_path"],"video_sha256":row["video_sha256"],"status":"running"}
            if stop:
                record.update(status="not_attempted",error="Stopped after GPU/resource failure")
            else:
                try:
                    active=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).strip().splitlines()
                    if any(x.strip() and int(x.strip())!=os.getpid() for x in active):raise RuntimeError("Another compute process appeared; aborting this run")
                    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                    sample_offset=(out/"gpu-samples.csv").stat().st_size
                    prep=time.perf_counter()
                    array=np.load(row["pixels_path"],allow_pickle=False)
                    assert hashlib.sha256(array.tobytes()).hexdigest()==row["sampled_rgb_sha256"]
                    pixels=torch.from_numpy(array)
                    metadata=core.VideoMetadata(total_num_frames=row["source_frame_count"],fps=row["source_fps"],duration=row["duration_seconds"],frames_indices=row["source_indices"])
                    info={k:row[k] for k in ("source_indices","source_fps","width","height","sampled_rgb_sha256","sample_times_seconds","max_sample_gap_seconds")}
                    core.sample_video=lambda *a,**kw:(pixels,metadata,dict(info))
                    batch,media=core.encode_video(processor,(Path(row["video_path"]),prompt,""),cfg["frames"],cfg["max_side"])
                    assert "labels" not in batch and media["prompt"]==prompt
                    assert int(batch["input_ids"].shape[-1])<6500
                    input_tokens=int(batch["input_ids"].shape[-1])
                    pv=batch["pixel_values_videos"].contiguous()
                    input_diagnostics={"pixel_tensor_shape":list(pv.shape),"pixel_tensor_dtype":str(pv.dtype),"pixel_tensor_sha256":hashlib.sha256(pv.view(torch.uint8).numpy().tobytes()).hexdigest(),"pixel_min":float(pv.min()),"pixel_max":float(pv.max()),"pixel_mean":float(pv.float().mean()),"input_ids_sha256":hashlib.sha256(batch["input_ids"].numpy().tobytes()).hexdigest()}
                    pv=None
                    batch={k:v.to("cuda:0") for k,v in batch.items()};torch.cuda.synchronize()
                    prep_seconds=time.perf_counter()-prep
                    print(f'{number}/18 GENERATE {cid} input_tokens={input_tokens}',flush=True)
                    t=time.perf_counter()
                    answer,stats=core.generate(model,processor,batch,cfg["max_new_tokens"],with_stats=True)
                    torch.cuda.synchronize();seconds=time.perf_counter()-t
                    assert answer.strip()
                    parsed,parse_error=parse_output(answer)
                    mem={"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"free_bytes_after":torch.cuda.mem_get_info()[0]}
                    with (out/"gpu-samples.csv").open("rb") as f:f.seek(sample_offset);sample_lines=f.read().decode().splitlines()
                    sampled=[]
                    for line in sample_lines:
                        try:sampled.append((int(line.split(",")[1]),int(line.split(",")[2])))
                        except (ValueError,IndexError):pass
                    if sampled:mem.update(sampled_device_peak_mib=max(v[0] for v in sampled),sampled_min_free_mib=min(v[1] for v in sampled))
                    record.update(status="success",frames=cfg["frames"],max_side=cfg["max_side"],input_tokens=input_tokens,media=media,
                      prompt_sha256=prompt_sha,output=answer,parsed_output=parsed,parse_error=parse_error,generation_stats=stats,
                      preprocess_seconds=prep_seconds,generation_seconds=seconds,memory=mem,frame_sheet=row["frame_sheet"],input_diagnostics=input_diagnostics)
                    (out/(cid+".txt")).write_text(answer+"\n")
                    print("DONE",cid,stats["generated_tokens"],stats["finish_reason"],round(seconds,2),flush=True)
                except Exception as error:
                    record.update(status="failed",error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
                    result["errors"].append({"clip_id":cid,"type":type(error).__name__,"error":str(error)})
                    print("FAILED",cid,traceback.format_exc(),flush=True)
                    if isinstance(error,torch.cuda.OutOfMemoryError) or "compute process" in str(error):stop=True
                finally:
                    batch=None;pixels=None
                    if torch is not None:torch.cuda.empty_cache()
            result["records"].append(record)
            with (out/"predictions.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(record,ensure_ascii=False)+"\n")
            with (out/(cid+".json")).open("x",encoding="utf-8") as f:json.dump(record,f,ensure_ascii=False,indent=2)
            save()
        successes=sum(r["status"]=="success" for r in result["records"])
        result["status"]="completed" if successes==18 else "partial"
    except Exception as error:
        result["status"]="failed";result["errors"].append({"stage":"load","type":type(error).__name__,"error":str(error),"traceback":traceback.format_exc()})
        print(traceback.format_exc(),flush=True)
    finally:
        if monitor is not None:monitor.terminate();monitor.wait(timeout=10)
        if mf:mf.close()
        if me:me.close()
        result["elapsed_seconds"]=time.perf_counter()-started
        save()
    print("FINAL",args.mode,result["status"],len(result["records"]),flush=True)
    return 0 if result["status"]=="completed" else 1
if __name__=="__main__":raise SystemExit(main())

