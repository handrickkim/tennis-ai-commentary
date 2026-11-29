_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import csv,hashlib,json,subprocess,sys
import torch
from transformers import AutoProcessor
root=Path((_WS + "/tennis-vlm-experiments/qwen3-vl-4b-video/20261117-231353"))
project=Path((_WS + "/LLM/Tennis_VLM_Final"))
pre=json.loads((root/"preflight.json").read_text())
chunks=[json.loads((root/folder/"test_generations.json").read_text()) for folder in ("first-video","remaining-videos")]
assert all(r["status"]=="completed" for r in chunks)
pairs=[p for chunk in chunks for p in chunk["pairs"]]
assert len(pairs)==3 and len({p["video"] for p in pairs})==3
sys.path.insert(0,str(project))
import forehand_vlm as core
torch.set_num_threads(2)
processor=AutoProcessor.from_pretrained(pre["model_id"],revision=pre["revision"],cache_dir=pre["cache_dir"],local_files_only=True,trust_remote_code=False)
records={p.name:(p,(root/"prompt.txt").read_text().strip(),answer) for p,_,answer in core.load_split(project/"sft_data","test",project/"videos")}
audit=[]
for pair in pairs:
    batch,media=core.encode_video(processor,records[pair["video"]],8,320)
    assert media["sampled_rgb_sha256"]==pair["media"]["sampled_rgb_sha256"]
    n=int(batch["input_ids"].shape[-1])
    detail={"video":pair["video"],"input_tokens":n,"video_tokens":media["video_tokens"],"source":"Post-run CPU re-encoding with identical processor revision, prompt and verified RGB hash; no second GPU inference","sampled_rgb_sha256":media["sampled_rgb_sha256"]}
    pair["input_tokens"]=n
    pair["input_tokens_source"]=detail["source"]
    audit.append(detail)
with (root/"input-token-audit.json").open("x") as f: json.dump(audit,f,ensure_ascii=False,indent=2)
combined={"status":"completed","settings":chunks[0]["settings"],"packages":chunks[0]["packages"],"pairs":pairs,"execution_phases":[{"directory":folder,"load_seconds":chunk["load_seconds"],"load_memory":chunk["load_memory"],"actual_model":chunk["actual_model"]} for folder,chunk in zip(("first-video","remaining-videos"),chunks)],"errors":[],"interpretation":"Exploratory base-only 4B inference. No 2B inference, LoRA, fine-tuning, independent evaluation or accuracy score was performed."}
with (root/"test_generations.json").open("x") as f: json.dump(combined,f,ensure_ascii=False,indent=2)
metrics=[]
metadata={v["video"]:v for v in pre["videos"]}
for pair in pairs:
    m=pair["measurements"]["base"]; s=pair["generation_stats"]["base"]; v=metadata[pair["video"]]; checks=pair["format_checks"]["base"]
    metrics.append({"video":pair["video"],"duration_seconds_frame_count_over_fps":v["duration_frame_count_over_fps_seconds"],"source_width":v["width"],"source_height":v["height"],"source_fps":v["fps"],"input_tokens":pair["input_tokens"],"video_tokens":pair["media"]["video_tokens"],"generated_tokens":s["generated_tokens"],"finish_reason":s["finish_reason"],"generation_seconds":m["generation_seconds"],"preprocess_seconds":m["preprocess_and_transfer_seconds"],"torch_peak_allocated_gib":m["peak_allocated_bytes"]/1024**3,"torch_peak_reserved_gib":m["peak_reserved_bytes"]/1024**3,"nvidia_smi_sampled_peak_mib":m["nvidia_smi_sampled_peak_used_mib"],"all_five_headings":checks["all_headings_in_order_once"],"one_to_three_complete_sentences_per_stage":checks["one_to_three_complete_sentences_per_stage"],"rgb_hash_matches_archived_2b":pair["media"]["matches_2b_recorded_rgb_hash"]})
with (root/"metrics.csv").open("x",newline="",encoding="utf-8-sig") as f:
    writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
with (root/"responses.md").open("x",encoding="utf-8") as f:
    f.write("# 4B 포핸드 영상 탐색 실험 — 모델 응답 전문\n\n모델이 생성한 문자열을 편집하지 않고 보관했다. 독립 평가 또는 사실 정확도 판정이 아니다.\n")
    for pair in pairs:
        s=pair["generation_stats"]["base"]
        f.write("\n## "+pair["video"]+"\n\n"+f"생성 {s['generated_tokens']}토큰 · 종료 {s['finish_reason']}\n\n")
        if s["reached_token_limit"]: f.write("출력 상한에 도달해 마지막 문장이 잘렸다.\n\n")
        f.write(pair["base"]+"\n")
before=json.loads((root/"project-before.json").read_text())
after={}
for p in sorted(project.rglob("*")):
    if p.is_file():
        st=p.stat()
        after[str(p.relative_to(project))]={"size":st.st_size,"mtime_ns":st.st_mtime_ns,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
differences=[key for key in sorted(set(before)|set(after)) if before.get(key)!=after.get(key)]
preservation={"file_count":len(after),"sha256_size_mtime_unchanged":not differences,"differences":differences}
with (root/"preservation-check.json").open("x") as f: json.dump(preservation,f,indent=2)
with (root/"gpu-after.txt").open("x") as f: f.write(subprocess.check_output(["nvidia-smi"],text=True))
summary={"status":"completed","metrics":metrics,"project_preserved":not differences,"fine_tuning_executed":False,"only_model_executed":pre["model_id"],"prompt_sha256":pre["prompt_sha256"]}
with (root/"summary.json").open("x") as f: json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False))
assert not differences

