_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,time,hashlib,shutil
from huggingface_hub import snapshot_download
run=Path((_WS + "/tennis-vlm-experiments/qwen3-vl-4b/20261117-224854"))
pre=json.loads((run/"model-preflight.json").read_text())
if shutil.disk_usage(pre["cache_dir"].rsplit("/hub",1)[0]).free < pre["recommended_free_bytes"]:
    raise RuntimeError("Insufficient disk space before download")
start=time.perf_counter()
snapshot=snapshot_download(repo_id=pre["model_id"],revision=pre["revision"],cache_dir=pre["cache_dir"],allow_patterns=[x["path"] for x in pre["selected_files"]],max_workers=2,token=False,endpoint="https://huggingface.co")
download_seconds=time.perf_counter()-start
checks=[]
for entry in pre["selected_files"]:
    p=Path(snapshot)/entry["path"]
    if p.stat().st_size != entry["size"]: raise RuntimeError("Size mismatch: "+entry["path"])
    digest=None
    if entry["lfs_sha256"]:
        h=hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b""): h.update(block)
        digest=h.hexdigest()
        if digest != entry["lfs_sha256"]: raise RuntimeError("SHA256 mismatch: "+entry["path"])
    checks.append({"path":entry["path"],"bytes":p.stat().st_size,"sha256":digest,"verified":True})
report={"model_id":pre["model_id"],"revision":pre["revision"],"snapshot_path":str(snapshot),"download_seconds":download_seconds,"selected_files_verified":checks,"success":True}
with (run/"download-report.json").open("x") as stream: json.dump(report,stream,indent=2)
print(json.dumps(report))

