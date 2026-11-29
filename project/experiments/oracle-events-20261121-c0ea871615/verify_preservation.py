_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import hashlib,json,time
R=Path(__file__).resolve().parent
before=json.loads((R/'protected-before.json').read_text());changed=[];missing=[];start=time.perf_counter()
for name,old in before.items():
 p=Path(name)
 if not p.is_file():missing.append(name);continue
 st=p.stat();h=hashlib.sha256()
 with p.open('rb') as f:
  for part in iter(lambda:f.read(8*1024**2),b''):h.update(part)
 now={'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':h.hexdigest()}
 if now!=old:changed.append({'path':name,'before':old,'after':now})
evalhash=hashlib.sha256(Path((_WS + '/LLM/Tennis_VLM_Final/forehand_vlm.py')).read_bytes()).hexdigest()
frozen={'evaluator_sha256':before[(_WS + '/LLM/Tennis_VLM_Final/forehand_vlm.py')]['sha256']}
result={'protected_existing_files':len(before),'missing':missing,'changed':changed,'all_existing_files_unchanged':not(changed or missing),'reused_core_unchanged':evalhash==frozen['evaluator_sha256'],'reused_core_sha256':evalhash,'verification_seconds':time.perf_counter()-start}
with (R/'preservation-verification.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False))
assert result['all_existing_files_unchanged'] and result['reused_core_unchanged']
