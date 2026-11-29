from pathlib import Path
import hashlib,json,time
ROOT=Path(__file__).resolve().parent
before=json.loads((ROOT/'artifacts/protected-before.json').read_text());changed=[];missing=[];started=time.perf_counter()
for name,old in before.items():
 p=Path(name)
 if not p.is_file():missing.append(name);continue
 st=p.stat();h=hashlib.sha256()
 with p.open('rb') as f:
  for part in iter(lambda:f.read(8*1024**2),b''):h.update(part)
 now={'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':h.hexdigest()}
 if now!=old:changed.append({'path':name,'before':old,'after':now})
result={'protected_existing_files':len(before),'all_existing_files_unchanged':not(changed or missing),'changed':changed,'missing':missing,'seconds':time.perf_counter()-started}
with (ROOT/'artifacts/preservation-verification.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2)
print(json.dumps(result,ensure_ascii=False));assert result['all_existing_files_unchanged']
