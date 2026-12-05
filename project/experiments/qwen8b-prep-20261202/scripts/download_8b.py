"""Qwen/Qwen3-VL-8B-Instruct 공식 파일 다운로드(승인 12-02) + 무결성 기록. GPU 사용 없음.
- revision 고정, 기존 4B 와 같은 캐시 구조($TENNIS_WORKSPACE/.cache/tennis-vlm/huggingface/hub)에 저장. 이미 받은 파일은 다시 받지 않음(hf 캐시).
- 다운로드 후 모든 파일의 SHA-256(LFS) 또는 git blob SHA-1 을 Hub 메타데이터와 비교 → MODEL_RECORD.json
"""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import hashlib, json, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
REPO, REV = 'Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
CACHE = (_WS + '/.cache/tennis-vlm/huggingface/hub'); OUT = Path(__file__).resolve().parents[1] / 'MODEL_RECORD.json'
info = HfApi().model_info(REPO, revision=REV, files_metadata=True)
lic = (info.card_data or {}).get('license'); assert lic == 'apache-2.0' and not info.gated, (lic, info.gated)
t0 = time.time(); path = snapshot_download(REPO, revision=REV, cache_dir=CACHE, max_workers=2); dl = round(time.time() - t0, 1)
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def blob_sha1(p):
    d = Path(p).read_bytes(); return hashlib.sha1(b'blob %d\0' % len(d) + d).hexdigest()
files, ok = [], True
for s in info.siblings:
    p = Path(path) / s.rfilename; size = p.stat().st_size
    if s.lfs: got, exp, kind = sha256(p), s.lfs.sha256, 'sha256'
    else: got, exp, kind = blob_sha1(p), s.blob_id, 'git-blob-sha1'
    m = got == exp and size == s.size; ok &= m
    files.append({'file': s.rfilename, 'size': size, 'hash_type': kind, 'expected': exp, 'actual': got, 'match': m})
rec = {'repo': REPO, 'revision': REV, 'license': lic, 'gated': info.gated, 'source': f'https://huggingface.co/{REPO}', 'snapshot_path': path, 'cache_dir': CACHE,
       'total_bytes': sum(f['size'] for f in files), 'n_files': len(files), 'all_match': ok, 'download_seconds': dl, 'recorded_at': time.strftime('%Y-%m-%d %H:%M:%S'),
       'usage_note': '비상업 학술 연구용. 가중치 재배포 금지(DATA_TERMS 원칙과 동일 관리).', 'files': files}
OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
print('DOWNLOAD_DONE' if ok else 'INTEGRITY_FAIL', rec['total_bytes'], rec['n_files'], dl)
sys.exit(0 if ok else 1)
