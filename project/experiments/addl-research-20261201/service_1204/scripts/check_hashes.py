"""B_s42_e2 서비스 탑재 전 해시 확인(CPU, 읽기만).
1) 어댑터·평가 코드: FINAL_SELECTION.approved.sha256 과 대조
2) 베이스 모델(Qwen3-VL-4B-Instruct, 고정 revision): HF 캐시 blob 이름(LFS = sha256, 그 외 = git blob sha1)과 실제 내용 대조
3) 시험 설정 파일의 어댑터 경로가 FINAL_SELECTION 어댑터와 같은지
출력: service_1204/results/hash_check.json. 하나라도 틀리면 exit 1."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import hashlib, json, sys
from pathlib import Path
A = Path(__file__).resolve().parents[2]
SNAP = Path((_WS + '/.cache/tennis-vlm/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17'))
CFG = Path((_WS + '/tennis-commentary/inference-web-20261201/config_final_test.json'))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


out = {'selection': [], 'base_model': [], 'config': {}}
for line in (A / 'results/pre_test/FINAL_SELECTION.approved.sha256').read_text().split('\n'):
    if not line.strip(): continue
    want, p = line.split(None, 1); p = p.strip().lstrip('*')
    fp = Path(p) if Path(p).is_absolute() else A.parent / p
    got = sha256(fp) if fp.exists() else None
    out['selection'].append({'file': str(fp), 'ok': got == want})
for f in sorted(SNAP.iterdir()):
    blob = f.resolve().name; data_len = f.stat().st_size
    if len(blob) == 64: got = sha256(f)
    else:
        h = hashlib.sha1(f'blob {data_len}\0'.encode())
        h.update(f.read_bytes()); got = h.hexdigest()
    out['base_model'].append({'file': f.name, 'blob': blob, 'ok': got == blob})
cfg = json.loads(CFG.read_text())
adp = str(A / 'B/runs/B_s42/adapters/epoch2')
out['config'] = {'file': str(CFG), 'sha256': sha256(CFG), 'backend': cfg['backend'], 'adapter': cfg['adapter'], 'port': cfg['port'], 'jobs_dir': cfg['jobs_dir'],
                 'ok': cfg['backend'] == 'qwen' and cfg['adapter'] == adp and cfg['port'] not in (8765, 8780, 8781, *range(8770, 8778))}
out['base_model_revision'] = SNAP.name
out['all_ok'] = all(x['ok'] for x in out['selection'] + out['base_model']) and out['config']['ok']
(A / 'service_1204/results/hash_check.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
print('selection', sum(x['ok'] for x in out['selection']), '/', len(out['selection']), '| base', sum(x['ok'] for x in out['base_model']), '/', len(out['base_model']), '| config', out['config']['ok'])
print('HASH_OK' if out['all_ok'] else 'HASH_FAIL'); sys.exit(0 if out['all_ok'] else 1)
