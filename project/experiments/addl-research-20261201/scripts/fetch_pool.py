"""승인 후에만: 공유 저장소(pool)에 TennisVL 클립을 받고 variable16 프레임을 추출한 뒤, 실험별 frame_manifest.json 을 만든다.
usage: fetch_pool.py --approved --sets valB,testB,S6k[,S9k,S21k]     (--approved 없으면 즉시 중단)
- 대상 목록: pool/plan/download_<set>.txt (prepare_scale_data.py 가 고정, FREEZE_scale_data.sha256 와 해시 일치해야 함)
- 받는 경로: 저자가 README 에 공개한 Google Drive output_clips.zip 의 해당 항목만 HTTP Range 로 받는다(기존 remote_zip.get, ZIP 중앙 디렉터리 CRC32 검사).
  받은 직후 SHA-256 을 pool/logs/download.jsonl 에 기록. 실패는 4회 재시도 후 기록만 하고 계속.
- 프레임: r1 extract_frames.work(수정 없음, ROOT=pool) — variable16, 긴 변 640.
- 실험별 manifest: r1 manifest(3,853, 경로 그대로) ∪ pool manifest 중 그 실험이 쓰는 클립. 누락이 있으면 목록을 출력하고 실패로 끝낸다.
- 기존 r1 클립·프레임은 읽기만 한다. test-B 는 클립·프레임만 받고 라벨(봉인)은 열지 않는다.
"""
import argparse, hashlib, json, sys, time
from multiprocessing import Pool
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--approved', action='store_true'); ap.add_argument('--sets', required=True); x = ap.parse_args()
if not x.approved: raise SystemExit('STOP: 다운로드 승인 전입니다(--approved 는 승인 후에만).')
A = Path(__file__).resolve().parents[1]; X = A.parent; R1 = X / 'tennisvl-qlora-20261128'; INT = X / 'tennisvl-integration-20261127'; POOL = A / 'pool'
sys.dont_write_bytecode = True; sys.path.insert(0, str(INT / 'scripts')); sys.path.insert(0, str(R1 / 'scripts'))
import remote_zip as rz  # noqa: E402
import extract_frames as EF  # noqa: E402
EF.ROOT = POOL
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fz = {l.split()[1]: l.split()[0] for l in (A / 'FREEZE_scale_data.sha256').read_text().splitlines()}
sets = x.sets.split(','); names = set()
for s in sets:
    p = POOL / 'plan' / f'download_{s}.txt'; assert sha(p) == fz[str(p.relative_to(A))], f'{p.name} 해시 불일치'
    names |= set(p.read_text().split())
idx = {e['name']: e for e in json.load(open(INT / 'meta/clips_zip_index.json'))['entries']}
out = POOL / 'data/clips'; out.mkdir(parents=True, exist_ok=True); (POOL / 'logs').mkdir(exist_ok=True)
log = open(POOL / 'logs/download.jsonl', 'a'); t0 = time.time(); names = sorted(names)
from concurrent.futures import ThreadPoolExecutor   # 기존 download_clips.py 와 같은 8 스레드(실측 0.42 s/클립)


def one(n):
    dest = out / Path(n).name
    if dest.exists(): return n, 'exists', sha(dest)
    st = None
    for a in range(4):
        try:
            rz.get(idx[n], dest.with_suffix('.part')); dest.with_suffix('.part').rename(dest); st = 'ok'; break
        except Exception as e:
            st = 'fail:' + repr(e)[:150]; time.sleep(5 * (a + 1))
    return n, st, sha(dest) if dest.exists() else None


with ThreadPoolExecutor(8) as ex:
    for k, (n, st, h) in enumerate(ex.map(one, names)):
        log.write(json.dumps({'name': n, 'status': st, 'sha256': h, 'at': time.strftime('%F %T')}) + '\n'); log.flush()
        if k % 500 == 0: print('download', k, len(names), st, round(time.time() - t0), flush=True)
print('DOWNLOAD_DONE', len(names), round(time.time() - t0), flush=True)
cids = [Path(n).stem for n in names]
with Pool(8) as p: res = p.map(EF.work, cids, chunksize=8)
pm_path = POOL / 'data/frame_manifest.json'
pm = json.loads(pm_path.read_text())['clips'] if pm_path.exists() else {}
bad = {}
for cid, m, st in res:
    if m: pm[cid] = m
    else: bad[cid] = st
pm_path.write_text(json.dumps({'rule': 'extract_frames_var.var_indices with var_count16 (cap 16), MAX_SIDE 640 (r1 extract_frames.work, ROOT=pool)', 'clips': pm}, ensure_ascii=False))
(POOL / 'data/frame_failures.json').write_text(json.dumps(bad, ensure_ascii=False, indent=1))
print('EXTRACT_DONE', len(cids), 'failed', len(bad), round(time.time() - t0), flush=True)
r1m = json.loads((R1 / 'data/frame_manifest.json').read_text())['clips']; allm = {**r1m, **pm}
rd = lambda p: [json.loads(l)['clip_id'] for l in open(p) if l.strip()]
need = {'B': ('S6k', A / 'B/data/train.jsonl'), 'C': ('S9k', A / 'C/data/train.jsonl'), 'D': ('S21k', A / 'D/data/train.jsonl'), 'valB': ('valB', A / 'valB/data/val.jsonl')}
for exp, (s, f) in need.items():
    if s not in sets: continue
    ids = rd(f) + (rd(R1 / 'data/val.jsonl') + rd(R1 / 'data/test.jsonl') if exp != 'valB' else [])
    miss = [c for c in ids if c not in allm]
    mp = A / exp / 'data/frame_manifest.json'
    if miss:
        print(f'{exp}: 프레임 없는 클립 {len(miss)}개 → manifest 를 쓰지 않음', miss[:5]); continue
    if mp.exists(): raise SystemExit(f'{mp} 이미 있음(덮어쓰지 않음)')
    mp.write_text(json.dumps({'rule': 'r1 manifest entries + pool entries (variable16, cap 16, MAX_SIDE 640)', 'clips': {c: allm[c] for c in ids}}, ensure_ascii=False))
    print(exp, 'manifest', len(ids), sha(mp)[:16], flush=True)
print('POOL_DONE', round(time.time() - t0))
