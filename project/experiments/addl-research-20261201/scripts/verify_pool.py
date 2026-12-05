"""다운로드·프레임 검증(CPU, 읽기만). usage: verify_pool.py --sets valB,testB,S6k[,S9k,S21k]  → pool/logs/verify_<sets>.json, 실패 시 exit 1
검사: 고정 목록 해시 · 다운로드 상태(CRC 는 remote_zip.get 이 저장 전에 검사, 실패=미저장) · 파일 크기 = ZIP usize · SHA-256 기록 · 클립 ID↔라벨 행 일치(train/val_B 행의 clip_id·match_id 와 파일명)
      · 프레임 실패·누락 0 · 실험별 manifest 가 목록 전체 포함 · 학습↔val/test/val-B/test-B 클립·경기 중복 0 · B/C/D train·r1 train 해시 유지."""
import argparse, collections as C, hashlib, json, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]; X = A.parent; R1 = X / 'tennisvl-qlora-20261128'; INT = X / 'tennisvl-integration-20261127'; POOL = A / 'pool'
ap = argparse.ArgumentParser(); ap.add_argument('--sets', required=True); sets = ap.parse_args().sets.split(',')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
R, bad = {}, []
fz = {l.split()[1]: l.split()[0] for l in (A / 'FREEZE_scale_data.sha256').read_text().splitlines()}
R['freeze_hashes_ok'] = {k: sha(A / k) == v for k, v in fz.items()}; bad += [k for k, ok in R['freeze_hashes_ok'].items() if not ok]
R['r1_train_sha_ok'] = sha(R1 / 'data/train.jsonl').startswith('29e13f12'); bad += [] if R['r1_train_sha_ok'] else ['r1 train hash']
idx = {e['name']: e for e in json.load(open(INT / 'meta/clips_zip_index.json'))['entries']}
names = sorted({n for s in sets for n in (POOL / 'plan' / f'download_{s}.txt').read_text().split()})
last = {}
for r in rd(POOL / 'logs/download.jsonl'): last[r['name']] = r
st = C.Counter((last.get(n) or {}).get('status', 'missing_log') for n in names); R['download_status'] = dict(st)
fails = [n for n in names if (last.get(n) or {}).get('status') not in ('ok', 'exists')]
size_bad = [n for n in names if not (POOL / 'data/clips' / Path(n).name).exists() or (POOL / 'data/clips' / Path(n).name).stat().st_size != idx[n]['usize']]
sha_missing = [n for n in names if not (last.get(n) or {}).get('sha256')]
R.update({'clips_expected': len(names), 'download_fail': fails[:20], 'n_download_fail': len(fails), 'size_mismatch': size_bad[:20], 'n_size_mismatch': len(size_bad), 'n_sha_missing': len(sha_missing)})
bad += ['download'] * bool(fails) + ['size'] * bool(size_bad) + ['sha'] * bool(sha_missing)
pm = json.loads((POOL / 'data/frame_manifest.json').read_text())['clips']; ff = json.loads((POOL / 'data/frame_failures.json').read_text())
nf = [Path(n).stem for n in names if Path(n).stem not in pm]; R.update({'frame_failures': len(ff), 'clips_without_frames': nf[:20], 'n_clips_without_frames': len(nf)})
bad += ['frames'] * bool(nf or ff)
fr = C.Counter(len(pm[Path(n).stem]['frames']) for n in names if Path(n).stem in pm); R['frames_per_clip'] = dict(fr)
exp = {'S6k': ('B', A / 'B/data/train.jsonl'), 'S9k': ('C', A / 'C/data/train.jsonl'), 'S21k': ('D', A / 'D/data/train.jsonl'), 'valB': ('valB', A / 'valB/data/val.jsonl')}
R['manifests'] = {}
for s in sets:
    if s not in exp: continue
    e, f = exp[s]; rows = rd(f); mp = A / e / 'data/frame_manifest.json'
    m = json.loads(mp.read_text())['clips'] if mp.exists() else {}
    miss = [r['clip_id'] for r in rows if r['clip_id'] not in m]
    name_ok = all(Path(r['video']).stem == r['clip_id'] and r['clip_id'].startswith(r['match_id'] + '_') for r in rows)
    R['manifests'][e] = {'rows': len(rows), 'missing_frames': len(miss), 'clip_id_video_match_consistent': name_ok, 'manifest_sha256': sha(mp)[:16] if mp.exists() else None}
    bad += [f'{e} manifest'] * bool(miss or not mp.exists() or not name_ok)
split = json.load(open(R1 / 'data/split.json')); trM = set(split['train_matches'])
ev = {k: {r['clip_id'] for r in rd(p)} for k, p in {'val340': R1 / 'data/val.jsonl', 'test380': R1 / 'data/test.jsonl', 'valB': A / 'protocol/val_B_ids.jsonl', 'testB': A / 'protocol/test_B_ids.jsonl'}.items()}
ov = {}
for e in ('B', 'C', 'D'):
    rows = rd(A / e / 'data/train.jsonl'); ids = {r['clip_id'] for r in rows}
    ov[e] = {k: len(ids & v) for k, v in ev.items()}; ov[e]['non_train_matches'] = sum(r['match_id'] not in trM for r in rows)
ov['valB_x_testB'] = len(ev['valB'] & ev['testB']); ov['valB_x_val340'] = len(ev['valB'] & ev['val340']); ov['testB_x_test380'] = len(ev['testB'] & ev['test380'])
R['overlap'] = ov; bad += ['overlap'] * any((v if isinstance(v, int) else sum(v.values())) for v in ov.values())
R['ok'] = not bad; R['problems'] = sorted(set(bad))
(POOL / 'logs' / f"verify_{'_'.join(sets)}.json").write_text(json.dumps(R, ensure_ascii=False, indent=1))
print(json.dumps({k: R[k] for k in ('ok', 'problems', 'clips_expected', 'download_status', 'n_size_mismatch', 'frame_failures', 'n_clips_without_frames', 'frames_per_clip', 'manifests', 'overlap')}, ensure_ascii=False))
sys.exit(0 if R['ok'] else 1)
