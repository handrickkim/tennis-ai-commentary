_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import collections
import concurrent.futures
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
PROJECT = Path((_WS + '/LLM/Tennis_VLM_Final'))
ROOTS = {k: Path((_WS + '/tennis-datasets')) / k for k in ('legacy', 'player_videos', 'other')}
ROOTS['existing_test'] = PROJECT / 'videos'

def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()

def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def snapshot(root):
    return {str(p): [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_mode, p.stat().st_ino]
            for p in root.rglob('*') if p.is_file()}

def worker(path):
    import cv2
    cv2.setNumThreads(1)
    result = {'path': path, 'status': 'failure', 'errors': [], 'decoded_frames': 0}
    cap = None
    try:
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        if not cap.isOpened():
            raise RuntimeError('OpenCV FFmpeg could not open video')
        result.update(backend=cap.getBackendName(), reported_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                      fps=cap.get(cv2.CAP_PROP_FPS), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        result['codec'] = ''.join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                raise RuntimeError('Decoder returned an empty frame')
            result['decoded_frames'] += 1
        n = result['decoded_frames']
        expected = result['reported_frames']
        if n == 0:
            result['errors'].append('No video frames decoded')
        if expected > 0 and n != expected:
            result['errors'].append(f'Frame count mismatch: reported={expected}, decoded={n}')
        if result['fps'] <= 0:
            result['errors'].append('Invalid/nonpositive FPS metadata')
        else:
            result['duration_seconds'] = n / result['fps']
        result['status'] = 'success' if not result['errors'] else 'failure'
    except Exception as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
    finally:
        if cap is not None:
            cap.release()
    print(json.dumps(result, ensure_ascii=False))

def main():
    import cv2
    started = now()
    if (OUT / 'project_snapshot_before.json').exists():
        before = json.loads((OUT / 'project_snapshot_before.json').read_text())
        started = datetime.datetime.fromtimestamp((OUT / 'project_snapshot_before.json').stat().st_mtime,
                    datetime.timezone(datetime.timedelta(hours=9))).isoformat()
    else:
        before = snapshot(PROJECT)
        dump('project_snapshot_before.json', before)
    inventory = []
    access = []
    for category, root in ROOTS.items():
        for d in [root] + sorted(p for p in root.rglob('*') if p.is_dir()):
            access.append({'path': str(d), 'mode': oct(stat.S_IMODE(d.stat().st_mode)),
                           'readable': os.access(d, os.R_OK), 'searchable': os.access(d, os.X_OK)})
        for p in sorted(root.rglob('*')):
            if not p.is_file():
                continue
            s = p.stat()
            with p.open('rb') as f:
                f.read(1)
            inventory.append({'category': category, 'path': str(p), 'bytes': s.st_size,
                              'mode': oct(stat.S_IMODE(s.st_mode)), 'uid': s.st_uid, 'gid': s.st_gid,
                              'readable': os.access(p, os.R_OK), 'open_read_ok': True,
                              'mtime_ns': s.st_mtime_ns, 'sha256_before': digest(p)})
    if (OUT / 'inventory.json').exists():
        inventory = json.loads((OUT / 'inventory.json').read_text())
    else:
        dump('inventory.json', inventory)
    dump('directory_access.json', access)
    if (OUT / 'project_text_hashes_before.json').exists():
        protected = json.loads((OUT / 'project_text_hashes_before.json').read_text())
    else:
        protected = {str(p): digest(p) for p in PROJECT.rglob('*') if p.is_file() and p.suffix.lower() in
                     {'.json', '.jsonl', '.csv', '.py', '.md', '.txt'}}
        dump('project_text_hashes_before.json', protected)
    acl = subprocess.run(['getfacl', '-p', *map(str, ROOTS.values()), *[r['path'] for r in inventory]],
                         capture_output=True, text=True)
    (OUT / 'permissions_acl.txt').write_text(acl.stdout + acl.stderr)
    results = [json.loads(line) for line in (OUT / 'decode_results.jsonl').read_text().splitlines()] if (OUT / 'decode_results.jsonl').exists() else []
    done_paths = {r['path'] for r in results}
    log_dir = OUT / 'decoder_logs'
    log_dir.mkdir(exist_ok=True)
    def decode_one(pair):
        i, item = pair
        t = time.monotonic()
        try:
            proc = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', item['path']],
                                  capture_output=True, text=True, timeout=300)
            stderr = proc.stderr
            if proc.returncode != 0:
                raise RuntimeError(f'Worker exit={proc.returncode}: {proc.stderr}')
            result = json.loads(proc.stdout)
            result['decoder_stderr'] = stderr
            if stderr.strip():
                (log_dir / f'{i:03d}.stderr.txt').write_text(stderr)
                result['stderr_log'] = str(log_dir / f'{i:03d}.stderr.txt')
                # Do not silently count decoder error output as a clean success.
                if any(x in stderr.lower() for x in ('error', 'invalid', 'corrupt', 'failed', 'missing', 'conceal')):
                    result['errors'].append('Decoder diagnostic requires review; see stderr log')
                    result['status'] = 'failure'
        except Exception as exc:
            result = {'path': item['path'], 'status': 'failure', 'decoded_frames': 0,
                      'errors': [f'{type(exc).__name__}: {exc}']}
        result.update(category=item['category'], elapsed_seconds=round(time.monotonic() - t, 3))
        return result
    pending = [(i, item) for i, item in enumerate(inventory, 1) if item['path'] not in done_paths]
    print(f'Resume: {len(results)} complete, {len(pending)} pending; up to 3 decoders, 2 threads each.', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(decode_one, pair) for pair in pending]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            with (OUT / 'decode_results.jsonl').open('a') as f:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
            print(f"[{len(results)}/{len(inventory)}] {result['status']} frames={result['decoded_frames']} {result['path']}", flush=True)
    by_path = {r['path']: r for r in results}
    by_name = collections.defaultdict(list)
    for r in results:
        by_name[Path(r['path']).name].append(r)
    labels = json.loads((PROJECT / 'data/forehand_labels_20.json').read_text())['labels']
    splits = []
    for index, label in enumerate(labels, 1):
        matches = by_name[label['video']]
        splits.append({'ordered_clip_id': f'C{index:02d}', 'video': label['video'], 'split': label['split'],
                       'source_video': label['source_video'], 'matches': [r['path'] for r in matches],
                       'decode_status': [r['status'] for r in matches]})
    jsonl_check = {}
    for split, filename in [('train', 'train'), ('validation', 'val'), ('test', 'test')]:
        records = [json.loads(s) for s in (PROJECT / 'sft_data' / (filename + '.jsonl')).read_text().splitlines() if s.strip()]
        names = [v for r in records for v in r['videos']]
        jsonl_check[split] = {'count': len(records), 'matches_labels_in_order': names == [l['video'] for l in labels if l['split'] == split]}
    manifest_path = next(Path((_WS + '/tennis-datasets/manifests')).glob('migration-*.json'))
    migrated = json.loads(manifest_path.read_text())['records']
    manifest_mismatches = []
    for r in migrated:
        item = next((v for v in inventory if v['path'] == r['server_path']), None)
        if item is None or item['sha256_before'] != r['sha256'] or item['bytes'] != r['bytes']:
            manifest_mismatches.append(r['server_path'])
    changed_videos = []
    for item in inventory:
        p = Path(item['path'])
        if not p.exists() or digest(p) != item['sha256_before'] or p.stat().st_mtime_ns != item['mtime_ns']:
            changed_videos.append(str(p))
    after = snapshot(PROJECT)
    dump('project_snapshot_after.json', after)
    changed_project = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    changed_text = [p for p, h in protected.items() if not Path(p).exists() or digest(Path(p)) != h]
    counts = {key: {'path': str(root), 'files': sum(r['category'] == key for r in inventory),
                    'success': sum(r['category'] == key and r['status'] == 'success' for r in results),
                    'failure': sum(r['category'] == key and r['status'] == 'failure' for r in results)}
              for key, root in ROOTS.items()}
    summary = {'started_kst': started, 'finished_kst': now(), 'python': sys.executable,
               'opencv': cv2.__version__, 'backend': 'FFMPEG', 'method': 'Sequential cap.read() from start to EOF for every video; no seeking or extraction; compare decoded frame count with container metadata; capture stderr per file.',
               'scope_limit': 'Video stream only. Audio and visual/semantic correctness are not evaluated. OpenCV cannot guarantee detection of all concealed bitstream damage.',
               'counts': counts, 'total_files': len(inventory),
               'success': sum(r['status'] == 'success' for r in results),
               'failure': sum(r['status'] == 'failure' for r in results),
               'decoded_frames': sum(r['decoded_frames'] for r in results),
               'split_counts': dict(collections.Counter(l['split'] for l in labels)),
               'jsonl_check': jsonl_check, 'splits': splits,
               'player_originals': {name: by_name[name + '.mp4'] for name in ['Alca','Alcaraz','Rune','Sinner','Zverev']},
               'manifest_records_checked': len(migrated), 'manifest_mismatches': manifest_mismatches,
               'changed_videos': changed_videos, 'changed_project_files': changed_project,
               'changed_project_text_hashes': changed_text, 'all_directories_accessible': all(r['readable'] and r['searchable'] for r in access),
               'stderr_files': [r['path'] for r in results if r.get('decoder_stderr', '').strip()]}
    dump('summary.json', summary)
    fields = ['category','path','status','codec','width','height','fps','reported_frames','decoded_frames','duration_seconds','elapsed_seconds','errors','decoder_stderr']
    with (OUT / 'decode_results.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(results)
    failures = [r for r in results if r['status'] != 'success']
    dump('failures.json', failures)
    (OUT / 'failures.txt').write_text('\n'.join(f"{r['path']}\t{'; '.join(r['errors'])}\t{r.get('decoder_stderr', '')}" for r in failures) + ('\n' if failures else '디코딩 실패 없음.\n'))
    print(json.dumps({k: summary[k] for k in ['counts','success','failure','decoded_frames','manifest_mismatches','changed_videos','changed_project_files']}, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker(sys.argv[2])
    else:
        main()
