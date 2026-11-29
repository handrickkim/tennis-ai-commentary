"""46개 영상 시작·종료 시점·종료 후 장면 길이·원본 영상 유무·점수판 상태 표. 출력: results/inventory_46.csv / .json"""
import csv, io, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
fm = json.loads((PROJECT/'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json').read_text())['clips']
ref = json.loads((ROOT/'results/manual_reference.json').read_text())['clips']
inv = {r['원본ID']: r for r in csv.DictReader(open(PROJECT/'match-points-20261120-xN9aCS/review_package/source_inventory.csv', encoding='utf-8-sig'))}
rows = []
for cid, c in fm.items():
    fps = c['source_fps']; n = c['source_frames']; a, b = c['window']
    r = {'clip_id': cid, 'clip_seconds': round(n / fps, 2), 'play_window_start_s': round(a / fps, 2), 'play_window_end_s': round(b / fps, 2),
         'after_play_window_in_clip_s': round((n - b) / fps, 2)}
    if cid.startswith('M'):
        s, e = map(float, re.search(r'_(\d+\.\d+)-(\d+\.\d+)\.mp4', c['video_path']).groups())
        src = inv[cid[:3]]
        r.update(source_video=src['서버원본경로'], source_clip_start_s=s, source_clip_end_s=e, source_after_clip_s=round(float(src['길이초']) - e, 1))
    else:
        r.update(source_video=None, source_clip_start_s=None, source_clip_end_s=None, source_after_clip_s=None)
    m = ref[cid]
    r.update(scoreboard_status=m['status'], update_seen_where=m['where'], decided_matches_gold=m['matches_gold_winner'], note=m['note'])
    rows.append(r)
buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(ROOT/'results/inventory_46.csv').write_text('﻿' + buf.getvalue())
(ROOT/'results/inventory_46.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
for r in rows: print(r['clip_id'], r['clip_seconds'], r['play_window_start_s'], r['play_window_end_s'], r['after_play_window_in_clip_s'], r['source_after_clip_s'], r['scoreboard_status'], r['update_seen_where'])
