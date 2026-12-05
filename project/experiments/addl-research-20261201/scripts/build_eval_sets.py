"""Build and freeze val-B (model selection) and test-B (final, once) from never-used TennisVL clips (CPU, read-only on sources).
Exclusion: val-340, test-400, and every clip ID referenced by any past experiment file, EXCEPT annotation-only bulk feature files
(tennisvl-serve-context-20261128/results/val_match_features.jsonl and tennisvl-decomposed-20261128 bulk outputs), which are recorded but not excluded.
test-B labels are written to a sealed file whose SHA-256 is recorded; they are not to be read before the final model is fixed."""
import hashlib, json, random, re, sys, collections as C
from pathlib import Path

X = Path(__file__).resolve().parents[2]; P = X / 'addl-research-20261201/protocol'
QL = X / 'tennisvl-qlora-20261128'; INT = X / 'tennisvl-integration-20261127'
sys.path.insert(0, str(QL / 'scripts')); import labels as L  # noqa: E402
SEED_VALB, SEED_TESTB, CAP_VALB, CAP_TESTB = 20261201, 20261202, 40, 20
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
sha = lambda b: hashlib.sha256(b).hexdigest()
split = json.load(open(QL / 'data/split.json')); valM, testM = set(split['val_matches']), set(split['test_matches'])
excl_match = set(split['final_test_exclusions']['matches'])
refs = json.load(open(P / 'referenced_clip_ids.json'))['ids']
# file-level check for serve-context: which IDs appear outside the bulk feature file
PAT = re.compile(r'(20[12]\d{5}-[MW]-[A-Za-z_]+-[A-Za-z0-9]+-[A-Za-z_]+-[A-Za-z_]+?_\d+_\d+)')
sc_other = set()
for f in (X / 'tennisvl-serve-context-20261128').rglob('*'):
    if f.is_file() and f.name != 'val_match_features.jsonl' and f.suffix in ('.json', '.jsonl', '.csv', '.md', '.py', '.txt'):
        sc_other |= set(PAT.findall(f.read_text(errors='ignore')))
ANNOT_ONLY = {'tennisvl-decomposed-20261128', 'tennisvl-serve-context-20261128'}
excluded = set()
for cid, folders in refs.items():
    other = [f for f in folders if f not in ANNOT_ONLY]
    if other or (cid in sc_other): excluded.add(cid)
excluded |= {r['clip_id'] for r in rd(QL / 'data/val.jsonl')} | {r['clip_id'] for r in rd(QL / 'data/test.jsonl')}
annot_only_refs = {cid for cid, f in refs.items() if cid not in excluded}

zi = {Path(e['name']).stem: e for e in json.load(open(INT / 'meta/clips_zip_index.json'))['entries'] if e['name'].endswith('.mp4')}
pool = C.defaultdict(list)
for sp in ('train', 'test'):
    for r in rd(INT / f'meta/rallies_{sp}.jsonl'):
        m = r['match_id']; g = 'val' if m in valM else 'test' if (m in testM and m not in excl_match) else None
        if not g: continue
        t, w = L.target(r['meta']); cid = Path(r['video']).stem
        if t and cid not in excluded:
            ss = r['meta']['score_state']
            pool[g].append({'clip_id': cid, 'video': r['video'], 'match_id': m, 'target': t, 'server_name': ss['server'], 'returner_name': ss['returner']})

def pick(rows, cap, seed):
    rng = random.Random(seed); by = C.defaultdict(list)
    for r in sorted(rows, key=lambda r: r['clip_id']): by[r['match_id']].append(r)
    out = []
    for m in sorted(by):
        rs = by[m][:]; rng.shuffle(rs); out += rs[:cap]
    return out, {m: [len(by[m]), min(cap, len(by[m]))] for m in sorted(by)}

valB, valB_avail = pick(pool['val'], CAP_VALB, SEED_VALB)
testB, testB_avail = pick(pool['test'], CAP_TESTB, SEED_TESTB)

def public(r):
    z = zi[r['clip_id']]
    return {'clip_id': r['clip_id'], 'match_id': r['match_id'], 'tournament': r['match_id'].split('-')[2], 'gender': r['match_id'].split('-')[1],
            'zip_entry': z['name'], 'zip_crc32': z['crc32'], 'zip_csize': z['csize'], 'zip_usize': z['usize'], 'zip_offset': z['offset'],
            'local_path_after_download': f"addl-research-20261201/data/clips/{r['clip_id']}.mp4", 'video_sha256': None}
def write(name, rows):
    b = ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows).encode(); (P / name).write_bytes(b); return sha(b)
h = {}
h['val_B.jsonl'] = write('val_B.jsonl', valB)                                   # val-B labels visible (selection set)
h['test_B_ids.jsonl'] = write('test_B_ids.jsonl', [public(r) for r in testB])   # ids only
(P / 'sealed').mkdir(exist_ok=True)
h['sealed/test_B_labels.jsonl'] = write('sealed/test_B_labels.jsonl', testB)    # DO NOT READ before final model is fixed
h['val_B_ids.jsonl'] = write('val_B_ids.jsonl', [public(r) for r in valB])

# leakage checks
used_train = {r['clip_id'] for r in rd(QL / 'data/train.jsonl')}; trainM = set(split['train_matches'])
chk = {'valB_n': len(valB), 'testB_n': len(testB), 'valB_matches': len({r['match_id'] for r in valB}), 'testB_matches': len({r['match_id'] for r in testB}),
       'valB_in_val_matches_only': all(r['match_id'] in valM for r in valB), 'testB_in_test_matches_only': all(r['match_id'] in testM and r['match_id'] not in excl_match for r in testB),
       'overlap_valB_val340': len({r['clip_id'] for r in valB} & {r['clip_id'] for r in rd(QL / 'data/val.jsonl')}),
       'overlap_testB_test400': len({r['clip_id'] for r in testB} & {r['clip_id'] for r in rd(QL / 'data/test.jsonl')}),
       'overlap_with_any_excluded_reference': len(({r['clip_id'] for r in valB} | {r['clip_id'] for r in testB}) & excluded),
       'overlap_with_train_clips': len(({r['clip_id'] for r in valB} | {r['clip_id'] for r in testB}) & used_train),
       'match_overlap_with_train': len(({r['match_id'] for r in valB} | {r['match_id'] for r in testB}) & trainM),
       'valB_annotation_only_referenced': len({r['clip_id'] for r in valB} & annot_only_refs), 'testB_annotation_only_referenced': len({r['clip_id'] for r in testB} & annot_only_refs),
       'excluded_ids_total': len(excluded), 'all_in_zip_index': all(r['clip_id'] in zi for r in valB + testB)}
valB_dist = {'server_win_rate': round(sum(r['target']['point_winner'] == r['target']['server'] for r in valB) / len(valB), 4),
             'last_shot': dict(C.Counter(r['target']['last_shot'] for r in valB)), 'end_phase': dict(C.Counter(r['target']['end_phase'] for r in valB)),
             'tournament': dict(C.Counter(r['match_id'].split('-')[2] for r in valB))}
man = {'created_kst': __import__('time').strftime('%Y-%m-%d %H:%M:%S'), 'seeds': {'val_B': SEED_VALB, 'test_B': SEED_TESTB}, 'caps': {'val_B': CAP_VALB, 'test_B': CAP_TESTB},
       'selection': 'eligible = labels.target() passes; exclude referenced clips (see rule); per match sort by clip_id, shuffle with seed, take first cap',
       'availability_per_match': {'val_B': valB_avail, 'test_B': testB_avail}, 'sha256': h, 'checks': chk, 'val_B_distribution': valB_dist,
       'test_B_note': 'test-B는 기존 test-380과 같은 19경기의 다른 클립이다. 새 경기·새 선수 평가가 아니다. 라벨은 sealed/에 있고 최종 모델 확정 전 열람 금지.',
       'post_download_rule': '다운로드 후 CRC 일치·디코딩·기존 정렬 검사(check_alignment 규칙)를 통과하지 못한 클립은 이 규칙으로만 제외하고 제외 목록을 기록한다(성능을 보고 제외하지 않음).',
       'annotation_only_reference_rule': 'serve-context val_match_features.jsonl·decomposed 일괄 산출물에만 등장한 ID는 주석 통계에만 쓰였으므로 제외하지 않고 개수를 기록한다.'}
(P / 'EVAL_SETS_MANIFEST.json').write_text(json.dumps(man, ensure_ascii=False, indent=1))
print(json.dumps({'checks': chk, 'val_B_distribution': valB_dist, 'sha256': h}, ensure_ascii=False, indent=1))
