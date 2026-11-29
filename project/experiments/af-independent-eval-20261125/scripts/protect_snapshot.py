"""기존 데이터 보호 확인용 스냅샷(읽기만). 50MB 이하 파일은 sha256, 큰 파일(영상·어댑터 등)은 크기+수정시각.
사용: protect_snapshot.py <출력.json>   /   protect_snapshot.py --compare <이전.json>"""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import hashlib, json, os, sys
from pathlib import Path
P = Path((_WS + '/tennis-commentary'))
TARGETS = ['datasets', 'full-match-videos', 'match-videos', 'semiauto-commentary/review_data', 'semiauto-commentary/additional_review_data',
           'semiauto-commentary/match_review_data', 'semiauto-commentary/lastshot_review_data/meta.json', 'semiauto-commentary/lastshot_review_data/history.jsonl',
           'semiauto-commentary/lastshot_review_data/backups', 'experiments/lastshot-feasibility-20261124/labels_human.csv',
           'experiments/lastshot-feasibility-20261124/results', 'experiments/fullmatch-zverev-alcaraz-20261123/results',
           'experiments/mm-retrain-prep-20261124/data', 'experiments/mm-retrain-prep-20261124/results', 'experiments/za-adapt-20261125/results',
           'experiments/za-adapt-20261125/runs', 'experiments/hier-finish-20261125/results', 'experiments/hier-finish-20261125/runs',
           'experiments/finish-error-20261125/results', 'experiments/multimodal-core3-20261122', 'experiments/oracle16-20261125/results']
def entry(f):
    st = f.stat()
    if st.st_size <= 50 * 2**20:
        return {'sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'size': st.st_size}
    return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
def snap():
    out = {}
    for t in TARGETS:
        p = P / t
        files = [p] if p.is_file() else sorted(x for x in p.rglob('*') if x.is_file()) if p.exists() else []
        for f in files: out[str(f.relative_to(P))] = entry(f)
    return out
if sys.argv[1] == '--compare':
    old = json.loads(Path(sys.argv[2]).read_text()); new = snap()
    changed = [k for k in old if k in new and old[k] != new[k]]; removed = [k for k in old if k not in new]; added = [k for k in new if k not in old]
    print(json.dumps({'files_checked': len(old), 'changed': changed, 'removed': removed, 'added': added}, ensure_ascii=False, indent=1))
else:
    s = snap(); Path(sys.argv[1]).write_text(json.dumps(s, ensure_ascii=False)); print(len(s), 'files')
