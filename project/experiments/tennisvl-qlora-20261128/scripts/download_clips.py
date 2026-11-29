"""data/download_list.txt 의 클립만 원격 ZIP 에서 Range 로 받는다(통합 실험의 remote_zip.get 재사용, CRC 검사 포함).
이미 있는 파일은 건너뛰고 덮어쓰지 않는다. → data/clips/*.mp4, logs/download.jsonl"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INT = ROOT.parent / 'tennisvl-integration-20261127'
sys.path.insert(0, str(INT / 'scripts')); import remote_zip as rz  # noqa: E402


def one(e, dest):
    if dest.exists(): return e['name'], 'exists', 0
    tmp = dest.with_suffix('.part')
    for k in range(4):
        try:
            n = rz.get(e, tmp); tmp.rename(dest); return e['name'], 'ok', n
        except Exception as ex:  # noqa: BLE001
            err = repr(ex); time.sleep(5 * (k + 1))
    return e['name'], 'fail:' + err[:200], 0


if __name__ == '__main__':
    idx = {e['name']: e for e in json.load(open(INT / 'meta/clips_zip_index.json'))['entries']}
    names = (ROOT / 'data/download_list.txt').read_text().split()
    out = ROOT / 'data/clips'; out.mkdir(parents=True, exist_ok=True); (ROOT / 'logs').mkdir(exist_ok=True)
    t0 = time.time(); done = 0
    with ThreadPoolExecutor(8) as ex, open(ROOT / 'logs/download.jsonl', 'a') as log:
        futs = [ex.submit(one, idx[n], out / Path(n).name) for n in names]
        for f in as_completed(futs):
            name, st, n = f.result(); done += 1
            log.write(json.dumps({'name': name, 'status': st, 'bytes': n}) + '\n'); log.flush()
            if done % 200 == 0 or not st.startswith(('ok', 'exists')): print(done, len(names), st, round(time.time() - t0), flush=True)
    print('DONE', done, round(time.time() - t0), flush=True)
