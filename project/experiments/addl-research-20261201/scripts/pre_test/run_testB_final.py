"""test-B 최종 1회 평가 실행기(준비만 — 최종 모델·체크포인트 확정과 별도 승인 후에만 실행).
PROTOCOL §1: 최종 모델 확정 전 test-B 추론·성능 확인·오류 분석·임계값 조정·라벨 열람 금지.

usage:
  run_testB_final.py --dry-run --systems B_s42/epoch2,r1/epoch2     # 라벨 미열람 사전 점검(CPU): ID SHA·프레임 380·어댑터·출력 폴더 없음
  run_testB_final.py --run --systems <최종>,r1/epoch2                # GPU, 1회만. results/pre_test/FINAL_SELECTION.json(승인 기록) 필수
동작(--run): FINAL_SELECTION.json 의 system 이 --systems 에 포함되는지 확인 → sealed 라벨 SHA 확인(7bc11ca6…) → testB/data/test.jsonl·frame_manifest.json 생성(380)
  → testB/runs/<tag> 링크 → evaluate.py(수정 없음)를 ROOT=testB, --data tvl_test --final 로 호출(기존 결과 있으면 evaluate 가 거부 = 재평가 불가)
  → compare_models.py testB_final r1_e2 ... (수정 없음). 결과를 보고 모델·임계값을 바꾸지 않는다."""
import argparse, hashlib, json, os, sys
from pathlib import Path
A = Path(__file__).resolve().parents[2]; X = A.parent; R1 = X / 'tennisvl-qlora-20261128'
sys.dont_write_bytecode = True
IDS = A / 'protocol/test_B_ids.jsonl'; SEALED = A / 'protocol/sealed/test_B_labels.jsonl'; TB = A / 'testB'
SHA = {'ids': 'c97aba245fd48d3899622a6453cfd76fe3ce0973fe3e96c569702b20f5ba6a46', 'labels': '7bc11ca64bebd9b71fa942c9a3d51df4c6e6a95208ad1e849136f1f1b510cce1'}
RUNS = {'r1': R1 / 'runs/r1', 'aprime_s43': A / 'aprime/runs/aprime_s43'}
for e in ('B', 'C', 'D'):
    for s in (42, 43): RUNS[f'{e}_s{s}'] = A / e / 'runs' / f'{e}_s{s}'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def check(systems):
    rep = {'ids_sha_ok': sha(IDS) == SHA['ids']}
    ids = [r['clip_id'] for r in rd(IDS)]; rep['ids'] = len(ids)
    man = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
    rep['frames_ok'] = sum(c in man for c in ids); rep['frame_files_exist'] = sum(all(Path(f['file']).exists() for f in man[c]['frames']) for c in ids if c in man)
    rep['adapters'] = {}
    for s in systems:
        tag, ck = s.split('/'); d = RUNS.get(tag, Path('/nonexistent')) / 'adapters' / ck
        rep['adapters'][s] = (d / 'adapter_model.safetensors').exists()
    out = TB / 'results/eval'; rep['no_previous_testB_results'] = not (out.exists() and any(out.iterdir()))
    rep['sealed_present_readonly'] = SEALED.exists() and not os.access(SEALED, os.W_OK)
    rep['ok'] = rep['ids_sha_ok'] and rep['ids'] == 380 and rep['frames_ok'] == 380 and rep['frame_files_exist'] == 380 and all(rep['adapters'].values()) and rep['no_previous_testB_results'] and rep['sealed_present_readonly']
    return rep, ids, man


def run(systems):
    sel = A / 'results/pre_test/FINAL_SELECTION.json'
    if not sel.exists(): raise SystemExit('FINAL_SELECTION.json(최종 모델 확정·승인 기록) 없음 — test-B 실행 안 함')
    fs = json.loads(sel.read_text())
    if fs.get('system') not in systems or not fs.get('approved_by_user'): raise SystemExit(f'확정 모델 {fs.get("system")} 미포함 또는 미승인')
    rep, ids, man = check(systems)
    if not rep['ok']: raise SystemExit(f'사전 점검 실패 {rep}')
    if sha(SEALED) != SHA['labels']: raise SystemExit('sealed 라벨 SHA 불일치 — 무결성 오류')
    lab = {r['clip_id']: r for r in rd(SEALED)}   # 여기서 처음 라벨을 읽는다(확정 후)
    (TB / 'data').mkdir(parents=True, exist_ok=True)
    if (TB / 'data/test.jsonl').exists(): raise SystemExit('testB/data 이미 있음 — 보존')
    (TB / 'data/test.jsonl').write_text(''.join(json.dumps(lab[c], ensure_ascii=False) + '\n' for c in ids))
    (TB / 'data/frame_manifest.json').write_text(json.dumps({'source': 'pool/data/frame_manifest.json', 'clips': {c: man[c] for c in ids}}, ensure_ascii=False))
    (TB / 'runs').mkdir(exist_ok=True)
    for s in systems:
        tag = s.split('/')[0]; l = TB / 'runs' / tag
        if not l.exists(): l.symlink_to(RUNS[tag])
    sys.path.insert(0, str(R1 / 'scripts')); import evaluate as E
    E.ROOT = TB; n = len(E.load_data('tvl_test'))
    if n != 380: raise SystemExit(f'평가 클립 {n} != 380')
    sys.argv = ['evaluate.py', '--data', 'tvl_test', '--systems', ','.join(systems), '--final']; E.main()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True); g.add_argument('--dry-run', action='store_true'); g.add_argument('--run', action='store_true')
    ap.add_argument('--systems', required=True); a = ap.parse_args(); systems = a.systems.split(',')
    if a.dry_run:
        rep, _, _ = check(systems); print(json.dumps(rep, ensure_ascii=False, indent=1))
        (A / 'results/pre_test/testB_dryrun.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    else:
        run(systems)
