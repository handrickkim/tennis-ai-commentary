"""Oracle16 2단계(GPU 추론만, 학습 없음). finish-analysis-20261124/constrained_gen.py 의 load·gen_constrained 를 그대로 사용.

순서: 사전 점검(다른 사용자 GPU 프로세스 없음, 해시) → 모델 1회 로드(zverev_alcaraz_match_01 어댑터, 읽기만)
      → V16-R 24개: 일반 그리디 + 제약 생성 → 기존 저장 출력과 24/24 문자열 비교 → 하나라도 다르면 중단
      → TailDense, Oracle-C, Oracle-C+E 순서로 같은 방식 실행
제약 생성: 기존 실험과 같음 — 경기 길이 > 7.9초(gate)면 finish_type 을 랠리 3종으로 제한해 다시 생성, 아니면 일반 출력 그대로.
메모리: 매 생성 뒤 torch.cuda.max_memory_reserved > 11 GiB 면 중단.
출력: runs/<cond>.jsonl, runs/reproduction_check.json, runs/gpu.json, logs/ (이 폴더에만)
"""
from __future__ import annotations
import csv, hashlib, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
FA = EXP / 'finish-analysis-20261124'
sys.path.insert(0, str(FA))
import constrained_gen as cg  # noqa: E402
cs, c3 = cg.cs, cg.c3
FOLD = 'zverev_alcaraz_match_01'
CONDS = ('v16r', 'taildense', 'oracle_c', 'oracle_ce')
LIMIT_GIB = 11.0
G = 1024 ** 3


def sha(b): return hashlib.sha256(b).hexdigest()


def preflight(cfg):
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    if q: raise SystemExit(f'GPU 에 실행 중인 프로세스 있음 — 시작하지 않음:\n{q}')
    assert sha(Path(cfg['labels']).read_bytes()) == cfg['labels_sha256'], '라벨 변경됨'
    for n, h in cfg['adapter_sha256'].items():
        assert sha((Path(cfg['adapter_dir']) / n).read_bytes()) == h, f'어댑터 변경됨: {n}'
    chk = json.loads((HERE / 'results/frame_check.json').read_text())
    for c in CONDS:
        assert sha((HERE / f'results/frame_manifest_{c}.json').read_bytes()) == chk['manifest_sha256'][c], f'manifest 변경됨: {c}'


def main():
    import torch
    cfg = json.loads((HERE / 'config.json').read_text()); preflight(cfg)
    out = HERE / 'runs'; out.mkdir(exist_ok=True)
    if any((out / f'{c}.jsonl').exists() for c in CONDS): raise SystemExit('기존 결과 보존 — runs/*.jsonl 이 이미 있음')
    labels = [r['point_id'] for r in csv.DictReader(open(cfg['labels'], encoding='utf-8-sig'))]
    ocfg = json.loads((FA / 'runs/constrained-gen/config.json').read_text()); gate = ocfg['gates'][FOLD]; mx = ocfg['max_new_tokens']
    stored_plain = {p['clip_id']: p['output'] for p in (json.loads(l) for l in (EXP / 'mm-retrain-prep-20261124/runs/variable16/folds' / FOLD / 'predictions.jsonl').read_text().splitlines()) if p['system'] == 'lora'}
    stored_con = {x['clip_id']: x['after'] for x in (json.loads(l) for l in (FA / 'runs/constrained-gen/constrained' / f'{FOLD}.jsonl').read_text().splitlines())}
    t0 = time.time(); torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0)   # 초기화 전 reset 은 'Invalid device argument'
    _, _, processor, model, test = cg.load(FOLD)
    rows = {r['clip_id']: r for r in test}
    gpu = {'after_load_reserved_gib': round(torch.cuda.memory_reserved(0) / G, 2), 'load_s': round(time.time() - t0, 1), 'per_condition': {}}
    print('loaded', gpu, flush=True)
    for cond in CONDS:
        clips = json.loads((HERE / f'results/frame_manifest_{cond}.json').read_text())['clips']; recs = []; tc = time.time()
        for pid in labels:
            r = rows[pid]; T = cs.dur(r); gated = T > gate
            b, info = c3.encode(processor, clips[pid]); b = {k: v.to(0) for k, v in b.items()}
            plain, st = c3.ft.generate(model, processor, b, max_new_tokens=mx)
            con, cst = cg.gen_constrained(model, processor, b, cg.RALLY, mx) if gated else (plain, None)
            peak = torch.cuda.max_memory_reserved(0) / G
            rec = {'condition': cond, 'clip_id': pid, 'duration_s': round(T, 3), 'gated': gated, 'video_tokens': info['video_tokens'],
                   'plain': plain, 'constrained': con, 'constraint_stats': cst, 'peak_reserved_gib': round(peak, 2)}
            if cond == 'v16r':
                rec['plain_equal_stored'] = plain == stored_plain[pid]; rec['constrained_equal_stored'] = con == stored_con[pid]
            recs.append(rec); print(cond, pid, plain, '|', con, f'{peak:.2f}GiB', rec.get('plain_equal_stored', ''), rec.get('constrained_equal_stored', ''), flush=True)
            if peak > LIMIT_GIB:
                (out / f'{cond}.partial.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))
                raise SystemExit(f'GPU 예약 메모리 {peak:.2f} GiB > {LIMIT_GIB} — 중단')
        (out / f'{cond}.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))
        gpu['per_condition'][cond] = {'seconds': round(time.time() - tc, 1), 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / G, 2)}
        if cond == 'v16r':
            res = {'n': len(recs), 'plain_equal': sum(x['plain_equal_stored'] for x in recs), 'constrained_equal': sum(x['constrained_equal_stored'] for x in recs),
                   'mismatches': [x for x in recs if not (x['plain_equal_stored'] and x['constrained_equal_stored'])]}
            res['passed'] = res['plain_equal'] == res['constrained_equal'] == len(recs) == 24
            (out / 'reproduction_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
            print('REPRODUCTION', {k: v for k, v in res.items() if k != 'mismatches'}, flush=True)
            if not res['passed']: raise SystemExit('V16-R 재현 실패 — 다른 조건 추론 중단')
    gpu['total_s'] = round(time.time() - t0, 1); gpu['max_peak_reserved_gib'] = round(torch.cuda.max_memory_reserved(0) / G, 2)
    (out / 'gpu.json').write_text(json.dumps(gpu, ensure_ascii=False, indent=1)); print('DONE', gpu, flush=True)


if __name__ == '__main__':
    main()
