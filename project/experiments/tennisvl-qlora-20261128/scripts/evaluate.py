"""A Base / B 기존 F42 / C 신규 QLoRA 비교 평가.
데이터: tvl_val(개발·모델 선택), tvl_test(공식 20경기, --final 에서만·1회), za2(ZA 2세트 50 = 개발 데이터, 독립 아님), af(AF 122, --final 에서만·1회, 선택에 사용 금지)
프롬프트: A·C = PROMPT5(5항목), B = F42 학습 프롬프트(core3 PROMPT, 3항목) — B 의 end_phase 는 finish_type 에서 파생(서브 에이스·서비스 위너·더블폴트 → 서브 종료)
정답 라벨은 채점에만 쓰고 모델 입력에 넣지 않는다. 결과 파일이 있으면 덮어쓰지 않는다.
사용: python evaluate.py --data tvl_val --systems base,f42,r1/epoch1,r1/epoch2 [--final]"""
from __future__ import annotations
import argparse, csv, json, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent
sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(EXP / 'multimodal-core3-20261122'))
import train as T  # noqa: E402
c3 = T.c3; ft = c3.ft
PROMPT3 = c3.PROMPT   # 원래 core3 프롬프트(F42 학습 프롬프트) — train 모듈 import 시점에는 아직 바뀌지 않음
F42 = EXP / 'za-adapt-20261125/runs/B/adapters/za_set2_eval'
AF = EXP / 'af-independent-eval-20261125'
SERVE_END = ('서브 에이스', '서비스 위너', '더블폴트')
FINAL_ONLY = ('tvl_test', 'af')
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def load_data(name):
    if name.startswith('tvl_'):
        man = json.loads((ROOT / 'data/frame_manifest.json').read_text())['clips']
        rows = T.rd(ROOT / f"data/{name.split('_')[1]}.jsonl"); out = []
        for r in rows:
            if r['clip_id'] not in man: continue
            out.append({'id': r['clip_id'], 'clip': man[r['clip_id']], 'gold': r['target'], 'gold_desc': r.get('target_desc'), 'match_id': r['match_id']})
        return out
    if name == 'za2':
        man = json.loads((EXP / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']
        rows = [r for r in T.rd(EXP / 'hier-finish-20261125/data/view_za_split.jsonl') if r['session_id'] == 'za_set2_eval']
        return [{'id': r['clip_id'], 'clip': man[r['clip_id']], 'match_id': 'ZA',
                 'gold': {'server': r['server_position'], 'point_winner': r['point_winner'], 'end_phase': '서브 종료' if r['finish_type'] in SERVE_END else '랠리 종료',
                          'finish_type': r['finish_type']}} for r in rows]
    if name == 'af':
        man = json.loads((AF / 'eval-20261126/frame_manifest_af.json').read_text())['clips']
        fr = json.loads((AF / 'labels/freeze-20261126-052014.json').read_text()); ids = fr['eval_point_ids']
        lab = {r['point_id']: r for r in csv.DictReader(open(AF / 'labels/frozen/labels_af-20261126-052014.csv', encoding='utf-8-sig'))}
        return [{'id': p, 'clip': man[p], 'match_id': 'AF',
                 'gold': {'server': lab[p]['server'], 'point_winner': lab[p]['point_winner'], 'end_phase': lab[p]['end_phase'], 'finish_type': lab[p]['finish_type']}} for p in ids]
    raise ValueError(name)


def norm_pred(system, p):
    p = p or {}
    out = {k: p.get(k) for k in T.KEYS}
    if system == 'f42':
        f = p.get('finish_type'); out['finish_type'] = f
        out['end_phase'] = None if f is None else ('서브 종료' if f in SERVE_END else '랠리 종료')
        out['shot_count'] = out['last_shot'] = None   # F42 가 학습하지 않은 필드
    try: out['shot_count'] = int(out['shot_count']) if out['shot_count'] is not None else None
    except (TypeError, ValueError): out['shot_count'] = None
    return out


def f1_macro(pairs, labels):
    fs = []
    for c in labels:
        tp = sum(g == c and p == c for g, p in pairs); fp = sum(g != c and p == c for g, p in pairs); fn = sum(g == c and p != c for g, p in pairs)
        fs.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return round(sum(fs) / len(fs), 4)


def metrics(recs, gold_key='gold'):
    R = [r for r in recs if r.get(gold_key)]; n = len(R); M = {'n': n}
    if not n: return M
    g = lambda r, k: r[gold_key].get(k)
    M['json_parsed'] = sum(r['parsed'] for r in R)
    for k in ('server', 'point_winner', 'end_phase', 'last_shot'):
        rr = [r for r in R if g(r, k) is not None]
        if not rr: continue
        if R[0]['system'] == 'f42' and k == 'last_shot': M[k] = '해당 없음(F42 미학습)'; continue
        M[k] = {'acc': round(sum(r['pred'][k] == g(r, k) for r in rr) / len(rr), 4), 'correct': sum(r['pred'][k] == g(r, k) for r in rr), 'n': len(rr)}
    pw = [r for r in R if g(r, 'point_winner')]
    rel = lambda r, pos: None if pos is None else ('서버 득점' if pos == g(r, 'server') else '리시버 득점')
    pairs = [(rel(r, g(r, 'point_winner')), rel(r, r['pred']['point_winner'])) for r in pw]
    M['point_winner'].update({'macro_f1_server_vs_receiver': f1_macro(pairs, ('서버 득점', '리시버 득점')), 'macro_f1_position': f1_macro([(g(r, 'point_winner'), r['pred']['point_winner']) for r in pw], ('위쪽', '아래쪽')),
                              'pred_server_win_rate': round(sum(p == '서버 득점' for _, p in pairs) / n, 4), 'gold_server_win_rate': round(sum(x == '서버 득점' for x, _ in pairs) / n, 4),
                              'confusion_gold_x_pred': {f'{a}→{b}': v for (a, b), v in sorted(Counter(pairs).items(), key=str)}})
    if isinstance(M.get('end_phase'), dict):
        ep = [(g(r, 'end_phase'), r['pred']['end_phase']) for r in R if g(r, 'end_phase')]
        M['end_phase'].update({'macro_f1': f1_macro(ep, ('서브 종료', '랠리 종료')), 'confusion_gold_x_pred': {f'{a}→{b}': v for (a, b), v in sorted(Counter(ep).items(), key=str)}})
    if isinstance(M.get('last_shot'), dict):
        ls = [(g(r, 'last_shot'), r['pred']['last_shot']) for r in R if g(r, 'last_shot')]
        M['last_shot'].update({'macro_f1': f1_macro(ls, ('서브', '포핸드', '백핸드')), 'confusion_gold_x_pred': {f'{a}→{b}': v for (a, b), v in sorted(Counter(ls).items(), key=str)}})
    sc = [r for r in R if g(r, 'shot_count') is not None]
    if sc and not all(r['pred']['shot_count'] is None for r in sc):
        err = [abs((r['pred']['shot_count'] if r['pred']['shot_count'] is not None else 0) - g(r, 'shot_count')) for r in sc]
        M['shot_count'] = {'mae': round(sum(err) / len(err), 3), 'exact': round(sum(e == 0 for e in err) / len(err), 4), 'within1': round(sum(e <= 1 for e in err) / len(err), 4), 'n': len(sc),
                           'invalid_pred': sum(r['pred']['shot_count'] is None for r in sc), 'pred_dist': dict(sorted(Counter(r['pred']['shot_count'] for r in sc).items(), key=str))}
    elif sc: M['shot_count'] = '해당 없음(F42 미학습)'
    k3 = [k for k in ('server', 'point_winner', 'end_phase') if isinstance(M.get(k), dict)]
    M['server+winner+end_phase'] = round(sum(all(r['pred'][k] == g(r, k) for k in k3) for r in R) / n, 4)
    return M


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--systems', required=True); ap.add_argument('--final', action='store_true')
    ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    if a.data in FINAL_ONLY and not a.final: raise SystemExit(f'{a.data} 는 최종 설정 확정 후 --final 로 한 번만 평가')
    import torch
    from peft import PeftModel
    T.gpu_free_or_exit(); items = load_data(a.data)[:a.limit or None]; systems = a.systems.split(',')
    out_dir = ROOT / 'results/eval'; out_dir.mkdir(parents=True, exist_ok=True)
    outs = {s: out_dir / f"{a.data}__{s.replace('/', '-')}.jsonl" for s in systems}
    for s, p in outs.items():
        if p.exists(): raise FileExistsError(f'기존 결과 보존(재평가 금지): {p}')
    processor = ft.load_processor(); model = ft.load_base(training=False)
    adapters = {s: (F42 if s == 'f42' else ROOT / 'runs' / s.split('/')[0] / 'adapters' / s.split('/')[1]) for s in systems if s != 'base'}
    first = True
    for s, path in adapters.items():
        if first: model = PeftModel.from_pretrained(model, path, adapter_name=s); first = False
        else: model.load_adapter(path, adapter_name=s)
    model.eval(); torch.cuda.reset_peak_memory_stats(0); t0 = time.time(); recs = {s: [] for s in systems}
    for i, it in enumerate(items):
        enc = {}
        for pname, prompt in (('p5', T.PROMPT5), ('p3', PROMPT3)):
            if pname == 'p3' and 'f42' not in systems: continue
            c3.PROMPT = prompt; b, info = c3.encode(processor, it['clip']); enc[pname] = ({k: v.to(0) for k, v in b.items()}, info)
        for s in systems:
            b, info = enc['p3' if s == 'f42' else 'p5']
            if s == 'base':
                if adapters:
                    with model.disable_adapter(): text, st = ft.generate(model, processor, b, max_new_tokens=64)
                else: text, st = ft.generate(model, processor, b, max_new_tokens=64)
            else:
                model.set_adapter(s); text, st = ft.generate(model, processor, b, max_new_tokens=64)
            strict, p = c3.parse(text)
            recs[s].append({'id': it['id'], 'match_id': it['match_id'], 'system': s, 'output': text, 'parsed': p is not None, 'strict': strict, 'pred': norm_pred(s, p),
                            'gold': it['gold'], 'gold_desc': it.get('gold_desc'), 'frames': len(it['clip']['frames']), 'video_tokens': info['video_tokens']})
        if i % 25 == 0: print(i, len(items), it['id'], {s: recs[s][-1]['output'][:90] for s in systems}, f'{time.time() - t0:.0f}s', flush=True)
    peak = round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 2); secs = round(time.time() - t0, 1)
    summary = {}
    for s in systems:
        outs[s].write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs[s]))
        summary[s] = {'gold': metrics(recs[s])}
        if a.data == 'tvl_test': summary[s]['gold_desc(독립 기술형 주석)'] = metrics(recs[s], 'gold_desc')
    meta = {'data': a.data, 'n': len(items), 'systems': systems, 'adapters': {k: str(v) for k, v in adapters.items()}, 'seconds': secs, 'peak_reserved_gib': peak,
            'final_run': a.final, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
    ft.write_json(out_dir / f"{a.data}__summary__{'_'.join(s.replace('/', '-') for s in systems)}.json", {'meta': meta, 'metrics': summary})
    print(json.dumps({'meta': meta, 'metrics': summary}, ensure_ascii=False, indent=1)[:6000])


if __name__ == '__main__':
    main()
