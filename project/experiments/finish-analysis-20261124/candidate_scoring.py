"""종료 방식 최소 실험 — 길이 기준 + 후보 조건부 로그 확률 (추론 전용, 학습 없음). 개발용 평가.

재사용: core3_fold.encode(answer=...) 로 학습 때와 같은 방식의 프롬프트+정답 토큰열 구성, train_v3.setup 로 view·variable16 manifest
        해시 검사, common.load_base/load_processor, 기존 v3 fold 어댑터(읽기만).
단계(순서 고정):
  --freeze           : 방법·fold별 길이 기준(학습 데이터만으로 결정)·입력 해시를 runs/config.json 에 고정 (있으면 거부)
  --score --fold F   : fold F 평가 포인트마다 12개 후보 (서버=기존 v3 생성값 고정, 득점 선수 2 × 종료 방식 6) 로그 확률
                       + 생성 결과 후보의 teacher-forcing argmax 재현 검사. runs/scores/F.jsonl (있으면 거부)
  --evaluate         : (1) 길이 기준 없이 후보 argmax vs 기존 생성 결과 일치율 → 95% 미만이면 여기서 중단
                       (2) 통과 시 길이 기준 적용 결과, 길이 규칙, 기존 v3 를 같은 포인트에서 비교 → runs/results.json
후보 선택에는 평가 정답·점수판을 쓰지 않는다. 길이 = 포인트 구간 길이(window, 모델 입력 쪽 정보).
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parent
RUNS = EXP / 'runs'
PREP = EXP.parent / 'mm-retrain-prep-20261124'
sys.path.insert(0, str(PREP))
import train_v3 as tv  # noqa: E402  (core3_fold 경로·전역값 설정 포함)
c3 = tv.c3
FRAMES = 'variable16'
V3 = PREP / 'runs' / FRAMES
FOLDS = tv.FOLDS
SIDES = ('위쪽', '아래쪽')
FINISHES = tuple(c3.FINISHES)
SERVE_END = ('서브 에이스', '서비스 위너', '더블폴트')
METHOD = {
    'purpose': '개발용 평가 — ZA 80·M01–M04 18 은 이전 개발·검수·분석에 쓰인 데이터로 독립 평가셋이 아님',
    'model': 'Qwen3-VL-4B-Instruct NF4 + 기존 v3 fold 어댑터(가중치 변경 없음), variable16 프레임, core3 프롬프트 그대로',
    'candidates': '서버 = 기존 v3 생성 출력의 server(모델 출력) 고정, point_winner ∈ {위쪽, 아래쪽} × finish_type ∈ 6종 = 12개',
    'candidate_text': "core3_fold.target_of 와 같은 compact JSON (학습 정답 형식과 동일)",
    'score': '조건부 로그 확률 합 log P(정답 토큰열 | 영상+프롬프트), 정답 토큰열 = 어시스턴트 내용 + <|im_end|> (뒤 줄바꿈 제외). '
             '길이 정규화 없음(완결 시퀀스 확률). 토큰 평균은 진단용으로만 기록',
    'numerics': 'bf16 모델, generate 와 같은 dtype(autocast 없음), log_softmax 는 float32',
    'consistency_gate': '길이 기준 없는 12후보 argmax (winner, finish) 가 기존 생성 결과와 일치하는 비율 ≥ 0.95 이어야 다음 단계 진행',
    'length_gate': 'fold별 학습 데이터(c3.split 학습 쪽)의 서브 종료(에이스·서비스 위너·더블폴트) 최대 구간 길이. 평가 포인트 길이 > 기준 → 서브 종료 3종 후보 제외',
    'length_rule_baseline': 'fold별 학습 데이터에서 서브/랠리 정확도가 최대인 길이 임계값(동률이면 가장 작은 값). 길이 ≤ 임계값 → 서브 종료. 그룹만 예측',
    'no_label_use': '후보 선택에 평가 정답·점수판 사용 안 함. 정답은 채점에만 사용',
    'fixed_before_run': '실행 결과를 보고 기준·점수 계산법을 바꾸지 않음',
}


def sha(b): return hashlib.sha256(b).hexdigest()
def dur(r): return (r['window'][1] - r['window'][0]) / r['source_fps']
def is_serve(f): return f in SERVE_END
def cand_text(server, winner, finish):
    return json.dumps({'server': server, 'point_winner': winner, 'finish_type': finish}, ensure_ascii=False, separators=(',', ':'))


def gen_preds():
    """기존 v3 생성 결과(읽기만, 고정 해시 확인)."""
    frozen = json.loads((V3 / 'results/video_only_frozen.json').read_text())
    out = {}
    for f in FOLDS:
        p = V3 / 'folds' / f / 'predictions.jsonl'
        assert sha(p.read_bytes()) == frozen['sha256'][str(p)], f'v3 예측 파일 변경됨 {p}'
        for l in p.read_text().splitlines():
            x = json.loads(l)
            if x['system'] == 'lora':
                out[x['clip_id']] = x
    return out


def freeze():
    cfg_p = RUNS / 'config.json'
    if cfg_p.exists():
        raise SystemExit('이미 고정됨 — 덮어쓰지 않음')
    run, rows, clips = tv.setup(FRAMES)
    folds = {}
    for f in FOLDS:
        train, test = c3.split(rows, f)
        gate = max(dur(r) for r in train if is_serve(r['finish_type']))
        ts = sorted({round(dur(r), 3) for r in train})
        rule = max(ts, key=lambda t: (sum((dur(r) <= t) == is_serve(r['finish_type']) for r in train), -t))
        ad = V3 / 'adapters' / f / 'adapter_model.safetensors'
        folds[f] = {'train': len(train), 'test': len(test), 'gate_seconds': round(gate, 3), 'rule_threshold_seconds': rule,
                    'adapter': str(ad), 'adapter_sha256': sha(ad.read_bytes())}
    cfg = {'method': METHOD, 'frames': FRAMES, 'view_sha256': tv.CFG['view_sha256'],
           'frame_manifest_sha256': tv.CFG['frame_manifest_sha256'][FRAMES],
           'v3_predictions_frozen_sha256': sha((V3 / 'results/video_only_frozen.json').read_bytes()),
           'folds': folds, 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S')}
    c3.ft.write_json(cfg_p, cfg); print(json.dumps(folds, ensure_ascii=False, indent=1))


def load_cfg():
    cfg = json.loads((RUNS / 'config.json').read_text())
    assert cfg['method'] == METHOD, '방법 설정 변경됨'
    for f, v in cfg['folds'].items():
        assert sha(Path(v['adapter']).read_bytes()) == v['adapter_sha256'], f'어댑터 변경됨 {f}'
    return cfg


def score_fold(fold):
    import torch
    from peft import PeftModel
    cfg = load_cfg(); out = RUNS / 'scores' / f'{fold}.jsonl'
    if out.exists():
        raise FileExistsError('기존 결과 보존')
    out.parent.mkdir(parents=True, exist_ok=True)
    run, rows, clips = tv.setup(FRAMES)
    gp = gen_preds(); _, test = c3.split(rows, fold)
    processor = c3.ft.load_processor()
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), cfg['folds'][fold]['adapter'].rsplit('/', 1)[0]); model.eval()
    nl = processor.tokenizer.encode('\n', add_special_tokens=False)
    torch.cuda.reset_peak_memory_stats(0); recs = []; t0 = time.perf_counter()
    for r in test:
        g = gp[r['clip_id']]; server = g['pred'].get('server')
        if server not in SIDES:
            raise RuntimeError(f"생성 server 파싱 불가 {r['clip_id']}")
        cands = []
        for w in SIDES:
            for fi in FINISHES:
                b, info = c3.encode(processor, clips[r['clip_id']], cand_text(server, w, fi))
                lab = b.pop('labels')[0]
                if lab[-len(nl):].tolist() == nl:          # 템플릿 뒤 줄바꿈은 생성 대상이 아님
                    lab[-len(nl):] = -100
                with torch.inference_mode():
                    logits = model(**{k: v.to(0) for k, v in b.items()}).logits[0].float()
                pos = (lab != -100).nonzero().squeeze(1).to(0)
                tgt = lab.to(0)[pos]
                lp = torch.log_softmax(logits[pos - 1], -1)
                tok = lp.gather(1, tgt[:, None]).squeeze(1)
                tf_argmax_ok = bool((lp.argmax(-1) == tgt).all())
                cands.append({'winner': w, 'finish': fi, 'logp': float(tok.sum()), 'n_tokens': int(tgt.numel()),
                              'mean_logp': float(tok.mean()), 'tf_argmax_all': tf_argmax_ok})
        recs.append({'fold': fold, 'clip_id': r['clip_id'], 'duration_s': round(dur(r), 3), 'server_generated': server,
                     'generated': {'winner': g['pred'].get('point_winner'), 'finish': g['pred'].get('finish_type'), 'output': g['output']},
                     'candidates': cands})
        best = max(cands, key=lambda c: c['logp'])
        print(f"{r['clip_id']} gen={g['pred'].get('point_winner')}/{g['pred'].get('finish_type')} argmax={best['winner']}/{best['finish']}", flush=True)
    out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))
    g = c3.ft.gpu_memory()
    c3.ft.write_json(RUNS / 'scores' / f'{fold}.meta.json', {'seconds': round(time.perf_counter() - t0, 1), 'n': len(recs),
                     'peak_allocated_gib': round(g['peak_allocated_bytes'] / 2**30, 2), 'peak_reserved_gib': round(g['peak_reserved_bytes'] / 2**30, 2),
                     'sha256': sha(out.read_bytes())})


def metrics(items):
    """items: (gold row, pred dict{server,winner,finish} | group-only)"""
    n = len(items); m = Counter()
    for r, p in items:
        gs = is_serve(r['finish_type'])
        if p.get('finish') is not None:
            m['serve_vs_rally'] += is_serve(p['finish']) == gs
            m['finish'] += p['finish'] == r['finish_type']
            m['pred_service_winner'] += p['finish'] == '서비스 위너'
        else:
            m['serve_vs_rally'] += p['group_serve'] == gs
        if p.get('winner') is not None:
            sw = r['point_winner'] == r['server_position']
            m['server'] += p['server'] == r['server_position']
            m['winner'] += p['winner'] == r['point_winner']
            m['all3'] += p['server'] == r['server_position'] and p['winner'] == r['point_winner'] and p['finish'] == r['finish_type']
            m['pred_server_wins'] += p['winner'] == p['server']
            m['winner_ok_server_won'] += sw and p['winner'] == r['point_winner']
            m['winner_ok_receiver_won'] += (not sw) and p['winner'] == r['point_winner']
    m['n'] = n; m['gold_server_wins'] = sum(r['point_winner'] == r['server_position'] for r, _ in items)
    m['gold_receiver_wins'] = n - m['gold_server_wins']; m['gold_service_winner'] = sum(r['finish_type'] == '서비스 위너' for r, _ in items)
    m['gold_serve_end'] = sum(is_serve(r['finish_type']) for r, _ in items)
    return dict(m)


def evaluate():
    cfg = load_cfg(); run, rows, clips = tv.setup(FRAMES); R = {r['clip_id']: r for r in rows}
    recs = []
    for f in FOLDS:
        p = RUNS / 'scores' / f'{f}.jsonl'; meta = json.loads((RUNS / 'scores' / f'{f}.meta.json').read_text())
        assert sha(p.read_bytes()) == meta['sha256']
        recs += [json.loads(l) for l in p.read_text().splitlines()]
    res = {'note': METHOD['purpose'], 'n': len(recs)}
    # (1) 정상 동작·일치율
    def argmax(cs): return max(cs, key=lambda c: c['logp'])
    agree = [(x['generated']['winner'], x['generated']['finish']) == (argmax(x['candidates'])['winner'], argmax(x['candidates'])['finish']) for x in recs]
    agree_mean = [(x['generated']['winner'], x['generated']['finish']) == (max(x['candidates'], key=lambda c: c['mean_logp'])['winner'],
                                                                          max(x['candidates'], key=lambda c: c['mean_logp'])['finish']) for x in recs]
    gen_c = [next((c for c in x['candidates'] if (c['winner'], c['finish']) == (x['generated']['winner'], x['generated']['finish'])), None) for x in recs]
    res['consistency'] = {
        'agreement_sum_logp': round(sum(agree) / len(recs), 4), 'agree': sum(agree),
        'agreement_mean_logp_diagnostic': round(sum(agree_mean) / len(recs), 4),
        'generated_output_is_candidate_format': sum(c is not None for c in gen_c),
        'generated_candidate_teacher_forced_argmax_reproduces': sum(bool(c and c['tf_argmax_all']) for c in gen_c),
        'tokens_per_finish': {fi: sorted({c['n_tokens'] for x in recs for c in x['candidates'] if c['finish'] == fi}) for fi in FINISHES},
        'disagreements': [{'clip': x['clip_id'], 'generated': x['generated'], 'argmax': {k: argmax(x['candidates'])[k] for k in ('winner', 'finish', 'logp')},
                           'generated_logp': next((c['logp'] for c in x['candidates'] if (c['winner'], c['finish']) == (x['generated']['winner'], x['generated']['finish'])), None)}
                          for x, a in zip(recs, agree) if not a],
    }
    res['consistency']['passed'] = res['consistency']['agreement_sum_logp'] >= 0.95
    if not res['consistency']['passed']:
        c3.ft.write_json(RUNS / 'results.json', res)
        print(json.dumps(res['consistency'], ensure_ascii=False, indent=1)); print('일치율 95% 미만 — 길이 기준 실험 중단'); return
    # (2) 시스템 비교 (같은 98 포인트)
    systems = {'v3_generated': [], 'candidate_argmax_no_gate': [], 'candidate_with_length_gate': [], 'length_rule_only': []}
    removed = []
    for x in recs:
        r = R[x['clip_id']]; fc = cfg['folds'][x['fold']]; s = x['server_generated']; T = x['duration_s']
        systems['v3_generated'].append((r, {'server': s, 'winner': x['generated']['winner'], 'finish': x['generated']['finish']}))
        a = argmax(x['candidates']); systems['candidate_argmax_no_gate'].append((r, {'server': s, 'winner': a['winner'], 'finish': a['finish']}))
        gated = T > fc['gate_seconds']
        allowed = [c for c in x['candidates'] if not (gated and is_serve(c['finish']))]
        b = argmax(allowed); systems['candidate_with_length_gate'].append((r, {'server': s, 'winner': b['winner'], 'finish': b['finish'], 'gated': gated}))
        systems['length_rule_only'].append((r, {'group_serve': T <= fc['rule_threshold_seconds']}))
        if gated and is_serve(r['finish_type']):
            removed.append({'clip': x['clip_id'], 'gold': r['finish_type'], 'duration_s': T, 'gate_s': fc['gate_seconds']})
    za = lambda items: [(r, p) for r, p in items if r['session_id'] == 'zverev_alcaraz_match_01']
    mm = lambda items: [(r, p) for r, p in items if r['session_id'] != 'zverev_alcaraz_match_01']
    res['systems'] = {k: {'all': metrics(v), 'ZA': metrics(za(v)), 'M01-M04': metrics(mm(v))} for k, v in systems.items()}
    gl = systems['candidate_with_length_gate']
    res['gate'] = {'applied': sum(p['gated'] for _, p in gl), 'applied_ZA': sum(p['gated'] for r, p in za(gl)),
                   'gold_serve_end_removed': removed,
                   'thresholds': {f: {'gate_s': v['gate_seconds'], 'rule_s': v['rule_threshold_seconds']} for f, v in cfg['folds'].items()}}
    # 짝 비교 (게이트 결합 vs 기존 v3)
    pair = {}
    for key, fn in (('finish', lambda r, p: p['finish'] == r['finish_type']), ('winner', lambda r, p: p['winner'] == r['point_winner']),
                    ('serve_vs_rally', lambda r, p: is_serve(p['finish']) == is_serve(r['finish_type'])),
                    ('all3', lambda r, p: p['server'] == r['server_position'] and p['winner'] == r['point_winner'] and p['finish'] == r['finish_type'])):
        a = [fn(r, p) for r, p in gl]; b = [fn(r, p) for r, p in systems['v3_generated']]
        ao = sum(x and not y for x, y in zip(a, b)); bo = sum(y and not x for x, y in zip(a, b))
        pair[key] = {'gate_only_correct': ao, 'v3_only_correct': bo, 'sign_test_p': round(c3.sign_test(ao, bo), 4)}
    res['paired_gate_vs_v3'] = pair
    conf = Counter(f"{r['finish_type']} → {p['finish']}" for r, p in za(gl))
    res['finish_confusion_ZA_gate'] = dict(conf.most_common())
    res['changed_by_gate'] = [{'clip': x['clip_id'], 'dur': x['duration_s'], 'gold': R[x['clip_id']]['finish_type'], 'gold_winner_is_server': R[x['clip_id']]['point_winner'] == x['server_generated'],
                               'before': f"{n0['winner']}/{n0['finish']}", 'after': f"{p['winner']}/{p['finish']}"}
                              for x, (_, n0), (_, p) in zip(recs, systems['candidate_argmax_no_gate'], gl) if (n0['winner'], n0['finish']) != (p['winner'], p['finish'])]
    c3.ft.write_json(RUNS / 'results.json', res)
    print(json.dumps({k: v for k, v in res.items() if k not in ('changed_by_gate',)}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze', action='store_true'); g.add_argument('--score', action='store_true'); g.add_argument('--evaluate', action='store_true')
    ap.add_argument('--fold')
    a = ap.parse_args()
    if a.freeze: freeze()
    elif a.score: score_fold(a.fold)
    else: evaluate()
