"""종료 방식 제약 생성 실험 (추론 전용, 학습 없음). 개발용 평가 — 독립 평가 아님.

기존 v3 생성(core3_fold.encode + common.generate, greedy, max_new_tokens=v3 설정)을 그대로 쓰고,
길이 > fold 기준(runs/config.json 에 이미 고정된 gate_seconds)인 포인트에서만 finish_type 값 토큰을
랠리 종료 3종(위너·네트 실수·아웃)으로 이어지는 바이트열로 제한한다. server·point_winner 토큰은 제한하지 않는다.
제한 방식: 매 단계 점수 내림차순으로 후보 토큰을 보며 "생성 바이트열 + 토큰"이 허용 문자열의 접두사인 첫 토큰만 남김
(= 허용 집합 안 greedy). 1순위 토큰이 허용이면 점수를 건드리지 않는다. 값이 끝난 뒤엔 EOS 만 허용.
허용 토큰이 없거나 형식이 깨지면 그대로 무효로 기록한다(정답으로 채우지 않음).

단계:
  --reproduce --fold F : (a) 제한 없는 생성(common.generate 그대로) (b) 6종 모두 허용한 제약기 부착 생성 → 둘 다 기존 v3 출력과 비교
  --check              : 98개 모두 (a)·(b) 가 기존 출력과 문자열 완전 일치해야 통과. 아니면 중단
  --constrained --fold F : check 통과 시에만. 길이 > 기준 포인트에 랠리 3종 제한 생성
  --evaluate           : 지표·짝 비교 → runs/constrained-gen/results.json
산출물: runs/constrained-gen/ (이전 후보 점수 실험 runs/scores, runs/results.json 은 건드리지 않음)
"""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import candidate_scoring as cs  # noqa: E402  (train_v3·core3_fold·gen_preds·metrics·고정 기준 재사용)
tv, c3 = cs.tv, cs.c3
OUT = EXP / 'runs' / 'constrained-gen'
FOLDS = cs.FOLDS
RALLY = ('위너', '네트 실수', '아웃')
MARKER = '"finish_type":"'.encode()
METHOD = {
    'purpose': '개발용 평가 — ZA 80·M01–M04 18 은 이전 개발·검수·분석에 쓰인 데이터로 독립 평가셋이 아님',
    'generation': 'core3_fold.encode(프롬프트·토큰화 동일) + common.generate 와 같은 greedy 설정, max_new_tokens = v3 config 값',
    'constraint': "finish_type 값 바이트열을 허용 문자열(f + '\"}')의 접두사로 제한, 완성 후 EOS 만 허용. server·point_winner 토큰 제한 없음",
    'gate': '이전 실험 runs/config.json 의 fold별 gate_seconds(학습 데이터 서브 종료 최대 길이) 그대로. 길이 > 기준 → 랠리 3종만 허용',
    'reproduction_gate': '제한 없는 생성과 6종 허용 제약기 생성 모두 기존 v3 98개 출력과 문자열 100% 일치해야 제약 단계 진행',
    'invalid_policy': '허용 토큰 없음·형식 오류는 무효로 기록, 정답으로 채우지 않음',
    'no_label_use': '생성·제한에 평가 정답·점수판 사용 안 함',
}


def sha(b): return hashlib.sha256(b).hexdigest()


def _b2u():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1)); cs_ = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs_.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs_)))


class FinishConstraint:
    """transformers LogitsProcessor 호환(callable). allowed=None 이면 형식만 확인하는 6종 허용."""
    def __init__(self, tokenizer, prompt_len, allowed, eos_ids):
        self.tok = tokenizer; self.plen = prompt_len; self.eos = set(eos_ids)
        self.S = [f.encode() + b'"}' for f in allowed]
        bd = {v: k for k, v in _b2u().items()}; self.special = set(tokenizer.all_special_ids)
        self._bd = bd; self._cache = {}
        self.interventions = 0; self.no_valid = 0; self.engaged = False

    def tb(self, i):
        if i not in self._cache:
            if i in self.special or i >= len(self.tok):
                self._cache[i] = None
            else:
                t = self.tok.convert_ids_to_tokens(i)
                self._cache[i] = bytes(self._bd[c] for c in t) if t and all(c in self._bd for c in t) else None
        return self._cache[i]

    def ok(self, gb, i):
        if gb is None:
            return True
        b = self.tb(i)
        if b is None:                                  # 특수 토큰: 값 완성 뒤 EOS 만 허용, 값 진입 전엔 제한 없음
            if MARKER not in gb: return True
            return i in self.eos and gb.split(MARKER, 1)[1] in self.S
        nb = gb + b
        if MARKER not in nb: return True
        v = nb.split(MARKER, 1)[1]
        return any(s.startswith(v) for s in self.S)

    def __call__(self, input_ids, scores):
        import torch
        gen = input_ids[0, self.plen:].tolist()
        parts = [self.tb(i) for i in gen]
        gb = None if any(p is None for p in parts) else b''.join(parts)
        if gb is not None and MARKER in gb: self.engaged = True
        top = int(scores[0].argmax())
        if self.ok(gb, top):
            return scores
        order = torch.argsort(scores[0], descending=True)[:5000].tolist()
        pick = next((i for i in order if self.ok(gb, i)), None)
        mask = torch.full_like(scores, float('-inf'))
        if pick is None:
            self.no_valid += 1; pick = next(iter(self.eos))   # 무효로 끝냄(정답 채우지 않음)
        mask[0, pick] = scores[0, pick]; self.interventions += 1
        return mask


def gen_constrained(model, processor, b, allowed, max_new):
    import torch
    from transformers import LogitsProcessorList
    settings = dict(c3.ft.GENERATION); settings['max_new_tokens'] = max_new
    eos = model.generation_config.eos_token_id; eos = [eos] if isinstance(eos, int) else list(eos)
    fc = FinishConstraint(processor.tokenizer, b['input_ids'].shape[-1], allowed, eos)
    with torch.inference_mode():
        ids = model.generate(**b, **settings, logits_processor=LogitsProcessorList([fc]))
    ans = ids[0, b['input_ids'].shape[-1]:]
    text = processor.decode(ans, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
    return text, {'interventions': fc.interventions, 'no_valid': fc.no_valid, 'engaged': fc.engaged,
                  'generated_tokens': ans.numel(), 'ended_with_eos': int(ans[-1]) in eos if ans.numel() else False}


def load(fold):
    from peft import PeftModel
    cfg = cs.load_cfg(); run, rows, clips = tv.setup(cs.FRAMES)
    processor = c3.ft.load_processor()
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), str(Path(cfg['folds'][fold]['adapter']).parent)); model.eval()
    _, test = c3.split(rows, fold)
    return cfg, clips, processor, model, test


def init_cfg():
    p = OUT / 'config.json'
    base = {'method': METHOD, 'gate_from': str(EXP / 'runs/config.json'), 'gate_config_sha256': sha((EXP / 'runs/config.json').read_bytes()),
            'gates': {f: v['gate_seconds'] for f, v in cs.load_cfg()['folds'].items()},
            'max_new_tokens': None}
    if p.exists():
        cur = json.loads(p.read_text()); assert cur['method'] == METHOD and cur['gate_config_sha256'] == base['gate_config_sha256'], '설정 변경됨'
        return cur
    base['max_new_tokens'] = c3.CONFIG['generation']['max_new_tokens']; base['frozen_at'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    OUT.mkdir(parents=True, exist_ok=True); c3.ft.write_json(p, base); return base


def reproduce(fold):
    out = OUT / 'reproduce' / f'{fold}.jsonl'
    if out.exists(): raise FileExistsError('기존 결과 보존')
    cfg, clips, processor, model, test = load(fold); ocfg = init_cfg(); mx = ocfg['max_new_tokens']
    gp = cs.gen_preds(); recs = []
    for r in test:
        b, _ = c3.encode(processor, clips[r['clip_id']]); b = {k: v.to(0) for k, v in b.items()}
        plain, st = c3.ft.generate(model, processor, b, max_new_tokens=mx)
        proc, pst = gen_constrained(model, processor, b, cs.FINISHES, mx)
        old = gp[r['clip_id']]['output']
        recs.append({'fold': fold, 'clip_id': r['clip_id'], 'stored_v3': old, 'plain': plain, 'with_processor_all6': proc,
                     'plain_equal': plain == old, 'processor_equal': proc == old, 'processor_stats': pst})
        print(r['clip_id'], plain == old, proc == old, pst['interventions'], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))


def check():
    recs = [json.loads(l) for f in FOLDS for l in (OUT / 'reproduce' / f'{f}.jsonl').read_text().splitlines()]
    res = {'n': len(recs), 'plain_equal': sum(x['plain_equal'] for x in recs), 'processor_equal': sum(x['processor_equal'] for x in recs),
           'processor_interventions': sum(x['processor_stats']['interventions'] for x in recs),
           'processor_engaged': sum(x['processor_stats']['engaged'] for x in recs),
           'mismatches': [x for x in recs if not (x['plain_equal'] and x['processor_equal'])]}
    res['passed'] = res['n'] == 98 and res['plain_equal'] == res['processor_equal'] == 98
    c3.ft.write_json(OUT / 'reproduction_check.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'mismatches'}, ensure_ascii=False), '통과' if res['passed'] else '불일치 — 중단')
    return res['passed']


def constrained(fold):
    if not json.loads((OUT / 'reproduction_check.json').read_text())['passed']:
        raise SystemExit('재현 검사 미통과 — 제약 단계 금지')
    out = OUT / 'constrained' / f'{fold}.jsonl'
    if out.exists(): raise FileExistsError('기존 결과 보존')
    cfg, clips, processor, model, test = load(fold); ocfg = init_cfg(); gate = ocfg['gates'][fold]
    rep = {json.loads(l)['clip_id']: json.loads(l) for l in (OUT / 'reproduce' / f'{fold}.jsonl').read_text().splitlines()}
    recs = []
    for r in test:
        T = cs.dur(r); gated = T > gate
        if gated:
            b, _ = c3.encode(processor, clips[r['clip_id']]); b = {k: v.to(0) for k, v in b.items()}
            text, st = gen_constrained(model, processor, b, RALLY, ocfg['max_new_tokens'])
        else:
            text, st = rep[r['clip_id']]['plain'], None
        recs.append({'fold': fold, 'clip_id': r['clip_id'], 'duration_s': round(T, 3), 'gate_s': gate, 'gated': gated,
                     'before': rep[r['clip_id']]['plain'], 'after': text, 'stats': st})
        if gated: print(r['clip_id'], round(T, 1), rep[r['clip_id']]['plain'], '→', text, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))


def evaluate():
    run, rows, clips = tv.setup(cs.FRAMES); R = {r['clip_id']: r for r in rows}; cfg = cs.load_cfg()
    recs = [json.loads(l) for f in FOLDS for l in (OUT / 'constrained' / f'{f}.jsonl').read_text().splitlines()]
    def pp(text, r):
        m, pred, gold = c3.score(text, r)
        d = {'server': pred['server'], 'winner': pred['point_winner'], 'finish': pred['finish_type'], 'valid': m['json_parsed']}
        if d['finish'] is None: d['group_serve'] = None   # 무효 출력은 서브/랠리 구분에서도 오답 처리
        return d
    sysd = {'v3_generated': [], 'constrained': [], 'length_rule_only': []}
    for x in recs:
        r = R[x['clip_id']]
        sysd['v3_generated'].append((r, pp(x['before'], r))); sysd['constrained'].append((r, pp(x['after'], r)))
        sysd['length_rule_only'].append((r, {'group_serve': x['duration_s'] <= cfg['folds'][x['fold']]['rule_threshold_seconds']}))
    za = lambda it: [(r, p) for r, p in it if r['session_id'] == 'zverev_alcaraz_match_01']
    mm = lambda it: [(r, p) for r, p in it if r['session_id'] != 'zverev_alcaraz_match_01']
    res = {'note': METHOD['purpose'], 'n': len(recs),
           'systems': {k: {'all': cs.metrics(v), 'ZA': cs.metrics(za(v)), 'M01-M04': cs.metrics(mm(v))} for k, v in sysd.items()}}
    g = [(x, R[x['clip_id']], pa, pb) for x, (_, pb), (_, pa) in zip(recs, sysd['v3_generated'], sysd['constrained']) if x['gated']]
    res['gate'] = {
        'gated_points': len(g), 'gated_ZA': sum(r['session_id'] == 'zverev_alcaraz_match_01' for _, r, _, _ in g),
        'gated_and_v3_pred_serve_end': sum(cs.is_serve(pb['finish']) for _, _, _, pb in g),
        'finish_changed': sum(pa['finish'] != pb['finish'] for _, _, pa, pb in g),
        'winner_changed': sum(pa['winner'] != pb['winner'] for _, _, pa, pb in g),
        'server_changed': sum(pa['server'] != pb['server'] for _, _, pa, pb in g),
        'invalid_after': sum(not pa['valid'] or pa['finish'] not in RALLY for _, _, pa, _ in g),
        'no_valid_token_events': sum((x['stats'] or {}).get('no_valid', 0) for x, _, _, _ in g),
        'interventions': sum((x['stats'] or {}).get('interventions', 0) for x, _, _, _ in g),
        'gold_serve_end_removed': [{'clip': x['clip_id'], 'gold': r['finish_type'], 'dur': x['duration_s'], 'gate': x['gate_s']}
                                   for x, r, _, _ in g if cs.is_serve(r['finish_type'])],
        'changed_points': [{'clip': x['clip_id'], 'dur': x['duration_s'], 'gold': f"{r['point_winner']}/{r['finish_type']}", 'server': pb['server'],
                            'before': f"{pb['winner']}/{pb['finish']}", 'after': f"{pa['winner']}/{pa['finish']}",
                            'finish_now_correct': pa['finish'] == r['finish_type'], 'winner_correct': pa['winner'] == r['point_winner']}
                           for x, r, pa, pb in g if pa['finish'] != pb['finish']],
        'gated_correct_before_wrong_after': [x['clip_id'] for x, r, pa, pb in g if pb['finish'] == r['finish_type'] and pa['finish'] != r['finish_type']],
    }
    pair = {}
    for key, fn in (('finish', lambda r, p: p['finish'] == r['finish_type']), ('winner', lambda r, p: p['winner'] == r['point_winner']),
                    ('serve_vs_rally', lambda r, p: p['finish'] is not None and cs.is_serve(p['finish']) == cs.is_serve(r['finish_type'])),
                    ('all3', lambda r, p: p['server'] == r['server_position'] and p['winner'] == r['point_winner'] and p['finish'] == r['finish_type'])):
        a = [fn(r, p) for r, p in sysd['constrained']]; b = [fn(r, p) for r, p in sysd['v3_generated']]
        ao = sum(x and not y for x, y in zip(a, b)); bo = sum(y and not x for x, y in zip(a, b))
        pair[key] = {'constrained_only': ao, 'v3_only': bo, 'sign_test_p': round(c3.sign_test(ao, bo), 4)}
    res['paired_constrained_vs_v3'] = pair
    res['finish_confusion_ZA'] = {k: dict(Counter(f"{r['finish_type']} → {p['finish']}" for r, p in za(v)).most_common()) for k, v in sysd.items() if k != 'length_rule_only'}
    c3.ft.write_json(OUT / 'results.json', res)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    for k in ('reproduce', 'check', 'constrained', 'evaluate'): g.add_argument('--' + k, action='store_true')
    ap.add_argument('--fold'); a = ap.parse_args()
    if a.reproduce: reproduce(a.fold)
    elif a.check: sys.exit(0 if check() else 3)
    elif a.constrained: constrained(a.fold)
    else: evaluate()
