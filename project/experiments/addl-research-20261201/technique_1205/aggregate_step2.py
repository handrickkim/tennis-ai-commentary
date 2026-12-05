"""CPU 전용. 8791 ② 추가 검수(불일치 21건) 집계 → 사전 규칙(정밀도 0.8)으로 최종 클래스 결정 → TC/TS 학습·평가 클립 ID 확정(프레임 추출·학습 없음).
- 원본 판정표·검수 항목은 읽기만 한다. 결과는 audit_step2_1205/ (있으면 거부).
- 사용자 확인 해석(12-05): T045·T051·T053·T059·T060 은 '불일치'로 저장됐으나 수정 기술 = 로브 = 메타 → 사용자가 "실제 기술은 로브"라고 확인 → 일치로 집계.
  원 입력 그대로 본 엄격 집계도 함께 보고한다.
- 사전 규칙: 정밀도 = 일치/(일치+불일치), 판단불가 분모 제외, 0.8 미만 → 제외 또는 병합(LABEL_DEFINITIONS_1205.md §4). 병합 대신 제외를 택한다(근거는 보고서).
- 평가: 기술별 40, 검수 클립(확정 라벨) 우선 포함, 나머지는 평가 경기·B 학습 제외 후보에서 seed 1205로 채움. 학습: 실험 학습 경기, 경기당 기술별 ≤5, 기술별 150.
usage: tennis-vlm-env/bin/python -I -B aggregate_step2.py"""
import csv, hashlib, io, json, math, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent; A = H.parent; X = A.parent; OUT = H / 'audit_step2_1205'
if OUT.exists(): sys.exit('audit_step2_1205/ 이미 있음 — 덮어쓰지 않음')
raw = (H / 'review_data/label_review.csv').read_bytes(); rows = {r['item']: r for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''))}
items = {it['item']: it for it in json.loads((H / 'audit/audit_items.json').read_text())['items']}
targets = [r['item'] for r in csv.DictReader(open(H / 'audit_result_1205/step2_targets_21.csv', encoding='utf-8-sig'))]
KO = {'serve': '서브', 'ground': '그라운드', 'slice': '슬라이스', 'volley': '발리', 'smash': '스매시', 'drop': '드롭샷', 'lob': '로브'}; EN = {v: k for k, v in KO.items()}
T7 = list(KO.values()); USER_CONFIRMED_AGREE = {'T045', 'T051', 'T053', 'T059', 'T060'}
def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))
S = {'sheet_sha256': hashlib.sha256(raw).hexdigest(), 'user_confirmed_interpretation': {'items': sorted(USER_CONFIRMED_AGREE),
     'stored': '불일치 + 수정 기술 로브(= 메타 로브)', 'interpreted_as': '일치(사용자 확인: 실제 기술은 로브)', 'note': '해석 질문에 각 해석의 정밀도 결과(0.70/0.95)가 함께 제시된 상태에서 확인받음'}}
# ---- 1. 저장·누락
S['step2_targets'] = len(targets)
S['step2_saved'] = {f: sum(bool(rows[i][f]) for i in targets) for f in ('label_agree', 'corrected_technique', 'hit_time_ok', 'hitter_ok')}
S['step2_missing_label_agree'] = [i for i in targets if not rows[i]['label_agree']]
S['step2_missing_corrected_for_disagree'] = [i for i in targets if rows[i]['label_agree'] == '불일치' and not rows[i]['corrected_technique']]
S['step2_inconsistent_corrected_equals_meta'] = [i for i in targets if rows[i]['label_agree'] == '불일치' and rows[i]['corrected_technique'] == KO[items[i]['tech']]]
S['non_target_step2_entries'] = [i for i in rows if i not in targets and any(rows[i][f] for f in ('label_agree', 'corrected_technique', 'hit_time_ok', 'hitter_ok'))]
S['hit_time_partial'] = dict(Counter(rows[i]['hit_time_ok'] or '빈칸' for i in rows)); S['hitter_partial'] = dict(Counter(rows[i]['hitter_ok'] or '빈칸' for i in rows))
# ---- 2·3. 일치율: 최초 블라인드 / 추가 검수 후(엄격·사용자 확인 해석)
def final(i, mode):
    it = items[i]; meta = KO[it['tech']]; r = rows[i]
    if i not in targets: return ('일치' if r['seen_technique'] == meta else '불일치', meta if r['seen_technique'] == meta else r['seen_technique'])
    a = r['label_agree']
    if mode == 'confirmed' and i in USER_CONFIRMED_AGREE: a = '일치'
    lab = meta if a == '일치' else (r['corrected_technique'] if a == '불일치' else None)
    return (a, lab)
res = {}
for mode in ('blind', 'strict', 'confirmed'):
    per = {}
    for t in T7:
        ids = [i for i in items if KO[items[i]['tech']] == t]
        if mode == 'blind': st = [('일치' if rows[i]['seen_technique'] == t else '불일치') for i in ids]
        else: st = [final(i, mode)[0] for i in ids]
        c = Counter(st); n = c['일치'] + c['불일치']
        per[t] = {'n_items': len(ids), '일치': c['일치'], '불일치': c['불일치'], '판단불가': c['판단불가'], 'denominator': n,
                  'precision': round(c['일치'] / n, 3) if n else None, 'wilson95': wilson(c['일치'], n), 'pass_0_8': (c['일치'] / n >= 0.8) if n else None}
    tot = Counter(); [tot.update({k: per[t][k] for k in ('일치', '불일치', '판단불가')}) for t in T7]
    per['전체'] = {'일치': tot['일치'], '불일치': tot['불일치'], '판단불가': tot['판단불가'], 'denominator': tot['일치'] + tot['불일치'],
                 'precision': round(tot['일치'] / (tot['일치'] + tot['불일치']), 3)}
    res[mode] = per
S['precision'] = res
FINAL = [t for t in T7 if res['confirmed'][t]['pass_0_8']]; DROP = [t for t in T7 if t not in FINAL]
S['final_classes'] = FINAL; S['excluded_classes'] = DROP
S['final_labels_confusion'] = {t: dict(Counter(final(i, 'confirmed')[1] or '판단불가' for i in items if KO[items[i]['tech']] == t)) for t in T7}
# ---- 5·6. 데이터 확정
sp = json.loads((H / 'experiment_split.json').read_text()); TRM, EVM = set(sp['train_matches']), set(sp['eval_matches']); assert not TRM & EVM
MAN = json.loads((A / 'pool/data/frame_manifest.json').read_text())['clips']
BT = {json.loads(l)['clip_id'] for l in (A / 'B/data/train.jsonl').read_text().splitlines()}
mid = lambda k: re.sub(r'_\d+_\d+$', '', k)
def tech(s): return 'serve' if s['type'] in ('first serve', 'second serve') else s['technique']
tr_pool, ev_pool = defaultdict(list), defaultdict(list)
for line in open(X / 'tennisvl-integration-20261127/meta/rallies_train.jsonl'):
    r = json.loads(line); k = Path(r['video']).stem
    if k not in MAN or not r['meta']['rally']: continue
    t = KO.get(tech(r['meta']['rally'][-1]))
    if t is None: continue
    if mid(k) in TRM: tr_pool[t].append(k)
    elif mid(k) in EVM and k not in BT: ev_pool[t].append(k)
rng = random.Random(1205); audit_clips = {items[i]['clip'] for i in items}
def capped(pool, n, cap=5, used=None):
    pool = sorted(pool); rng.shuffle(pool); cnt = used if used is not None else Counter(); out = []
    for k in pool:
        if cnt[mid(k)] >= cap: continue
        out.append(k); cnt[mid(k)] += 1
        if len(out) == n: break
    return out
train = {t: capped(tr_pool[t], 150) for t in FINAL}
ev_audit = defaultdict(list)
for i in sorted(items):
    a, lab = final(i, 'confirmed')
    if lab in FINAL: ev_audit[lab].append({'clip': items[i]['clip'], 'label': lab, 'source': 'audit_confirmed' if a == '일치' else 'audit_corrected', 'item': i, 'meta': KO[items[i]['tech']]})
evalset = {}
for t in FINAL:
    used = Counter(mid(e['clip']) for e in ev_audit[t])
    fill = capped([k for k in ev_pool[t] if k not in audit_clips], 40 - len(ev_audit[t]), used=used)
    evalset[t] = ev_audit[t] + [{'clip': k, 'label': t, 'source': 'meta_unverified'} for k in fill]
assert all(mid(e['clip']) in EVM for t in FINAL for e in evalset[t]) and all(mid(k) in TRM for t in FINAL for k in train[t])
assert not {e['clip'] for t in FINAL for e in evalset[t]} & BT
S['data'] = {t: {'train_pool': len(tr_pool[t]), 'train_n': len(train[t]), 'train_matches': len({mid(k) for k in train[t]}),
                 'eval_pool_nonBtrain': len(ev_pool[t]), 'eval_n': len(evalset[t]), 'eval_audit_confirmed': sum(e['source'] == 'audit_confirmed' for e in evalset[t]),
                 'eval_audit_corrected': sum(e['source'] == 'audit_corrected' for e in evalset[t]), 'eval_meta_unverified': sum(e['source'] == 'meta_unverified' for e in evalset[t]),
                 'eval_matches': len({mid(e['clip']) for e in evalset[t]})} for t in FINAL}
S['excluded_audit_items'] = [{'item': i, 'meta': KO[items[i]['tech']], 'final': final(i, 'confirmed')} for i in sorted(items) if final(i, 'confirmed')[1] not in FINAL]
OUT.mkdir()
tr_list = [{'clip': k, 'label': t, 'label_en': EN[t]} for t in FINAL for k in train[t]]
ev_list = [{**e, 'label_en': EN[e['label']]} for t in FINAL for e in evalset[t]]
(OUT / 'train_ids.json').write_text(json.dumps(tr_list, ensure_ascii=False, indent=0))
(OUT / 'eval_ids.json').write_text(json.dumps(ev_list, ensure_ascii=False, indent=0))
h = lambda L: hashlib.sha256('\n'.join(sorted(e['clip'] + '\t' + e['label'] for e in L)).encode()).hexdigest()
S['hashes'] = {'train_ids_sorted': h(tr_list), 'eval_ids_sorted': h(ev_list), 'n_train': len(tr_list), 'n_eval': len(ev_list)}
(OUT / 'step2_summary.json').write_text(json.dumps(S, ensure_ascii=False, indent=1))
print(json.dumps({k: S[k] for k in ('step2_saved', 'step2_missing_label_agree', 'step2_missing_corrected_for_disagree', 'step2_inconsistent_corrected_equals_meta', 'non_target_step2_entries',
                                     'hit_time_partial', 'hitter_partial', 'final_classes', 'excluded_classes', 'hashes')}, ensure_ascii=False))
for m in res: print(m, json.dumps(res[m], ensure_ascii=False))
print(json.dumps(S['data'], ensure_ascii=False)); print(json.dumps(S['final_labels_confusion'], ensure_ascii=False)); print(S['excluded_audit_items'])
