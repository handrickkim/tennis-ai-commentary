"""외부(보조·신규) 평가 로더·채점기. TennisVL 모델과 같은 입력(variable16 프레임, PROMPT5)·출력(5항목 JSON) 정의.

usage:
  ext_eval.py rows   --data za|af|own46|ext [--project <봉인된 외부 프로젝트>] [--certain-only]      # 평가 대상·제외 사유 점검(CPU)
  ext_eval.py frames --project <봉인된 외부 프로젝트>                                         # variable16 프레임 추출(CPU, 봉인 후에만)
  ext_eval.py infer  --data za|af|ext [--project ...] --root <runs 링크 폴더> --systems a/epoch2,... --final   # GPU, 최종 선정·등록 후에만
  ext_eval.py score  --data za|af|ext [--project ...] --pred <evaluate 형식 jsonl> [--out <json>]           # CPU 채점

데이터
- za : ZA 80(보조 외부, 과거 개발 이력 있음). 정답 = 기존 ZA 라벨(datasets/gold-match-zverev-alcaraz…, 읽기만)을 TennisVL 정의로 변환
       (compat_check.map_seq 와 같은 규칙, 이 파일에 복사). 프레임 = 기존 mm-retrain-prep variable16(같은 규칙, 재추출 없음).
       마지막 타구 손 방향이 없는 4개(스매시)는 last_shot 항목만 제외.
- own46: 초기 자체 데이터 46(진단용, 초기 학습 이력·종료 방식별 선별 클립). ADD_12·ADD_25 는 프레임 없음(기존 제외)으로 사유 기록 후 제외.
- af : AF 122(보조 외부). 기존 evaluate.load_data('af')(고정 라벨·프레임) 그대로. 서버·득점자·종료 국면 3항목만, 나머지는 '라벨 없음'으로 제외.
- ext: 신규 외부 테스트. 봉인된 프로젝트(SEALED.json, sealed/ 사본 해시 확인)의 labels_r1.csv 만 정답으로 쓴다.
       포인트 제외: 정답 확실성 판단불가(사유 = 판단이 어려운 이유). 주 분석 = 확실+불확실, --certain-only = 확실만(민감도).
       항목 제외: 값이 판단불가, 마지막 타구 '지원 안 함'. 타구 수는 TennisVL 과 같이 12 이상을 12로 묶는다.
- 정답이 없는 항목은 만들지 않는다(None + 제외 사유 기록). 프레임이 없는 포인트는 조용히 빼지 않고 오류로 중단한다.
"""
from __future__ import annotations
import argparse, collections as C, csv, hashlib, json, random, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]; X = A.parent; P = X.parent
R1 = X / 'tennisvl-qlora-20261128'
sys.dont_write_bytecode = True
for p in (R1 / 'scripts', X / 'fullmatch-zverev-alcaraz-20261123'):
    sys.path.insert(0, str(p))
FIELDS = ('server', 'point_winner', 'shot_count', 'last_shot', 'end_phase')
SHOT_CAP = 12
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def var_count16(T):   # r1 extract_frames.var_count16 와 같음
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)


# ---------------------------------------------------------------- rows
def _wing(s):   # scale-extval-plan-20261201/scripts/compat_check.py 의 wing/map_seq 와 같은 규칙(그 스크립트는 import 시 결과 파일을 다시 쓰므로 복사)
    if s.startswith('서브'): return '서브'
    if '포핸드' in s: return '포핸드'
    if '백핸드' in s: return '백핸드'
    return None


def map_seq(r):
    seq = [s['shot'] for s in r['shot_sequence']]; ft = r['finish_type']
    if ft == '더블폴트': n, ls = 1, '서브'
    else: n, ls = min(len(seq), SHOT_CAP), _wing(seq[-1])
    ep = '서브 종료' if n == 1 or (n == 2 and ft != '위너') else '랠리 종료'
    return {'server': r['server_position'], 'point_winner': r['point_winner'], 'shot_count': n, 'last_shot': ls, 'end_phase': ep}, None, seq


def rows_za():
    man = json.loads((X / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']
    za = [json.loads(l) for l in open(P / 'datasets/gold-match-zverev-alcaraz-20261124-153323-65b8b315/match_points_reviewed.jsonl')]
    out = []
    for r in za:
        t, _, seq = map_seq(r); ex = {}
        if t['last_shot'] is None: ex['last_shot'] = f'마지막 타구 손 방향 없음({seq[-1]})'
        if r['clip_id'] not in man: raise SystemExit(f'ZA 프레임 없음: {r["clip_id"]}')
        out.append({'id': r['clip_id'], 'clip': man[r['clip_id']], 'match_id': 'ZA', 'gold': t, 'excluded_fields': ex})
    return out, []


OWN46_EXCLUDED = {'ADD_12': '프레임 없음 — 원본 경기 미확정으로 mm-retrain-prep 에서 제외(prepare_v3.EXCLUDED)',
                  'ADD_25': '프레임 없음 — 원본 경기 미확정(토리노, ZA 경기 가능성 배제 불가)으로 mm-retrain-prep 에서 제외(prepare_v3.EXCLUDED)'}


def rows_own46():
    """초기 자체 데이터 46(M01–M04 18 + ADD 28). 진단용: 초기 QLoRA 학습에 쓰였고 ADD 는 종료 방식별로 골라 모은 클립(자연 분포 아님).
    정답 = gold-mm-events-v2(읽기만)를 ZA 와 같은 규칙으로 변환. 프레임 = 기존 mm-retrain-prep variable16. ADD_12·ADD_25 는 사유를 기록하고 제외."""
    man = json.loads((X / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']
    src = [json.loads(l) for l in open(P / 'datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl')]
    out, dropped = [], []
    for r in src:
        cid = r['clip_id']
        if cid in OWN46_EXCLUDED:
            dropped.append({'id': cid, 'certainty': '-', 'reasons': OWN46_EXCLUDED[cid]}); continue
        if cid not in man: raise SystemExit(f'46 프레임 없음: {cid}')
        t, _, seq = map_seq(r); ex = {}
        if t['last_shot'] is None: ex['last_shot'] = f'마지막 타구 손 방향 없음({seq[-1]})'
        out.append({'id': cid, 'clip': man[cid], 'match_id': cid.split('_')[0], 'gold': t, 'excluded_fields': ex, 'finish_type': r['finish_type']})
    return out, dropped


def rows_af():
    import evaluate as E
    out = []
    for r in E.load_data('af'):
        g = {k: r['gold'].get(k) for k in FIELDS}
        out.append({**r, 'gold': g, 'excluded_fields': {'shot_count': 'AF 라벨 없음', 'last_shot': 'AF 라벨 없음(마지막 타자 위치만 기록)'}})
    if len(out) != 122: raise SystemExit(f'AF 평가 대상 {len(out)} != 122')
    return out, []


def sealed_project(project):
    proj = Path(project).resolve(); sj = proj / 'SEALED.json'
    if not sj.exists(): raise SystemExit('봉인되지 않은 프로젝트입니다(seal.py 먼저). 봉인 전에는 프레임 추출·평가를 하지 않습니다.')
    seal = json.loads(sj.read_text(encoding='utf-8'))
    for n, h in seal['files_sha256'].items():
        if sha(proj / 'sealed' / n) != h: raise SystemExit(f'봉인 사본 해시 불일치: {n}')
    return proj, seal


def rows_ext(project, certain_only=False, need_frames=True):
    proj, seal = sealed_project(project)
    pts = {p['point_id']: p for p in json.loads((proj / 'sealed/points.json').read_text(encoding='utf-8'))['points']}
    lab = list(csv.DictReader(open(proj / 'sealed/labels_r1.csv', encoding='utf-8-sig')))
    man = json.loads((proj / 'eval/frame_manifest.json').read_text())['clips'] if need_frames else {}
    out, dropped = [], []
    for r in lab:
        pid = r['point_id']; keep = ('확실',) if certain_only else ('확실', '불확실')
        if r['certainty'] not in keep:
            dropped.append({'id': pid, 'certainty': r['certainty'], 'reasons': r['reasons'] or '(없음)'}); continue
        g, ex = {}, {}
        for f in FIELDS:
            v = r[f]
            if v in ('', '판단불가'): g[f] = None; ex[f] = '판단불가'
            elif f == 'last_shot' and v == '지원 안 함': g[f] = None; ex[f] = '지원 안 함(포·백 구분 없는 타구)'
            elif f == 'shot_count': g[f] = min(int(v), SHOT_CAP)
            else: g[f] = v
        if need_frames and pid not in man: raise SystemExit(f'프레임 없는 포인트: {pid} (frames 먼저, 조용히 제외하지 않음)')
        out.append({'id': pid, 'clip': man.get(pid), 'match_id': pts[pid]['match_key'], 'gold': g, 'excluded_fields': ex, 'certainty': r['certainty']})
    return out, dropped


def load_rows(a, need_frames=True):
    if a.data == 'za': return rows_za()
    if a.data == 'af': return rows_af()
    if a.data == 'own46': return rows_own46()
    return rows_ext(a.project, a.certain_only, need_frames)


# ---------------------------------------------------------------- frames (ext)
def extract_ext(project):
    import cv2
    import extract_frames_var as xf
    xf.var_count = var_count16
    proj, seal = sealed_project(project)
    doc = json.loads((proj / 'sealed/points.json').read_text(encoding='utf-8'))
    out_dir = proj / 'eval/frames'; mp = proj / 'eval/frame_manifest.json'
    if mp.exists(): raise SystemExit(f'이미 추출됨(덮어쓰지 않음): {mp}')
    man, bad = {}, {}
    by_video = C.defaultdict(list)
    for p in doc['points']: by_video[p['video_key']].append(p)
    for vk, plist in by_video.items():
        v = doc['videos'][vk]; path = Path(v['path'])
        if sha(path) != v['sha256']: raise SystemExit(f'{vk}: 영상 해시가 목록과 다름')
        cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for p in plist:
            a = round(p['start_seconds'] * fps); e = min(round(p['end_seconds'] * fps), nfr)
            # 고정 프레임률 확인: 구간 시작 프레임의 재생 시각이 a/fps 와 1프레임 안에서 같아야 함(아니면 CFR 변환 후 목록을 다시 고정)
            cap.set(cv2.CAP_PROP_POS_FRAMES, a); cap.read(); t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if abs(t - (a + 1) / fps) > 1.5 / fps and abs(t - a / fps) > 1.5 / fps:
                bad[p['point_id']] = f'가변 프레임률 의심: frame {a} 재생 시각 {t:.3f}s ≠ {a / fps:.3f}s'; continue
            if e - a < 8: bad[p['point_id']] = f'구간 프레임 부족 {e - a}'; continue
            idx, info = xf.var_indices(a, e, fps); d = out_dir / p['point_id']; d.mkdir(parents=True, exist_ok=True)
            try:
                frames = [xf.save(cap, i, d / f'f{k:02d}_{i:06d}.png', fps)[0] for k, i in enumerate(idx)]
            except RuntimeError as err:
                bad[p['point_id']] = f'decode_error {err}'; continue
            man[p['point_id']] = {'frames': frames, 'source_frames': nfr, 'source_fps': fps, 'video_key': vk, 'segment': [p['start_seconds'], p['end_seconds']],
                                  'rule': {k: (round(x, 2) if isinstance(x, float) else x) for k, x in info.items()}, 'video_sha256': v['sha256']}
        cap.release()
    (proj / 'eval').mkdir(exist_ok=True)
    (proj / 'eval/frame_failures.json').write_text(json.dumps(bad, ensure_ascii=False, indent=1))
    if bad: raise SystemExit(f'프레임 추출 실패 {len(bad)}개(eval/frame_failures.json). manifest 를 쓰지 않음.')
    mp.write_text(json.dumps({'rule': 'variable16 (fullmatch extract_frames_var.var_indices + var_count16, MAX_SIDE 640), segment [start,end) of sealed points.json',
                              'points_sha256': seal['points_sha256'], 'clips': man}, ensure_ascii=False))
    return man


# ---------------------------------------------------------------- score
def prf(gs, ps, c):
    tp = sum(g == c and p == c for g, p in zip(gs, ps)); fp = sum(g != c and p == c for g, p in zip(gs, ps)); fn = sum(g == c and p != c for g, p in zip(gs, ps))
    P_ = tp / (tp + fp) if tp + fp else 0.0; R_ = tp / (tp + fn) if tp + fn else 0.0
    return [round(P_, 4), round(R_, 4), round(2 * P_ * R_ / (P_ + R_) if P_ + R_ else 0.0, 4)]


def winner_stats(rs):
    role = lambda g, w: None if w is None else ('서버 득점' if w == g['server'] else '리시버 득점')
    gs = [role(r['gold'], r['gold']['point_winner']) for r in rs]; ps = [role(r['gold'], r['pred'].get('point_winner')) for r in rs]
    s, rc = prf(gs, ps, '서버 득점'), prf(gs, ps, '리시버 득점')
    return {'n': len(rs), 'acc': round(sum(a == b for a, b in zip(gs, ps)) / len(rs), 4) if rs else None, 'macro_f1': round((s[2] + rc[2]) / 2, 4),
            'server_win_PRF': s, 'receiver_win_PRF': rc, 'pred_server_win_rate': round(sum(p == '서버 득점' for p in ps) / len(rs), 4) if rs else None,
            'always_server_baseline': round(sum(g == '서버 득점' for g in gs) / len(rs), 4) if rs else None}


def score(rows, dropped, preds, data):
    P_ = {r['id']: r for r in preds}
    miss = [r['id'] for r in rows if r['id'] not in P_]
    if miss: raise SystemExit(f'예측 없는 평가 대상 {len(miss)}개: {miss[:5]} (조용히 제외하지 않음)')
    for r in rows: r['pred'] = P_[r['id']].get('pred') or {}; r['parsed'] = P_[r['id']].get('parsed', bool(r['pred']))
    n = len(rows); M = {'data': data, 'points_evaluated': n, 'points_excluded': len(dropped), 'excluded_points': dropped,
                        'matches': dict(C.Counter(r['match_id'] for r in rows)), 'parse_failure_rate': round(1 - sum(r['parsed'] for r in rows) / n, 4) if n else None, 'fields': {}}
    for f in FIELDS:
        ok = [r for r in rows if r['gold'][f] is not None]
        M['fields'][f] = {'n': len(ok), 'excluded': dict(C.Counter(r['excluded_fields'][f] for r in rows if f in r['excluded_fields']))}
        if not ok: continue
        pv = lambda r: (min(r['pred'].get(f), SHOT_CAP) if isinstance(r['pred'].get(f), int) else None) if f == 'shot_count' else r['pred'].get(f)
        M['fields'][f]['acc'] = round(sum(pv(r) == r['gold'][f] for r in ok) / len(ok), 4)
        if f == 'shot_count':
            err = [abs((pv(r) if pv(r) is not None else 0) - r['gold'][f]) for r in ok]
            M['fields'][f].update({'within1': round(sum(e <= 1 for e in err) / len(ok), 4), 'invalid_pred': sum(pv(r) is None for r in ok)})
        if f == 'last_shot':
            gs = [r['gold'][f] for r in ok]; ps = [pv(r) for r in ok]
            M['fields'][f].update({'PRF': {c: prf(gs, ps, c) for c in ('서브', '포핸드', '백핸드')}, 'macro_f1': round(sum(prf(gs, ps, c)[2] for c in ('서브', '포핸드', '백핸드')) / 3, 4),
                                   'pred_dist': dict(C.Counter(ps)), 'gold_dist': dict(C.Counter(gs)), 'pred_backhand_n': ps.count('백핸드')})
    wr = [r for r in rows if r['gold']['point_winner'] is not None and r['gold']['server'] is not None]
    M['winner'] = winner_stats(wr)
    if len(M['matches']) >= 4:   # 경기 단위 bootstrap(경기 4개 이상일 때만)
        by = C.defaultdict(list)
        for r in wr: by[r['match_id']].append(r)
        ms = sorted(by); rg = random.Random(0); acc, f1 = [], []
        for _ in range(4000):
            s = [r for m in (rg.choice(ms) for _ in ms) for r in by[m]]; w = winner_stats(s); acc.append(w['acc']); f1.append(w['macro_f1'])
        q = lambda v: [round(sorted(v)[100], 4), round(sorted(v)[3899], 4)]
        M['winner'].update({'acc_ci95_match_bootstrap': q(acc), 'macro_f1_ci95_match_bootstrap': q(f1)})
    else:
        M['winner']['ci_note'] = f'경기 {len(M["matches"])}개 — 경기 단위 CI 산출 안 함'
    full = [r for r in rows if all(r['gold'][f] is not None for f in FIELDS)]
    M['all_5_fields'] = {'n': len(full), 'acc': round(sum(all((min(r['pred'].get(f), SHOT_CAP) if f == 'shot_count' and isinstance(r['pred'].get(f), int) else r['pred'].get(f)) == r['gold'][f] for f in FIELDS) for r in full) / len(full), 4) if full else None}
    M['per_match_winner'] = {m: winner_stats([r for r in wr if r['match_id'] == m]) for m in sorted(M['matches'])}
    M['commentary_v2'] = commentary_v2(rows)
    return M


# ---------------------------------------------------------------- v2 해설 사실 일치(compare_models.py commentary/judge 와 같은 규칙, 정답 없는 항목 처리 추가)
def commentary_v2(rows):
    """예측 5항목 → bridge_v2 해설 → 서술된 사실(서버·득점자·타구 수·종료 국면)을 정답과 대조.
    완전 평가: 서술된 사실 모두 정답이 있음 → 전부 맞으면 all_correct. 부분 평가: 정답 없는 항목(AF 타구 수 등)을 서술한 포인트 → 판정 가능한 사실만 채점하고 따로 집계.
    보류(hold) 경로는 서술 사실이 없으므로 별도 집계. 정답이 없는 항목을 맞았다고 처리하지 않는다."""
    sys.path.insert(0, str(X / 'tennisvl-commentary-bridge-v2-20261128')); import bridge_v2 as V2
    BR = V2.BR; pos = lambda nm: next((p for p in ('위쪽', '아래쪽') if BR.name_of(p, {}) == nm), None)
    full_ok = full_n = part_n = part_ok = hold = 0; unjudged = C.Counter(); sev = C.Counter()
    for r in rows:
        p, g = r['pred'], r['gold']
        inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'), 'last_shot': p.get('last_shot'),
               'serve_or_rally': p.get('end_phase'), 'players': {}}
        if p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
        o = V2.bridge_v2(inp, seed_key=r['id'])
        if o['route'] == 'hold': hold += 1; continue
        cl = V2.read_claims(o['text'], [BR.name_of(x, {}) for x in ('위쪽', '아래쪽')]); checks, miss = [], []
        if cl['server']: (checks.append(pos(cl['server']) == g['server']) if g['server'] else miss.append('server'))
        if cl['winner']: (checks.append(pos(cl['winner']) == g['point_winner']) if g['point_winner'] else miss.append('point_winner'))
        if cl['count']:
            if g['shot_count'] is None: miss.append('shot_count')
            else: n, plus = cl['count']; checks.append(True if (plus and g['shot_count'] >= 12) else n == g['shot_count'])
        if cl['phase']: (checks.append(cl['phase'] == g['end_phase']) if g['end_phase'] else miss.append('end_phase'))
        ok = all(bool(c) for c in checks)
        if miss: part_n += 1; part_ok += ok; unjudged.update(miss)
        else: full_n += 1; full_ok += ok
    return {'full_evaluation': {'n': full_n, 'all_stated_facts_correct': round(full_ok / full_n, 4) if full_n else None},
            'partial_evaluation': {'n': part_n, 'judgeable_facts_all_correct': round(part_ok / part_n, 4) if part_n else None,
                                   'unjudgeable_claims_by_field(정답 없음)': dict(unjudged)},
            'hold_no_commentary': hold, 'rule': 'compare_models.judge 와 같은 판정(타구 수는 정확 일치, 12+ 서술은 정답 12 이상이면 일치)'}


# ---------------------------------------------------------------- infer (GPU)
def infer(a, rows):
    import evaluate as E
    if not a.final: raise SystemExit('외부 평가 추론은 최종 모델 선정·평가 목록 등록 후 --final 로만 실행합니다.')
    E.ROOT = Path(a.root).resolve()
    name = f'ext_{a.data}' + (f'_{Path(a.project).name}' if a.data == 'ext' else '')
    E.load_data = lambda _n: [{k: r[k] for k in ('id', 'clip', 'gold', 'match_id')} for r in rows]
    sys.argv = ['evaluate.py', '--data', name, '--systems', a.systems]; E.main()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['rows', 'frames', 'infer', 'score']); ap.add_argument('--data', choices=['za', 'af', 'own46', 'ext'], default='ext')
    ap.add_argument('--project'); ap.add_argument('--certain-only', action='store_true'); ap.add_argument('--root'); ap.add_argument('--systems'); ap.add_argument('--final', action='store_true')
    ap.add_argument('--pred'); ap.add_argument('--out'); a = ap.parse_args()
    if a.mode == 'frames':
        m = extract_ext(a.project); print(json.dumps({'extracted_points': len(m)})); return
    rows, dropped = load_rows(a)
    if a.mode == 'rows':
        print(json.dumps({'data': a.data, 'points': len(rows), 'excluded_points': dropped,
                          'field_n': {f: sum(r['gold'][f] is not None for r in rows) for f in FIELDS},
                          'field_excluded': {f: dict(C.Counter(r['excluded_fields'][f] for r in rows if f in r['excluded_fields'])) for f in FIELDS},
                          'frames_per_point': dict(C.Counter(len(r['clip']['frames']) for r in rows))}, ensure_ascii=False, indent=1)); return
    if a.mode == 'infer':
        infer(a, rows); return
    preds = [json.loads(l) for l in open(a.pred) if l.strip()]
    M = score(rows, dropped, preds, a.data)
    if a.out: Path(a.out).write_text(json.dumps(M, ensure_ascii=False, indent=1))
    print(json.dumps({k: M[k] for k in ('points_evaluated', 'points_excluded', 'winner', 'all_5_fields')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
