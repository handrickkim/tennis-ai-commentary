"""점수판 기반 득점 선수 판별 (CPU, OpenCV 템플릿 판독, 정답 CSV·검수 메모 미사용). 규칙은 실행 전 고정.

판독: scan/<set>.npz 의 칸 모양 → templates.npz 최근접(해밍 거리 < 0.08, 아니면 판독 불가). 포인트 칸 없음 = 빈칸('')
상태: (게임1, 포인트1, 게임2, 포인트2) — 1 = 위 줄(T.프리츠), 2 = 아래 줄(C.알카라스). 네 칸 모두 판독돼야 상태로 인정
안정 구간(run): 같은 상태가 연속 3표본(0.75초) 이상
  시작 전 점수 B : [start−1.0, start+2.0] 와 겹치는 run 중 시작이 가장 늦은 것
  종료 직후 점수 A: [end−0.5, 다음 포인트 시작) 와 겹치는 run 중 가장 늦은 것   ← 기본 판정(엄격)
  다음 화면 점수 N: [다음 포인트 시작, +2.0] 와 겹치는 run 중 가장 이른 것      ← 보조 판정(완화), 기본에선 쓰지 않음
판정: multimodal-varframes-scoreboard/scoreboard.decide 그대로(0·15·30·40·AD·듀스·게임 종료·타이브레이크, 한 포인트로 설명될 때만)
  - 점수 미갱신·모순·판독 실패 → 판단불가
득점 줄 → 화면 위치: 서브 표시 점(B run 표본 다수결) = 서브 선수 줄, 서브 선수의 화면 위치 = 기존 v3 5 fold 의 저장된
  서브 선수 예측 다수결(자동 시스템에서 얻을 수 있는 출력. 정답 아님). 점이 없거나 v3 다수결이 3/5 미만이면 판단불가
교차 확인(같은 세트): 프리츠의 화면 위치가 코트 교대 규칙(홀수 게임 뒤 교대, 타이브레이크 6포인트마다)과 모순되면 판단불가
사용: sb_decide.py --points <ID...>  → results/predictions_<tag>.json, sheets/<ID>.png
"""
from __future__ import annotations
import argparse, json, sys, tempfile
from collections import Counter
from pathlib import Path
import cv2, numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent; AF = EXP / 'af-independent-eval-20261125'
sys.path.insert(0, str(EXP / 'multimodal-varframes-scoreboard-20261122')); sys.path.insert(0, str(EXP.parent / 'semiauto-commentary'))
sys.path.insert(0, str(EXP / 'multimodal-events-20261122-v2')); sys.path.insert(0, str(EXP / 'finetune-20261121-d9de859ba5')); sys.path.insert(0, str(EXP / 'multimodal-smoke-20261122-1160ee81'))
import scoreboard as sb  # noqa: E402  (decide·apply_point·winner_side 재사용)
from af_label_store import AFLabelStore  # noqa: E402
from train_events import parse  # noqa: E402

FREEZE = AF / 'labels/freeze-20261126-052014.json'
TH, MINRUN, STEP = 0.08, 3, 0.25
NAMES = {1: 'T.프리츠', 2: 'C.알카라스'}
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def load_templates():
    z = np.load(HERE / 'templates.npz')
    return {k: (z[k].reshape(len(z[k]), -1), z[k + '_label']) for k in ('game', 'point')}


def classify(vec, kind, T):
    reps, lab = T[kind]; d = np.mean(reps != vec[None], 1); j = int(np.argmin(d))
    return (str(lab[j]), float(d[j])) if d[j] < TH else (None, float(d[j]))


def timeline(s, T):
    z = np.load(HERE / 'scan' / f'{s}.npz'); out = []
    for i, t in enumerate(z['t']):
        rec = {'t': round(float(t), 3), 'present': bool(z['present'][i]), 'dot_row': int(z['dot_row'][i]) or None, 'state': None}
        if rec['present']:
            g = z['glyph'][i]; vals = []
            for k in range(4):
                kind = 'game' if k % 2 == 0 else 'point'
                if not g[k, -1]:
                    vals.append('' if kind == 'point' else None)
                else:
                    vals.append(classify(g[k, :-1], kind, T)[0])
            if None not in vals and vals[0].isdigit() and vals[2].isdigit():
                rec['state'] = (int(vals[0]), vals[1], int(vals[2]), vals[3])
            rec['cells'] = vals
        out.append(rec)
    return out


def runs(tl):
    rs = []; cur = None
    for r in tl:
        if r['state'] is not None and cur and cur['state'] == r['state'] and abs(r['t'] - cur['t1'] - STEP) < 0.06:
            cur['t1'] = r['t']; cur['dots'].append(r['dot_row']); cur['n'] += 1
        else:
            if cur and cur['n'] >= MINRUN: rs.append(cur)
            cur = {'state': r['state'], 't0': r['t'], 't1': r['t'], 'dots': [r['dot_row']], 'n': 1} if r['state'] is not None else None
    if cur and cur['n'] >= MINRUN: rs.append(cur)
    return rs


def pick(rs, a, b, latest=True):
    c = [r for r in rs if r['t1'] >= a and r['t0'] < b]
    if not c: return None
    return max(c, key=lambda r: r['t0']) if latest else min(c, key=lambda r: r['t0'])


def serve_side_v3(pid):
    votes = []
    for f in sorted((AF / 'eval-20261126/runs').glob('v3_*.jsonl')):
        for l in f.read_text().splitlines():
            x = json.loads(l)
            if x['point_id'] == pid:
                _, p = parse(x['free']); votes.append((p or {}).get('server'))
    c = Counter(v for v in votes if v in OPP).most_common(1)
    return (c[0][0] if c and c[0][1] >= 3 else None), votes


def changeovers(state):
    g1, p1, g2, p2 = state; n = (g1 + g2 + 1) // 2
    if g1 == 6 and g2 == 6 and str(p1 or '0').isdigit() and str(p2 or '0').isdigit():
        n += (int(p1 or 0) + int(p2 or 0)) // 6
    return n


def fmt(st):
    return None if st is None else f'{NAMES[1]} {st[0]}게임 {st[1] or "-"} / {NAMES[2]} {st[2]}게임 {st[3] or "-"}'


def main(ids, tag):
    fr = json.loads(FREEZE.read_text()); order = fr['eval_point_ids']
    with tempfile.TemporaryDirectory() as t:   # 라벨 CSV 미사용(없는 경로)
        st = AFLabelStore(AF, labels_path=Path(t) / 'none.csv', state_dir=Path(t), segments_path=AF / fr['segments_af_json']['path'], points_file=AF / fr['base_points']['path'])
        P = {p: dict(st.points[p]) for p in st.order}
    T = load_templates(); TL = {s: timeline(s, T) for s in ('S1', 'S2', 'S3')}; RS = {s: runs(TL[s]) for s in TL}
    res = []
    for pid in ids:
        p = P[pid]; s = p['set_key']; a, e = p['start_seconds'], p['end_seconds']
        nxt = min((q['start_seconds'] for q in P.values() if q['set_key'] == s and q['start_seconds'] > a + 0.01), default=e + 6.0)
        B = pick(RS[s], a - 1.0, a + 2.0, True); A = pick(RS[s], e - 0.5, nxt, True); N = pick(RS[s], nxt, nxt + 2.0, False)
        win = lambda tl, x, y: tl and sum(r['present'] for r in TL[s] if x <= r['t'] < y)
        rec = {'point_id': pid, 'set': s, 'start': a, 'end': e, 'next_start': round(nxt, 3),
               'visible': {'before': bool(win(1, a - 1.0, a + 2.0)), 'after': bool(win(1, e - 0.5, nxt)), 'next': bool(win(1, nxt, nxt + 2.0))},
               'before': None if not B else {'state': fmt(B['state']), 't': [B['t0'], B['t1']]},
               'after': None if not A else {'state': fmt(A['state']), 't': [A['t0'], A['t1']]},
               'next': None if not N else {'state': fmt(N['state']), 't': [N['t0'], N['t1']]}}
        dots = Counter(d for d in (B['dots'] if B else []) if d).most_common(1)
        srow = dots[0][0] if dots and dots[0][1] >= MINRUN else None
        sside, votes = serve_side_v3(pid)
        rec.update(serve_dot_row=srow, serve_dot_player=NAMES.get(srow), server_side_v3=sside, v3_server_votes=votes)
        for mode, after in (('strict', A), ('relaxed', A if A and B and A['state'] != B['state'] else N)):
            if not B or not after:
                d = {'status': 'unreadable', 'winner_row': None, 'reason': '시작 전 또는 ' + ('종료 직후' if mode == 'strict' else '종료 직후·다음 화면') + ' 점수판 안정 판독 없음'}
            else:
                d = sb.decide(B['state'], after['state'])
            row = None if d['winner_row'] is None else d['winner_row'] + 1
            side, why = sb.winner_side(d, srow, sside)
            fritz = None
            if srow and sside: fritz = sside if srow == 1 else OPP[sside]
            rec[mode] = {'status': d['status'], 'reason': d['reason'], 'winner_row': row, 'winner_player': NAMES.get(row),
                         'pred_winner_side': side, 'undecided_reason': None if side else {'unreadable': '점수판 판독 불가', 'not_updated': '점수 미갱신',
                         'inconsistent': '한 포인트 변화로 설명 안 됨', 'no_serve_marker': '서브 표시 없음', 'no_server_side': 'v3 서브 위치 다수결 없음'}.get(why, why),
                         'used_after': None if not after else [after['t0'], after['t1']]}
        rec['fritz_side'] = fritz; rec['changeovers'] = changeovers(B['state']) if B else None
        res.append(rec)
    # 교차 확인: 같은 세트에서 프리츠 위치가 교대 규칙과 모순되면 판단불가
    for s in ('S1', 'S2', 'S3'):
        grp = [r for r in res if r['set'] == s and r['fritz_side'] and r['changeovers'] is not None]
        if len(grp) >= 2:
            ref = Counter((r['fritz_side'] if r['changeovers'] % 2 == 0 else OPP[r['fritz_side']]) for r in grp)
            (base, n), = ref.most_common(1)
            for r in grp:
                exp = base if r['changeovers'] % 2 == 0 else OPP[base]
                r['parity_ok'] = r['fritz_side'] == exp if n > len(grp) / 2 else None
                if r['parity_ok'] is False:
                    for m in ('strict', 'relaxed'):
                        if r[m]['pred_winner_side']:
                            r[m]['pred_winner_side'] = None; r[m]['undecided_reason'] = '선수 위치가 코트 교대 규칙과 모순'
    out = HERE / 'results' / f'predictions_{tag}.json'; out.parent.mkdir(exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    out.write_text(json.dumps({'rules': __doc__, 'points': res}, ensure_ascii=False, indent=1) + '\n')
    sheets(res)
    for r in res:
        print(r['point_id'], r['before'] and r['before']['state'], '→', r['after'] and r['after']['state'], '| next', r['next'] and r['next']['state'],
              '| dot', r['serve_dot_player'], r['server_side_v3'], '| strict', r['strict']['pred_winner_side'] or r['strict']['undecided_reason'],
              '| relaxed', r['relaxed']['pred_winner_side'] or r['relaxed']['undecided_reason'])


def sheets(res):
    """포인트별 점수판 확대 이미지(시작 전·종료 직후·다음 화면) + 시각."""
    vm = json.loads((AF / 'results/videos_manifest.json').read_text()); (HERE / 'sheets').mkdir(exist_ok=True)
    for s in ('S1', 'S2', 'S3'):
        want = {}
        for r in res:
            if r['set'] != s: continue
            for k in ('before', 'after', 'next'):
                if r[k]: want[(r['point_id'], k)] = (r[k]['t'][0] + r[k]['t'][1]) / 2
        if not want: continue
        cap = cv2.VideoCapture(vm[s]['path']); targets = sorted(want.items(), key=lambda x: x[1]); got = {}; j = 0
        while j < len(targets) and cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            while j < len(targets) and t >= targets[j][1] - 1e-3:
                ok, f = cap.retrieve(); h, w = f.shape[:2]
                c = cv2.resize(f[int(0.83 * h):int(0.97 * h), int(0.04 * w):int(0.27 * w)], None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
                got[targets[j][0]] = (c, t); j += 1
        for r in res:
            if r['set'] != s: continue
            tiles = []
            for k, name in (('before', '시작 전'), ('after', '종료 직후'), ('next', '다음 화면')):
                if (r['point_id'], k) in got:
                    c, t = got[(r['point_id'], k)]; c = c.copy()
                    cv2.putText(c, f'{k} t={t:.2f}s', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                else:
                    c = np.zeros_like(next(iter(got.values()))[0]); cv2.putText(c, f'{k}: no stable read', (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                tiles.append(c)
            img = np.concatenate(tiles, 0)
            bar = np.full((34, img.shape[1], 3), 30, np.uint8)
            cv2.putText(bar, f"{r['point_id']}  {r['start']:.2f}-{r['end']:.2f}s  next {r['next_start']:.2f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imwrite(str(HERE / 'sheets' / f"{r['point_id']}.png"), np.concatenate([bar, img], 0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--points', nargs='+', required=True); ap.add_argument('--tag', required=True)
    a = ap.parse_args(); main(a.points, a.tag)
