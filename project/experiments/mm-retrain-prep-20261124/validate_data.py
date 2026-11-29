"""재학습 준비 1단계 — 검수 완료 데이터셋 검증·분포 집계 (읽기 전용, 학습·라벨 변경 없음).

입력(모두 읽기만):
 - 최신 datasets/gold-match-zverev-alcaraz-*/ (신규 80)
 - datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl (기존 46, 이전 실험 학습·평가 데이터)
 - semiauto-commentary/match_review_data/zverev_alcaraz_match_01/registry.json (구간·AI·점수판 보조값)
 - experiments/fullmatch-zverev-alcaraz-20261123/results/{points_final.json, frame_manifest.json}
검사 규칙 재사용: semiauto-commentary/domain.validate_events, review_store.event_problems, additional_store.build_record
출력: results/data_validation.json, results/issues.csv, results/distribution.json
사용법: python -I -B validate_data.py
"""
from __future__ import annotations
import csv, hashlib, json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'semiauto-commentary'))
from domain import validate_events  # noqa: E402
from review_store import event_problems  # noqa: E402
from additional_store import build_record, FINISHES  # noqa: E402

V2 = PROJECT / 'datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl'
V2_SHA = 'd6e349f42acd171f98e42c16bf2ddd3768b0477c68a63cdf161062f766170cde'
REGISTRY = PROJECT / 'semiauto-commentary/match_review_data/zverev_alcaraz_match_01/registry.json'
FM = PROJECT / 'experiments/fullmatch-zverev-alcaraz-20261123'
SMOKE_FRAMES = PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json'
MAX_SIDE = 640
ORDER = ('위너', '네트 실수', '아웃', '서비스 위너', '서브 에이스', '더블폴트')
CONTACT_RE = re.compile(r'라켓(을|에)? ?(댔|대어|대었|맞)|라켓 접촉|프레임에 맞|리턴을 시도')
NO_CONTACT_RE = re.compile(r'(대지|건드리지) 못')


def sha_file(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def latest_export():
    ds = sorted((PROJECT / 'datasets').glob('gold-match-zverev-alcaraz-*'))
    if not ds:
        raise SystemExit('gold-match 내보내기 없음')
    return ds[-1], [d.name for d in ds]


def dhash(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits((s[:, 1:] > s[:, :-1]).ravel())


def min_ham(a, b):
    """프레임 집합 a, b (각 [k,32] uint8) 의 최소 해밍 거리."""
    x = np.unpackbits(a[:, None, :] ^ b[None, :, :], axis=2).sum(2)
    return int(x.min())


def issue(rows, cid, severity, kind, detail, src='gold-match'):
    rows.append({'dataset': src, 'clip_id': cid, 'severity': severity, 'kind': kind, 'detail': detail})


def shot_rows(r):
    return [s for s in r['shot_sequence'] if s.get('shot') != '서브' or 'order' in s]


def dist(rows):
    d = {'n': len(rows),
         'finish': {f: sum(r['finish_type'] == f for r in rows) for f in ORDER},
         'point_winner': dict(Counter(r['point_winner'] for r in rows)),
         'server': dict(Counter(r['server_position'] for r in rows)),
         'server_won': sum(r['point_winner'] == r['server_position'] for r in rows),
         'finish_by_winner': {f: dict(Counter(r['point_winner'] for r in rows if r['finish_type'] == f)) for f in ORDER},
         'server_won_by_finish': {f: [sum(r['point_winner'] == r['server_position'] for r in rows if r['finish_type'] == f),
                                      sum(r['finish_type'] == f for r in rows)] for f in ORDER}}
    rally = [len(r['shot_sequence']) for r in rows if r['finish_type'] in ('위너', '네트 실수', '아웃')]
    bins = Counter('2-3' if n <= 3 else '4-6' if n <= 6 else '7-9' if n <= 9 else '10+' for n in rally)
    d['rally_shot_count_bins'] = {k: bins.get(k, 0) for k in ('2-3', '4-6', '7-9', '10+')}
    d['rally_shot_count_median'] = float(np.median(rally)) if rally else None
    d['last_hitter_vs_winner_rally'] = {'last_hitter_is_winner': sum(r['shot_sequence'][-1]['player_position'] == r['point_winner']
                                                                     for r in rows if r['finish_type'] in ('위너', '네트 실수', '아웃')),
                                        'n': len(rally)}
    return d


def main():
    out = ROOT / 'results'; out.mkdir(exist_ok=True)
    issues = []
    exp_dir, all_exports = latest_export()
    man = json.loads((exp_dir / 'manifest.json').read_text())
    rev = [json.loads(l) for l in (exp_dir / 'match_points_reviewed.jsonl').read_text().splitlines() if l.strip()]
    exc = [json.loads(l) for l in (exp_dir / 'match_points_excluded.jsonl').read_text().splitlines() if l.strip()]
    reg = json.loads(REGISTRY.read_text()); regp = {p['point_id']: p for p in reg['points']}
    pf = {p['point_id']: p for p in json.loads((FM / 'results/points_final.json').read_text())['points']}
    fman = json.loads((FM / 'results/frame_manifest.json').read_text())['points']
    if hashlib.sha256(V2.read_bytes()).hexdigest() != V2_SHA:
        raise SystemExit('기존 46 데이터셋 해시 불일치')
    v2 = [json.loads(l) for l in V2.read_text().splitlines() if l.strip()]
    rep = {'export_dir': str(exp_dir), 'all_match_exports': all_exports,
           'export_files_sha256': {p.name: sha_file(p) for p in sorted(exp_dir.iterdir())}, 'checks': {}}

    # ---- 1. 포함·제외
    confirmed = sorted(k for k, p in regp.items() if p['segmentation_status'] == 'confirmed')
    review_ids = sorted(k for k, p in regp.items() if p['segmentation_status'] != 'confirmed')
    ids = [r['clip_id'] for r in rev]
    c1 = {'reviewed_rows': len(rev), 'unique_ids': len(set(ids)), 'equals_registry_confirmed_80': sorted(ids) == confirmed,
          'all_completed': all(r['review']['state'] == 'completed' for r in rev),
          'all_eligible': all(r['evaluation_eligible'] is True and r['commentary_reviewed'] is True for r in rev),
          'manifest_counts': man['counts'],
          'excluded_rows': [{'clip_id': e.get('clip_id'), 'reason': e.get('exclusion_reason') or e.get('reason') or e.get('segmentation_status')} for e in exc],
          'review_needed_ids': review_ids,
          'review_needed_excluded': sorted(e.get('clip_id') for e in exc) == review_ids and not set(review_ids) & set(ids),
          'session_ids': sorted({r['session_id'] for r in rev}), 'split_groups': sorted({r['split_group'] for r in rev}),
          'ai_reference_used_in_input': sum(bool(r['provenance'].get('ai_reference_used_in_input')) for r in rev),
          'commentary_equals_template_draft': sum(bool(r['provenance'].get('commentary_equals_template_draft')) for r in rev),
          'reviewers': dict(Counter(r['review'].get('reviewer') for r in rev))}
    rep['checks']['inclusion'] = c1
    for k in ('equals_registry_confirmed_80', 'all_completed', 'all_eligible', 'review_needed_excluded'):
        if not c1[k]:
            issue(issues, '*', 'error', 'inclusion', k)

    # ---- 2. 원본 영상·구간 연결
    vids = {}
    for sid, v in man['videos'].items():
        p = PROJECT / 'full-match-videos/zverev-alcaraz' / v['file']
        cap = cv2.VideoCapture(str(p))
        vids[str(p)] = {'set_id': sid, 'exists': p.exists(), 'sha256_ok': sha_file(p) == v['sha256'],
                        'fps': cap.get(cv2.CAP_PROP_FPS), 'frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 'cap': cap}
    link = {'checked': 0, 'ok': 0, 'frame_rgb_reproduced': 0, 'frame_rgb_checked': 0}
    for r in rev:
        cid = r['clip_id']; v = vids.get(r['video_path']); g = regp[cid]; f = pf[cid]; fm = fman.get(cid)
        link['checked'] += 1; probs = []
        if not v or not v['exists'] or not v['sha256_ok']:
            probs.append('원본 영상 경로/해시 불일치')
        else:
            fps = v['fps']; dur = v['frames'] / fps
            if v['set_id'] != r['set_id']:
                probs.append('set_id 와 영상 불일치')
            if not (0 <= r['clip_start_seconds'] < r['clip_end_seconds'] <= r['post_end_seconds'] <= dur + 1e-6):
                probs.append('시작<종료<종료후<영상길이 위반')
            if (r['clip_start_frame'], r['clip_end_frame']) != tuple(f['window']) or (g['start_frame'], g['end_frame']) != tuple(f['window']):
                probs.append('구간 프레임이 points_final/registry 와 다름')
            if abs(r['clip_start_frame'] / fps - r['clip_start_seconds']) > 0.02 or abs(r['clip_end_frame'] / fps - r['clip_end_seconds']) > 0.02:
                probs.append('초·프레임 변환 불일치')
            if not fm or fm['window'] != f['window']:
                probs.append('모델 입력 프레임 manifest 구간 불일치')
            else:
                for kind in ('uniform8', 'variable'):
                    idx = [x['source_index'] for x in fm[kind]]
                    if not all(f['window'][0] <= i < f['window'][1] for i in idx) or not all(Path(x['file']).exists() for x in fm[kind]):
                        probs.append(f'{kind} 프레임이 구간 밖이거나 파일 없음')
                cap = v['cap']
                for x in (fm['variable'][0], fm['variable'][-1]):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, x['source_index']); ok, fr = cap.read(); link['frame_rgb_checked'] += 1
                    if ok:
                        h, w = fr.shape[:2]; s = MAX_SIDE / max(w, h); size = tuple(max(32, round(z * s / 32) * 32) for z in (w, h))
                        rgb = cv2.cvtColor(cv2.resize(fr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                        if hashlib.sha256(rgb.tobytes()).hexdigest() == x['rgb_sha256']:
                            link['frame_rgb_reproduced'] += 1
                        else:
                            probs.append(f"원본 {x['source_index']}번 프레임 재디코딩 결과가 저장 프레임과 다름")
        for pmsg in probs:
            issue(issues, cid, 'error', 'video_link', pmsg)
        link['ok'] += not probs
    link['videos'] = {k: {kk: vv for kk, vv in v.items() if kk != 'cap'} for k, v in vids.items()}
    link['play_seconds'] = {'min': min(regp[i]['play_seconds'] for i in ids), 'median': float(np.median([regp[i]['play_seconds'] for i in ids])),
                            'max': max(regp[i]['play_seconds'] for i in ids)}
    link['trimmed_leading'] = [i for i in ids if regp[i]['trimmed_leading_seconds']]
    rep['checks']['video_link'] = link

    # ---- 3. 이벤트 정합성 (기존 규칙 재사용 + 저장값 재구성 비교)
    ev_stats = Counter(); vocab_v2 = Counter(s['shot'] for r in v2 for s in r['shot_sequence'] if 'order' in s)
    new_terms = Counter()
    for r in rev:
        cid = r['clip_id']; fin = r['finish_type']; seq = r['shot_sequence']
        if fin in ('위너', '네트 실수', '아웃'):
            for pmsg in event_problems(r):
                issue(issues, cid, 'error', 'event_rule', pmsg)
            raw = {'server_position': r['server_position'], 'point_winner': r['point_winner'], 'finish_type': fin,
                   'shot_count': r['shot_count'], 'serve_attempts': r['serve_attempts'],
                   'shots': [{'player_position': s['player_position'], 'shot': s['shot']} for s in seq]}
            for s in seq:
                if s['shot'] not in vocab_v2:
                    new_terms[s['shot']] += 1
        else:
            if fin == '더블폴트':   # validate_events 는 서브 에이스·서비스 위너(attempt 형식)를 다루지 않음 → build_record 재구성으로 검사
                for pmsg in validate_events({**r, 'shot_count': 0})['errors']:
                    issue(issues, cid, 'error', 'event_rule', pmsg)
            raw = {'server_position': r['server_position'], 'point_winner': r['point_winner'], 'finish_type': fin,
                   'shot_count': r['shot_count'] if fin != '더블폴트' else 0, 'serve_attempts': r['serve_attempts'], 'shots': []}
        rec, problems = build_record(raw)
        for pmsg in problems:
            issue(issues, cid, 'error', 'event_rule', 'build_record: ' + pmsg)
        same = all(rec[k] == r[k] for k in ('server_position', 'receiver_position', 'point_winner', 'finish_type', 'serve_attempts', 'rally_shot_count', 'shot_sequence'))
        same = same and (rec['shot_count'] == r['shot_count'])
        ev_stats['reconstructed_equal'] += same
        if not same:
            issue(issues, cid, 'error', 'event_rule', '저장된 레코드가 검수 입력 규칙(build_record)으로 재구성되지 않음')
        if fin in ('서브 에이스', '서비스 위너') and r['point_winner'] != r['server_position']:
            issue(issues, cid, 'error', 'event_rule', f'{fin}인데 서버가 득점하지 않음')
        if fin == '더블폴트' and r['point_winner'] == r['server_position']:
            issue(issues, cid, 'error', 'event_rule', '더블폴트인데 서버가 득점')
        if fin in ('아웃', '네트 실수') and r.get('error_position') != seq[-1]['player_position']:
            issue(issues, cid, 'error', 'event_rule', 'error_position 이 마지막 타구 선수와 다름')
        c = r['review'].get('comment') or ''
        m = re.findall(r'(?:총\s*)?(\d+)\s*구', c)
        if fin in ('위너', '네트 실수', '아웃') and m and int(m[0]) != r['shot_count']:
            issue(issues, cid, 'warning', 'comment_vs_count', f'검수 의견의 "{m[0]}구" ≠ shot_count {r["shot_count"]}')
    rep['checks']['events'] = {'rows': len(rev), **ev_stats,
                               'new_shot_terms_vs_v2': dict(new_terms.most_common()),
                               'v2_vocab_size': len(vocab_v2)}

    # ---- 4. 서브로 끝난 포인트 타구 수 기준 (v2 정규화 규칙과 비교) — 라벨은 바꾸지 않고 차이만 기록
    serve_cmp = {'v2_rule': json.loads((V2.parent / 'manifest.json').read_text())['rules'], 'match': [], 'v2': []}
    for r in v2:
        if r['finish_type'] in ('서비스 위너', '서브 에이스', '더블폴트'):
            serve_cmp['v2'].append({'clip_id': r['clip_id'], 'finish': r['finish_type'], 'shot_count': r['shot_count'],
                                    'rally_shot_count': r['rally_shot_count'], 'serve_attempts': r['serve_attempts'],
                                    'return_contact': r.get('return_contact'), 'seq_len': len(r['shot_sequence'])})
    for r in rev:
        fin = r['finish_type']
        if fin not in ('서비스 위너', '서브 에이스', '더블폴트'):
            continue
        c = r['review'].get('comment') or ''
        contact = bool(CONTACT_RE.search(c)) and not (fin == '서브 에이스' and NO_CONTACT_RE.search(c))
        if fin == '서브 에이스':
            contact = False if NO_CONTACT_RE.search(c) else None
        v2_count = {'서브 에이스': 1, '더블폴트': 0}.get(fin, 2 if contact else 1)
        e = {'clip_id': r['clip_id'], 'finish': fin, 'shot_count': r['shot_count'], 'rally_shot_count': r['rally_shot_count'],
             'serve_attempts': r['serve_attempts'], 'seq_len': len(r['shot_sequence']), 'comment_mentions_return_contact': contact,
             'v2_rule_shot_count': v2_count, 'matches_v2_rule': r['shot_count'] == v2_count, 'comment': c}
        serve_cmp['match'].append(e)
        if not e['matches_v2_rule']:
            why = ('서비스 위너: 검수 의견에 리시버 라켓 접촉이 기록됐지만 shot_count=1(검수 화면이 서비스 위너를 1구로 강제). '
                   'v2 규칙이면 2구 + 리턴 항목') if fin == '서비스 위너' else 'shot_count=None (v2 는 0)'
            issue(issues, r['clip_id'], 'convention', 'serve_count_convention', why)
    serve_cmp['summary'] = dict(Counter((e['finish'], e['shot_count'], e['v2_rule_shot_count']) for e in serve_cmp['match']))
    serve_cmp['summary'] = {f'{k[0]} 저장 {k[1]} / v2기준 {k[2]}': n for k, n in serve_cmp['summary'].items()}
    rep['checks']['serve_count_convention'] = serve_cmp

    # ---- 5. 점수판 보조값·AI 예측 vs 사람 라벨 (라벨은 바꾸지 않음)
    sb = {'decided': 0, 'human_equals_scoreboard': 0, 'differs': []}
    ai = {k: Counter() for k in ('variable', 'uniform8')}
    ai_finish_conf = Counter(); ai_pred_finish = Counter()
    for r in rev:
        g = regp[r['clip_id']]; s = g.get('scoreboard') or {}
        if s.get('winner_side') in ('위쪽', '아래쪽'):
            sb['decided'] += 1
            if s['winner_side'] == r['point_winner']:
                sb['human_equals_scoreboard'] += 1
            else:
                sb['differs'].append({'clip_id': r['clip_id'], 'human': r['point_winner'], 'scoreboard': s['winner_side'],
                                      'scoreboard_reason': s.get('reason'), 'comment': r['review'].get('comment')})
                issue(issues, r['clip_id'], 'warning', 'scoreboard_disagree',
                      f"사람 득점 {r['point_winner']} ≠ 점수판 보조 {s['winner_side']} (검수 의견: {(r['review'].get('comment') or '')[:80]})")
        for kind in ai:
            p = ((g.get('ai') or {}).get(kind) or {}).get('prediction') or {}
            ai[kind]['n'] += 1
            ai[kind]['server'] += p.get('server') == r['server_position']
            ai[kind]['point_winner'] += p.get('point_winner') == r['point_winner']
            ai[kind]['finish_type'] += p.get('finish_type') == r['finish_type']
            ai[kind]['all3'] += p.get('server') == r['server_position'] and p.get('point_winner') == r['point_winner'] and p.get('finish_type') == r['finish_type']
            ai[kind]['undecided_any'] += '미확정' in p.values()
            if kind == 'variable':
                ai_finish_conf[f"{r['finish_type']} → {p.get('finish_type')}"] += 1; ai_pred_finish[p.get('finish_type')] += 1
                ai[kind]['predicted_server_wins'] += p.get('point_winner') == p.get('server') and p.get('server') in ('위쪽', '아래쪽')
    rep['checks']['scoreboard_aux_vs_human'] = sb
    rep['checks']['existing_model_vs_human_labels'] = {
        'note': '기존 core3 어댑터 4개 다수결(점수판 미사용, 1차 고정 예측)을 사람 검수 라벨과 비교. 학습 전 기준선(가변 프레임이 주 결과)',
        'variable': dict(ai['variable']), 'uniform8': dict(ai['uniform8']),
        'baseline_server_always_wins': sum(r['point_winner'] == r['server_position'] for r in rev),
        'baseline_majority_finish': max(Counter(r['finish_type'] for r in rev).values()),
        'variable_predicted_finish_counts': dict(ai_pred_finish), 'variable_finish_confusion': dict(ai_finish_conf.most_common())}

    # ---- 6. 기존 46 과의 중복·겹침
    v2ids = {r['clip_id'] for r in v2}
    v2_sessions = Counter(r['session_id'] for r in v2)
    smoke = json.loads(SMOKE_FRAMES.read_text())['clips']
    H46 = {c: np.stack([dhash(PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81' / f['file']) if not Path(f['file']).is_absolute()
                        else dhash(f['file']) for f in smoke[c]['frames']]) for c in v2ids}
    H80 = {c: np.stack([dhash(f['file']) for f in fman[c]['uniform8']]) for c in ids}
    cross = sorted((min_ham(H80[a], H46[b]), a, b) for a in ids for b in v2ids)
    within = sorted((min_ham(H80[a], H80[b]), a, b) for i, a in enumerate(ids) for b in ids[i + 1:])
    rgb46 = {f['rgb_sha256'] for c in v2ids for f in smoke[c]['frames']}
    rgb80 = {f['rgb_sha256'] for c in ids for k in ('uniform8', 'variable') for f in fman[c][k]}
    dup = {'clip_id_overlap': sorted(v2ids & set(ids)), 'video_path_overlap': sorted({r['video_path'] for r in v2} & {r['video_path'] for r in rev}),
           'session_overlap': sorted(set(v2_sessions) & {r['session_id'] for r in rev}),
           'frame_rgb_overlap_46_vs_80': len(rgb46 & rgb80),
           'dhash_min_hamming_80_vs_46_top5': cross[:5],
           'dhash_min_hamming_within_80_top10': within[:10],
           'dhash_note': '256bit dHash, 클립 쌍마다 8×8 프레임 조합의 최소 해밍 거리. 기존 46 검증에서 같은 경기 다른 포인트 9~11, 다른 경기 63 이상',
           'player_overlap_note': '알카라스는 기존 M01·M02·add_session_C·D 에도 나오고 즈베레프는 add_session_E(즈베레프-쉘튼)에 나옴 — 선수는 겹치지만 같은 경기(선수 쌍+경기장)는 아님',
           'v2_sessions': dict(v2_sessions), 'v2_unconfirmed_session': [r['clip_id'] for r in v2 if r['session_id'] is None]}
    # 같은 중계 카메라라 최소 거리만으로는 중복을 못 가림 → 리플레이 검사: 가변 프레임 중 상대 포인트에 거의 같은(≤4bit) 프레임이 있는 비율
    HV = {c: np.stack([dhash(f['file']) for f in fman[c]['variable']]) for c in ids}
    def shared(a, b):
        d = np.unpackbits(HV[a][:, None, :] ^ HV[b][None, :, :], axis=2).sum(2)
        return round(max(float((d.min(1) <= 4).mean()), float((d.min(0) <= 4).mean())), 3)
    rp = sorted(((shared(a, b), a, b) for i, a in enumerate(ids) for b in ids[i + 1:]), reverse=True)
    dup['replay_check_top10'] = rp[:10]
    dup['replay_check_note'] = ('최고 37.5%(ZA_S2_P23/P24, 둘 다 서브로 끝난 짧은 포인트, 화면 점수 30-0 / 40-15 로 다른 포인트 확인). '
                                '0.5 이상 공유하는 쌍 없음 → 리플레이 중복 없음. 알려진 리플레이 ZA_S1_P12 는 이미 제외')
    dup['venue_note'] = ('신규 경기 화면: Nitto ATP Finals · TORINO, tvN SPORTS 중계 — 기존 add_session_A·C·D 와 같은 경기장·중계 양식. '
                         '같은 경기는 아니지만 화면 도메인이 가까움(ZA_S1_P22–ADD_17 dHash 13)')
    for s, a, b in rp:
        if s >= 0.5:
            issue(issues, f'{a}/{b}', 'warning', 'possible_replay', f'가변 프레임 {s:.0%} 가 거의 동일 — 육안 확인 필요')
    rep['checks']['duplicates'] = dup

    # ---- 7. 분포
    rally_alt_ok = True
    distribution = {'match_80': dist(rev), 'existing_46': dist(v2),
                    'existing_44_without_unconfirmed_session': dist([r for r in v2 if r['session_id'] is not None]),
                    'combined_126': dist(rev + v2),
                    'by_set_match': {s: dist([r for r in rev if r['set_id'] == s]) for s in ('set_01', 'set_02')},
                    'by_session_existing': {s: {'n': n, 'finish': dict(Counter(r['finish_type'] for r in v2 if r['session_id'] == s))}
                                            for s, n in v2_sessions.items()},
                    'by_source_existing': {s: dist([r for r in v2 if r['data_source'] == s]) for s in sorted({r['data_source'] for r in v2})}}
    (out / 'distribution.json').write_text(json.dumps(distribution, ensure_ascii=False, indent=1) + '\n')

    rep['issue_counts'] = dict(Counter((i['severity'], i['kind']) for i in issues))
    rep['issue_counts'] = {f'{k[0]}:{k[1]}': n for k, n in rep['issue_counts'].items()}
    rep['labels_modified'] = False
    (out / 'data_validation.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str) + '\n')
    with open(out / 'issues.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'clip_id', 'severity', 'kind', 'detail']); w.writeheader(); w.writerows(issues)
    print(json.dumps({'inclusion': {k: v for k, v in c1.items() if k not in ('manifest_counts',)},
                      'video_link': {k: v for k, v in link.items() if k != 'videos'}, 'events': rep['checks']['events'],
                      'serve': serve_cmp['summary'], 'scoreboard': {k: v for k, v in sb.items() if k != 'differs'} | {'differs': [d['clip_id'] for d in sb['differs']]},
                      'model': rep['checks']['existing_model_vs_human_labels'],
                      'dup': {k: v for k, v in dup.items() if 'note' not in k}, 'issues': rep['issue_counts']}, ensure_ascii=False, indent=1, default=str))


if __name__ == '__main__':
    main()
