"""정규화 데이터셋 v2 생성 (원본 합본·검수 기록은 읽기만 한다).

입력: datasets/gold-combined-20261122-012046-1160ee81 (46개, 사람 검수 완료)
출력: datasets/gold-mm-events-v2-<날짜>-<sha8>/  (새 폴더, 기존 폴더 덮어쓰기 금지)
  - tennis_mm_events_v2.jsonl   : 46행, 정규화·세션 부여 반영. 각 행 normalization 에 원래 값/변경 값/이유
  - normalization_log.csv       : 변경 내역 전체
  - session_assignment.json     : 추가 영상 세션 근거(화면 점수판의 선수 이름 쌍·시드·경기장)
  - validation.json             : 재검사 결과 (정합성 + 18/28 프레임 중복 검사)
  - manifest.json

정규화 규칙 (사용자 결정 2026-11-22):
  1) 서비스 위너 중 검수 의견에 리시버의 리턴 접촉(실제 2구)이 기록된 행: shot_count 1→2, rally_shot_count 0→1,
     shot_sequence 끝에 {"player_position": 리시버, "shot": "리턴"} 추가 (리턴 타구 종류는 기록이 없어 쓰지 않음), return_contact=true
  2) 서브 에이스: shot_count 1 유지, return_contact=false 표시만
  3) 더블폴트: rally_shot_count 0 유지, shot_count null→0 (랠리 타구 0구), serve_attempts=2 로 서브 시도 2회 별도 표현
세션: 화면 점수판에서 같은 두 선수 이름(+시드 표기)과 같은 경기장이 모두 확인된 영상끼리만 같은 session_id. 대회명만 같은 경우 부여하지 않음.
사용법: python -I -B build_dataset_v2.py
"""
from __future__ import annotations
import csv, copy, hashlib, io, json, os, re, sys, tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
SRC_DIR = PROJECT / 'datasets/gold-combined-20261122-012046-1160ee81'
SRC = SRC_DIR / 'tennis_commentary_combined_reviewed.jsonl'
SRC_SHA256 = '1160ee812b892f1d280aadfe53d30b7241579afa9143d26d31ce26eb54a18269'
FRAME_MANIFEST = PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json'
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
RALLY, SERVE = ('위너', '네트 실수', '아웃'), ('서브 에이스', '서비스 위너')

# 화면 점수판 판독 결과(사람이 프레임 확대 이미지로 확인). 선수 이름은 근거 기록용이며 모델 입력에는 쓰지 않는다.
SESSIONS = {
    'add_session_A': {'clips': ['ADD_01', 'ADD_02', 'ADD_08', 'ADD_09', 'ADD_10', 'ADD_11', 'ADD_15', 'ADD_16', 'ADD_17', 'ADD_18'],
                      'evidence': '점수판 B.쉘튼(3) vs R.호다르(8), 경기장 TORINO(Nitto ATP Finals) — 10개 모두 같은 선수 쌍·시드·경기장'},
    'add_session_B': {'clips': ['ADD_03', 'ADD_04', 'ADD_05', 'ADD_06', 'ADD_07', 'ADD_13', 'ADD_14', 'ADD_19', 'ADD_20'],
                      'evidence': '점수판 T.프리츠 vs R.호다르(시드 표기 없음), 경기장 WASHINGTON D.C. — 9개 모두 같은 선수 쌍·경기장'},
    'add_session_C': {'clips': ['ADD_21', 'ADD_22', 'ADD_28'],
                      'evidence': '점수판 C.알카라스 vs F.티아포, 경기장 TORINO 배너 — 3개 같은 선수 쌍·경기장'},
    'add_session_D': {'clips': ['ADD_23', 'ADD_24'],
                      'evidence': '점수판 C.알카라스 vs F.코볼리, 경기장 TORINO 배너 — 2개 같은 선수 쌍·경기장'},
    'add_session_E': {'clips': ['ADD_26', 'ADD_27'],
                      'evidence': '점수판 알렉산더 즈베레프(1) vs 벤 쉘튼(8), 녹색 외곽 하드코트(같은 점수판 양식) — 2개 같은 선수 쌍·시드'},
}
UNCONFIRMED = {
    'ADD_12': '점수판이 보이지 않음(경기장 WASHINGTON 만 확인) — 대회명만으로 세션 부여하지 않음',
    'ADD_25': '점수판이 보이지 않음(경기장 TORINO 만 확인) — 대회명만으로 세션 부여하지 않음',
}
SESSION_LIMIT = ('같은 대회에서 같은 두 선수가 두 번 맞붙은 경우(예: 라운드로빈과 결승)는 영상만으로 완전히 배제할 수 없음. '
                 '그룹 안 점수 진행에 모순은 없었음.')
ORIGINAL_SESSIONS = {
    'match_session_M01': '점수판 A.드미노(5) vs C.알카라스(2), ERSTE(빈) 회색 코트',
    'match_session_M02': '점수판 카를로스 알카라스(1) vs 알렉스 드미노(6) QUARTERFINAL, MELBOURNE',
    'match_session_M03': '점수판 N.조코비치(6) vs D.메드베데프, BEIJING',
    'match_session_M04': '점수판 P.마르티네스 vs N.조코비치(4) 1ST ROUND, MELBOURNE',
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def return_contact_recorded(r) -> bool:
    c = (r.get('review') or {}).get('comment') or ''
    return bool(re.search(r'2구', c) and re.search(r'리턴', c))


def normalize(r):
    n = copy.deepcopy(r); changes = []

    def change(field, old, new, reason):
        changes.append({'field': field, 'original': old, 'normalized': new, 'reason': reason})

    if r.get('data_source') == 'additional_28':
        sid = next((s for s, v in SESSIONS.items() if r['clip_id'] in v['clips']), None)
        n['session_id'] = sid
        n['session_status'] = 'confirmed_by_scoreboard' if sid else 'unconfirmed'
        n['session_evidence'] = SESSIONS[sid]['evidence'] if sid else UNCONFIRMED[r['clip_id']]
        if sid != r.get('session_id'):
            change('session_id', r.get('session_id'), sid, '화면 점수판 선수 쌍·경기장 확인 (session_assignment.json)')
    else:
        n['session_status'] = 'original_dataset'
        n['session_evidence'] = ORIGINAL_SESSIONS[r['session_id']]
    ft = r['finish_type']
    if ft == '서비스 위너':
        if not return_contact_recorded(r):
            raise ValueError(f"{r['clip_id']}: 리턴 접촉 기록 없음 — 규칙 미정, 정규화 중단")
        n['shot_count'] = 2; n['rally_shot_count'] = 1
        n['shot_sequence'] = r['shot_sequence'] + [{'player_position': r['receiver_position'], 'shot': '리턴'}]
        n['return_contact'] = True
        why = '리시버가 리턴을 실제로 쳤음(검수 의견에 실제 2구 기록) → 서브 1구 + 리턴 1구 = 2구로 정규화'
        change('shot_count', r['shot_count'], 2, why)
        change('rally_shot_count', r['rally_shot_count'], 1, why)
        change('shot_sequence', r['shot_sequence'], n['shot_sequence'], why + ' (리턴 타구 종류는 기록이 없어 "리턴"으로만 표기)')
    elif ft == '서브 에이스':
        n['return_contact'] = False
    elif ft == '더블폴트':
        if r.get('shot_count') is not None:
            raise ValueError('더블폴트 shot_count 가 null 이 아님 — 규칙 재확인 필요')
        n['shot_count'] = 0
        change('shot_count', None, 0, '더블폴트: 랠리 타구 0구(rally_shot_count=0 유지), 서브 시도 2회는 serve_attempts=2·shot_sequence 로 별도 표현')
        if r.get('serve_attempts') != 2:
            raise ValueError('더블폴트 serve_attempts != 2')
    n['last_hitter_position'] = n['shot_sequence'][-1]['player_position']
    n['normalization'] = changes
    n['dataset_version'] = 'gold-mm-events-v2'
    return n, changes


def check_v2(r):
    err = []
    ft, sp, rp, pw, seq = r['finish_type'], r['server_position'], r['receiver_position'], r['point_winner'], r['shot_sequence']
    if rp != OPP.get(sp) or pw not in OPP:
        err.append('위치 값 이상')
    if not (r.get('commentary') or '').strip():
        err.append('해설 없음')
    if ft in RALLY:
        if r['shot_count'] != len(seq) or len(seq) < 2 or [s.get('order') for s in seq] != list(range(1, len(seq) + 1)):
            err.append('랠리 타구 수/순서 이상')
        if seq[0]['shot'] != '서브' or seq[0]['player_position'] != sp or any(s['shot'] == '서브' for s in seq[1:]):
            err.append('서브 위치 이상')
        if any(a['player_position'] == b['player_position'] for a, b in zip(seq, seq[1:])):
            err.append('같은 선수 연속 타구')
        if ft == '위너' and ('위너' not in seq[-1]['shot'] or seq[-1]['player_position'] != pw):
            err.append('위너 정합성')
        if ft != '위너' and seq[-1]['player_position'] == pw:
            err.append('실수 정합성')
    elif ft == '더블폴트':
        if pw != rp or r['shot_count'] != 0 or r['rally_shot_count'] != 0 or r['serve_attempts'] != 2 or len(seq) != 2 \
                or any(s.get('result') != '폴트' or s['player_position'] != sp for s in seq):
            err.append('더블폴트 형식')
    elif ft == '서브 에이스':
        att = r['serve_attempts']
        if pw != sp or r['shot_count'] != 1 or r['rally_shot_count'] != 0 or r.get('return_contact') is not False \
                or len(seq) != att or seq[-1].get('result') != ft or any(s.get('result') != '폴트' for s in seq[:-1]):
            err.append('에이스 형식')
    elif ft == '서비스 위너':
        att = r['serve_attempts']; serves = seq[:-1]
        if pw != sp or r['shot_count'] != 2 or r['rally_shot_count'] != 1 or r.get('return_contact') is not True \
                or len(serves) != att or serves[-1].get('result') != ft or any(s.get('result') != '폴트' for s in serves[:-1]) \
                or seq[-1] != {'player_position': rp, 'shot': '리턴'}:
            err.append('서비스 위너 형식')
    else:
        err.append('알 수 없는 종료 방식')
    if r['last_hitter_position'] != seq[-1]['player_position']:
        err.append('last_hitter 이상')
    if r.get('data_source') == 'additional_28' and r['session_status'] == 'confirmed_by_scoreboard' and not r['session_id']:
        err.append('세션 상태 이상')
    return err


def dhash(path):
    import cv2
    g = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
    s = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def main():
    raw = SRC.read_bytes()
    if sha(raw) != SRC_SHA256:
        raise SystemExit('원본 합본 해시 불일치')
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    assert len(rows) == 46
    all_listed = [c for v in SESSIONS.values() for c in v['clips']] + list(UNCONFIRMED)
    add_ids = sorted(r['clip_id'] for r in rows if r.get('data_source') == 'additional_28')
    assert sorted(all_listed) == add_ids and len(all_listed) == len(set(all_listed)) == 28, '세션 표가 추가 28개를 정확히 한 번씩 덮지 않음'
    out, log = [], []
    for r in rows:
        n, ch = normalize(r); out.append(n)
        for c in ch:
            log.append({'clip_id': r['clip_id'], **{k: json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v for k, v in c.items()}})
    errors = {r['clip_id']: e for r in out if (e := check_v2(r))}
    # 18 ↔ 28 프레임 중복(같은 장면) 검사: 8프레임 dHash 256bit 최소 해밍 거리
    fm = json.loads(FRAME_MANIFEST.read_text())['clips']
    base = FRAME_MANIFEST.parents[1]
    hashes = {c: [dhash(base / f['file']) for f in v['frames']] for c, v in fm.items()}
    orig = [r['clip_id'] for r in out if r.get('data_source') == 'original_18']
    pairs = []
    for a in orig:
        for b in add_ids:
            d = min(bin(x ^ y).count('1') for x in hashes[a] for y in hashes[b])
            pairs.append((d, a, b))
    pairs.sort()
    within_orig = sorted((min(bin(x ^ y).count('1') for x in hashes[a] for y in hashes[b]), a, b)
                         for i, a in enumerate(orig) for b in orig[i + 1:])
    exact_rgb = {f['rgb_sha256'] for c in orig for f in fm[c]['frames']} & {f['rgb_sha256'] for c in add_ids for f in fm[c]['frames']}
    validation = {
        'rows': len(out), 'rule_errors': errors, 'normalized_rows': sorted({l['clip_id'] for l in log if l['field'] != 'session_id'}),
        'session_changes': sorted(l['clip_id'] for l in log if l['field'] == 'session_id'),
        'counts_by_finish': {f: sum(r['finish_type'] == f for r in out) for f in RALLY + ('더블폴트',) + SERVE},
        'sessions': {s: sum(r['session_id'] == s for r in out) for s in sorted({str(r['session_id']) for r in out})},
        'unconfirmed_session': sorted(r['clip_id'] for r in out if r.get('session_status') == 'unconfirmed'),
        'original_vs_additional_overlap': {
            'player_pairs_or_venues_shared': False,
            'player_pair_note': '기존 18개 경기(M01 빈, M02/M04 멜버른, M03 베이징)와 추가 28개(토리노, 워싱턴, 즈베레프-쉘튼)는 선수 쌍·경기장이 모두 다름',
            'exact_frame_rgb_overlap': len(exact_rgb),
            'dhash_min_hamming_18_vs_28_top5': pairs[:5],
            'dhash_min_hamming_within_18_different_clips_top3_for_reference': within_orig[:3],
            'method': '각 클립 8프레임(640px) 256bit dHash, 클립 쌍마다 64개 프레임 조합의 최소 해밍 거리'},
        'review_records_unchanged': all(o['review'] == r['review'] and o['commentary'] == r['commentary'] for o, r in zip(out, rows)),
    }
    validation['success'] = not errors and validation['review_records_unchanged'] and not exact_rgb
    body = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out).encode()
    name = f"gold-mm-events-v2-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{sha(body)[:8]}"
    dest = PROJECT / 'datasets' / name
    if dest.exists():
        raise FileExistsError(dest)
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=['clip_id', 'field', 'original', 'normalized', 'reason']); w.writeheader(); w.writerows(log)
    files = {'tennis_mm_events_v2.jsonl': body, 'normalization_log.csv': ('﻿' + buf.getvalue()).encode(),
             'session_assignment.json': json.dumps({'rule': '화면 점수판의 같은 두 선수 이름(+시드)과 같은 경기장이 모두 확인된 영상끼리만 같은 session_id. 대회명만으로는 부여하지 않음.',
                                                     'sessions': SESSIONS, 'unconfirmed': UNCONFIRMED, 'limitation': SESSION_LIMIT,
                                                     'original_18_sessions': ORIGINAL_SESSIONS}, ensure_ascii=False, indent=2).encode(),
             'validation.json': json.dumps(validation, ensure_ascii=False, indent=2).encode()}
    manifest = {'name': name, 'created_at': datetime.now().astimezone().isoformat(timespec='seconds'), 'source_dataset': str(SRC),
                'source_sha256': SRC_SHA256, 'rows': len(out), 'normalization_changes': len(log),
                'rules': __doc__.split('정규화 규칙')[1].strip(), 'files': {k: sha(v) for k, v in files.items()},
                'validation_success': validation['success']}
    files['manifest.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    tmp = Path(tempfile.mkdtemp(prefix='.tmp-', dir=PROJECT / 'datasets'))
    for k, v in files.items():
        (tmp / k).write_bytes(v); os.chmod(tmp / k, 0o440)
    os.replace(tmp, dest)
    print(name)
    print(json.dumps({k: validation[k] for k in validation if k != 'original_vs_additional_overlap'}, ensure_ascii=False, indent=1))
    print(json.dumps(validation['original_vs_additional_overlap'], ensure_ascii=False, indent=1))
    sys.exit(0 if validation['success'] else 1)


if __name__ == '__main__':
    main()
