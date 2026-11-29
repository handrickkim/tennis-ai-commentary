"""46개 합본 데이터셋 검증 (읽기 전용). 결과는 results/dataset_validation.json 에만 쓴다.

검사: 행 수·clip_id 중복·영상 경로·영상 SHA-256(원본 기록 대비)·종료 방식/득점 선수 정합성·타구 수/샷 순서·
검수 해설·사람 검수 기록·내보내기 파일 해시·검수 상태 파일과의 일치. 데이터는 고치지 않고 보고만 한다.
사용법: python -I -B validate_dataset.py
"""
from __future__ import annotations
import csv, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
DATASET_DIR = PROJECT / 'datasets/gold-combined-20261122-012046-1160ee81'
DATASET = DATASET_DIR / 'tennis_commentary_combined_reviewed.jsonl'
ORIG_CHECKSUMS = PROJECT / 'match-points-20261120-xN9aCS/review_package/checksums.csv'
ADD_DIR = PROJECT / 'additional-videos-20261121'
ADD_STATE = PROJECT / 'semiauto-commentary/additional_review_data/annotations.json'
POS = {'위쪽', '아래쪽'}
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
RALLY, SERVE = ('위너', '네트 실수', '아웃'), ('서브 에이스', '서비스 위너')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def latest_combined():
    dirs = sorted(p for p in (PROJECT / 'datasets').glob('gold-combined-*') if p.is_dir())
    return dirs[-1] if dirs else None


def check_row(r):
    """반환: (오류 목록, 참고 목록). 오류 = 정답 데이터 규칙 위반, 참고 = 사람이 볼 만한 점."""
    err, note = [], []
    ft, sp, rp, pw = r.get('finish_type'), r.get('server_position'), r.get('receiver_position'), r.get('point_winner')
    seq = r.get('shot_sequence') or []
    if sp not in POS or rp != OPP.get(sp):
        err.append(f'서브/리시브 위치 이상: {sp}/{rp}')
    if pw not in POS:
        err.append(f'득점 선수 이상: {pw}')
    if ft in RALLY:
        if r.get('shot_count') != len(seq):
            err.append(f"shot_count {r.get('shot_count')} != 샷 수 {len(seq)}")
        if len(seq) < 2:
            err.append('랠리인데 샷이 2개 미만')
        if [s.get('order') for s in seq] != list(range(1, len(seq) + 1)):
            err.append('order 가 1..N 연속이 아님')
        if seq and (seq[0].get('shot') != '서브' or seq[0].get('player_position') != sp):
            err.append('첫 샷이 서버의 서브가 아님')
        for a, b in zip(seq, seq[1:]):
            if a.get('player_position') == b.get('player_position'):
                err.append(f"{a.get('order')}→{b.get('order')} 같은 선수 연속 타구")
        last = seq[-1] if seq else {}
        if ft == '위너':
            if '위너' not in (last.get('shot') or ''):
                err.append('위너인데 마지막 샷에 위너 표기 없음')
            if last.get('player_position') != pw:
                err.append('위너인데 마지막 타구 선수 != 득점 선수')
        else:
            if last.get('player_position') == pw:
                err.append(f'{ft}인데 마지막 타구 선수 == 득점 선수')
        if any(s.get('shot') == '서브' for s in seq[1:]):
            err.append('랠리 중간에 서브')
    elif ft == '더블폴트':
        if pw != rp:
            err.append('더블폴트인데 득점 선수 != 리시버')
        if len(seq) != 2 or any(s.get('result') != '폴트' or s.get('player_position') != sp for s in seq):
            err.append('더블폴트 서브 시도 2개(폴트) 형식 아님')
        if r.get('serve_attempts') != 2 or r.get('rally_shot_count') != 0 or r.get('shot_count') not in (None, 0):
            err.append('더블폴트 카운트 형식 이상')
    elif ft in SERVE:
        if pw != sp:
            err.append(f'{ft}인데 득점 선수 != 서버')
        if r.get('shot_count') != 1 or r.get('rally_shot_count') != 0:
            err.append(f'{ft} shot_count/rally_shot_count 형식 이상')
        att = r.get('serve_attempts')
        if att not in (1, 2) or len(seq) != att or seq[-1].get('result') != ft or any(s.get('result') != '폴트' for s in seq[:-1]):
            err.append(f'{ft} 서브 시도 기록 이상')
    else:
        err.append(f'알 수 없는 종료 방식: {ft}')
    text = (r.get('commentary') or '').strip()
    if not text:
        err.append('해설 없음')
    if 'final_commentary' in r and r.get('final_commentary') != r.get('commentary'):
        prov = r.get('provenance') or {}
        if prov.get('original_commentary_reviewed') and r.get('commentary') == prov.get('original_commentary') \
                and r.get('final_commentary_source') == 'rule_template':
            # 원본 단계 사람 검수 해설 = commentary (기존 텍스트 QLoRA 정답과 동일), final_commentary 는 규칙 템플릿 사본
            note.append('commentary=원본 사람 검수 해설, final_commentary=규칙 템플릿(서로 다름) → 정답은 commentary 사용')
        else:
            err.append('final_commentary != commentary')
    # 해설 속 "N구째"가 shot_count 와 맞는지 (참고용)
    nums = [int(n) for n in re.findall(r'(\d+)구째', text)]
    if ft in RALLY and nums and max(nums) != r.get('shot_count'):
        note.append(f"해설의 '{max(nums)}구째' != shot_count {r.get('shot_count')}")
    if ft in RALLY and pw == sp and len(seq) % 2 == 0 and ft == '위너':
        err.append('위너 득점자가 서버인데 짝수 구')  # 교대 규칙 중복 확인
    rv = r.get('review') or {}
    if not (r.get('commentary_reviewed') and r.get('evaluation_eligible') and r.get('dataset_status') == 'human_reviewed'):
        err.append('검수/평가 플래그 미완료')
    if r.get('final_commentary_is_draft'):
        err.append('해설이 초안 상태')
    if rv.get('state') != 'completed' or not (rv.get('reviewer') or '').strip() or not all((rv.get('checklist') or {}).values()) \
            or len(rv.get('checklist') or {}) != 5:
        # 기존 18개 중 원본 데이터에서 이미 검수된 11개는 UI 검수 기록이 없을 수 있다
        if r.get('data_source') == 'original_18' and r.get('provenance', {}).get('original_commentary_reviewed'):
            note.append('원본 데이터셋 단계에서 검수된 행(웹 UI 검수 기록 없음)')
        else:
            err.append(f"사람 검수 기록 불완전: state={rv.get('state')} reviewer={rv.get('reviewer')}")
    return err, note


def main():
    out = {'dataset_dir': str(DATASET_DIR), 'latest_combined_dir': str(latest_combined())}
    assert latest_combined() == DATASET_DIR, f'최신 합본 폴더가 바뀌었습니다: {latest_combined()}'
    manifest = json.loads((DATASET_DIR / 'manifest.json').read_text())
    out['export_files'] = {n: {'expected': h, 'actual': sha256(DATASET_DIR / n), 'ok': sha256(DATASET_DIR / n) == h}
                           for n, h in manifest['files'].items()}
    rows = [json.loads(l) for l in DATASET.read_text(encoding='utf-8').splitlines() if l.strip()]
    ids = [r['clip_id'] for r in rows]
    out['dataset_sha256'] = sha256(DATASET)
    out['row_count'] = len(rows)
    out['by_source'] = {s: sum(r.get('data_source') == s for r in rows) for s in ('original_18', 'additional_28')}
    out['duplicate_clip_ids'] = sorted({i for i in ids if ids.count(i) > 1})
    out['excluded_unreviewed_rows'] = len((DATASET_DIR / 'unreviewed_excluded.jsonl').read_text().splitlines())

    orig = {}
    with open(ORIG_CHECKSUMS, encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            orig[row['relative_path']] = row['sha256']
    upload = json.loads(next(ADD_DIR.glob('upload-verification-*.json')).read_text())
    upload_sha = {f['filename']: f['sha256'] for f in upload['files']}

    per, video_sha = [], {}
    for r in rows:
        p = Path(r['video_path'])
        item = {'clip_id': r['clip_id'], 'finish_type': r['finish_type'], 'shot_count': r.get('shot_count'),
                'video_exists': p.is_file()}
        if p.is_file():
            actual = sha256(p); video_sha[r['clip_id']] = actual
            if r.get('data_source') == 'additional_28':
                expected = upload_sha.get(p.name); also = r['provenance'].get('video_sha256')
                item['video_sha256_ok'] = actual == expected == also
            else:
                rel = str(p.relative_to(PROJECT / 'match-points-20261120-xN9aCS/review_package'))
                item['video_sha256_ok'] = orig.get(rel) == actual
        item['errors'], item['notes'] = check_row(r)
        if not item['video_exists']:
            item['errors'].append('영상 파일 없음')
        elif not item['video_sha256_ok']:
            item['errors'].append('영상 SHA-256 불일치')
        per.append(item)
    out['duplicate_video_sha256'] = sorted({c for c, h in video_sha.items() if list(video_sha.values()).count(h) > 1})

    # 추가 28개: 검수 상태 파일(annotations.json)의 completed_record 와 내보낸 행 일치
    state = json.loads(ADD_STATE.read_text())
    items = state.get('items') or state.get('annotations') or {}
    mism = []
    for r in rows:
        if r.get('data_source') != 'additional_28':
            continue
        a = items.get(r['clip_id']) or {}
        rec = a.get('completed_record') or {}
        for k in ('server_position', 'point_winner', 'finish_type', 'shot_count', 'shot_sequence', 'serve_attempts'):
            if k in rec and rec[k] != r.get(k):
                mism.append(f"{r['clip_id']}.{k}")
        if a.get('status') != 'completed':
            mism.append(f"{r['clip_id']}.status={a.get('status')}")
        if a.get('video_sha256') != r['provenance'].get('video_sha256') or a.get('reviewer') != r['review'].get('reviewer'):
            mism.append(f"{r['clip_id']}.video_sha256/reviewer")
        if (a.get('commentary') or '').strip() and a.get('commentary').strip() != r['commentary'].strip():
            mism.append(f"{r['clip_id']}.commentary")
    out['additional_state_vs_export_mismatches'] = mism
    out['additional_state_keys_checked'] = len(items)

    # 서비스 위너 의미 차이: 리턴 접촉이 있었어도 shot_count=1 로 기록됨
    sw = []
    for r in rows:
        if r['finish_type'] == '서비스 위너':
            c = (r.get('review') or {}).get('comment') or ''
            sw.append({'clip_id': r['clip_id'], 'file': r['provenance'].get('source_filename'),
                       'filename_candidate': r['provenance'].get('filename_finish_candidate'),
                       'shot_count': r['shot_count'], 'serve_attempts': r.get('serve_attempts'),
                       'review_comment_mentions_return_contact': bool(re.search(r'리턴|라켓|맞혔|접촉|2구', c)),
                       'review_comment': c, 'commentary': r['commentary']})
    out['service_winner_cases'] = sw
    out['finish_type_counts'] = {f: sum(r['finish_type'] == f for r in rows) for f in RALLY + ('더블폴트',) + SERVE}
    out['candidate_mismatch'] = [{'clip_id': r['clip_id'], 'file': r['provenance']['source_filename'],
                                  'candidate': r['provenance']['filename_finish_candidate'], 'confirmed': r['finish_type']}
                                 for r in rows if r.get('data_source') == 'additional_28'
                                 and not r['provenance'].get('finish_matches_filename_candidate')]
    out['session_ids'] = {str(s): sum(r.get('session_id') == s for r in rows) for s in sorted({str(r.get('session_id')) for r in rows})}
    out['rows'] = per
    errors = {i['clip_id']: i['errors'] for i in per if i['errors']}
    out['rows_with_errors'] = errors
    out['rows_with_notes'] = {i['clip_id']: i['notes'] for i in per if i['notes']}
    out['success'] = (len(rows) == 46 and not out['duplicate_clip_ids'] and not errors and not mism
                      and all(v['ok'] for v in out['export_files'].values()) and out['excluded_unreviewed_rows'] == 0)
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results/dataset_validation.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: out[k] for k in ('row_count', 'by_source', 'duplicate_clip_ids', 'duplicate_video_sha256', 'export_files',
                                          'additional_state_vs_export_mismatches', 'additional_state_keys_checked',
                                          'finish_type_counts', 'session_ids', 'rows_with_errors', 'rows_with_notes', 'success')},
                     ensure_ascii=False, indent=1))
    print('service winners:', [(s['clip_id'], s['file'], s['review_comment_mentions_return_contact']) for s in sw])
    print('candidate mismatch:', [(c['clip_id'], c['file'], c['confirmed']) for c in out['candidate_mismatch']])
    sys.exit(0 if out['success'] else 1)


if __name__ == '__main__':
    main()
