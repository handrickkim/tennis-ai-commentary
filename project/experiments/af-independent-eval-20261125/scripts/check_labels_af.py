"""AF 독립 평가 라벨 검사 (읽기만). 사람 라벨을 바꾸거나 채우지 않는다.
현재 구간 = 자동 분할 결과(results/points_af.json) + 사람 구간 수정(segments/segments_af.json: 분리·병합·시간 조정·제외).
검사: 포인트 ID 중복·미등록, 구간 겹침·ID 중복(구간 메타데이터), 라벨 행의 구간이 현재 구간과 같은지(다르면 재검수 필요 = 오류),
      필수 항목 누락, 종료 방식 ↔ 상위 그룹, 에이스·SW 득점=서버, DF 득점=리시버, 마지막 타구 선수 ↔ 종료 방식·득점 선수,
      서브 리턴 유형, OUT 표시, 영상 구간 문제·판단불가 집계, 메모의 명시적 지정과 선택값 충돌
      (semiauto-commentary/af_label_store.consistency_warnings 재사용).
분리·병합으로 대체된 포인트의 라벨은 보존 행으로만 세고 평가 대상에서 뺀다.
'판단불가'·빈칸 항목은 검사하지 않음(정답으로 간주하지 않음). 미검수 행은 누락이 아니라 미검수로 셈.
사용: check_labels_af.py [labels_af.csv] [segments_af.json] [기준 구간 json(기본: results/base_points.json 이 가리키는 파일)]   출력: results/label_check.json (인자 없을 때만)
"""
from __future__ import annotations
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import json, sys, tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PROJECT = ROOT.parents[1]
SEMI = PROJECT / 'semiauto-commentary'
if not SEMI.is_dir():   # 폴더 복사본에서 실행할 때
    SEMI = Path((_WS + '/tennis-commentary/semiauto-commentary'))
sys.path.insert(0, str(SEMI))
from af_label_store import AFLabelStore, NOT_TARGET, end_phase, consistency_warnings, SIDES3, FINISHES, CERTAINTY  # noqa: E402


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'labels/labels_af.csv'
    seg = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'segments/segments_af.json'
    res = {'labels_file': str(path), 'segments_file': str(seg), 'exists': path.exists(), 'segments_edited': seg.exists(),
           'errors': [], 'warnings': {}, 'counts': {}}
    try:
        with tempfile.TemporaryDirectory() as tmp:   # 상태 폴더는 읽지 않도록 빈 임시 폴더
            st = AFLabelStore(ROOT, labels_path=path, state_dir=Path(tmp), segments_path=seg, points_file=Path(sys.argv[3]) if len(sys.argv) > 3 else None)
    except ValueError as error:
        res['errors'].append(f'라벨·구간 파일을 읽을 수 없습니다: {error}')
        st = None
    if st is not None:
        if not path.exists():
            res['note'] = '라벨 파일이 아직 없습니다(저장 전).'
        rows = st.rows
        active_labeled = [p for p in st.order if st.labeled(p)]
        for pid in active_labeled:
            r = rows[pid]
            if st.is_stale(pid):
                res['errors'].append(f'{pid}: 재검수 필요 — 라벨 저장 후 구간이 바뀜(라벨 {r["start_seconds"]}–{r["end_seconds"]}초, 현재 '
                                     f'{st.points[pid]["start_seconds"]:.3f}–{st.points[pid]["end_seconds"]:.3f}초)')
            miss = [k for k in ('server', 'point_winner', 'finish_type', 'certainty') if not r.get(k)]
            if miss: res['errors'].append(f'{pid}: 필수 항목 누락 {miss}')
            bad = [k for k, allowed in (('server', SIDES3), ('point_winner', SIDES3), ('finish_type', FINISHES), ('certainty', CERTAINTY)) if r.get(k) and r[k] not in allowed]
            if bad: res['errors'].append(f'{pid}: 허용 외 값 {bad}')
            if r.get('end_phase', '') != end_phase(r.get('finish_type', '')):
                res['errors'].append(f'{pid}: 상위 그룹 {r.get("end_phase")!r} ≠ 종료 방식 {r.get("finish_type")!r}')
            if r['certainty'] == '확실' and '판단불가' in (r['server'], r['point_winner'], r['finish_type']):
                res['errors'].append(f'{pid}: 확실인데 필수 항목에 판단불가')
            w = consistency_warnings(r)
            if w: res['warnings'][pid] = w
        target = [p for p in st.order if st.points[p]['confidence'] not in NOT_TARGET]
        usable = [p for p in target if st.labeled(p) and not st.is_stale(p)]
        lab = {p: rows[p] for p in usable}
        retired_labeled = [p for p in st.points if st.points[p]['status'] == 'retired' and st.labeled(p)]
        res['counts'] = {
            'active_points': len(st.order), 'targets(제외 뺌)': len(target), 'labeled_targets': len(usable),
            'not_started_targets': sum(st.status(p) in ('not_started', 'relabel') for p in target),
            'needs_relabel(재라벨)': [p for p in target if st.status(p) == 'relabel'],
            'stale(재검수)': [p for p in target if st.is_stale(p)],
            'labeled_excluded': [p for p in st.order if st.points[p]['confidence'] in NOT_TARGET and st.labeled(p)],
            'retired_labeled(보존·평가 제외)': retired_labeled,
            'segment_revision': st.overlay['revision'],
            'segment_edits': Counter(st.points[p]['origin'] for p in st.order),
            'segment_review_open': [p for p in target if st.segment_status(p) == 'review'],
            'certainty': dict(Counter(r['certainty'] for r in lab.values())),
            'finish_type': dict(Counter(r['finish_type'] for r in lab.values())), 'end_phase': dict(Counter(r['end_phase'] or '(판단불가)' for r in lab.values())),
            'segment_issue': dict(Counter(r['segment_issue'] or '(미기록)' for r in lab.values())),
            'undecidable_fields': {k: sum(r[k] == '판단불가' for r in lab.values()) for k in ('server', 'point_winner', 'finish_type', 'last_hitter', 'return_type')},
            'segment_problem_rows': [p for p, r in lab.items() if r['segment_issue'] in ('시작 누락', '종료 누락', '리플레이', '기타')],
            'by_set': {s: {'targets': sum(st.points[p]['set_key'] == s for p in target), 'labeled': sum(st.points[p]['set_key'] == s for p in usable),
                           'usable(확실)': sum(st.points[p]['set_key'] == s and lab[p]['certainty'] == '확실' for p in usable)} for s in ('S1', 'S2', 'S3')}}
        res['eval_point_ids'] = usable
    res['ok'] = not res['errors']
    if len(sys.argv) <= 1:
        (ROOT / 'results').mkdir(exist_ok=True)
        (ROOT / 'results/label_check.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
