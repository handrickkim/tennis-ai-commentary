"""2차: 점수판 판독 → 득점 선수 교차 검증. 1차 영상 예측(results/video_predictions.jsonl)이 이미 저장돼 있어야 실행.
영상 예측 값은 바꾸지 않고, 판독 결과·일치 여부·최종 후보를 별도 필드로 기록한다. 종료 방식·마지막 타구는 건드리지 않는다.

판독기: 기본 Qwen3-VL(어댑터 끔) + reader_v2_check.PROMPT_V2(글자 그대로 옮겨 적기) + 형식별 규칙 파싱
  형식(영상별 사전 고정, 화면 보고 정함): set_01 = [게임, 포인트], set_02 = [1세트 점수, 게임, 포인트]
  → 줄 끝 숫자/AD 토큰이 형식 칸 수와 같으면 (게임=끝에서 둘째, 포인트=끝), 하나 적으면 (게임=끝, 포인트 빈칸)
  서브 표시: scoreboard.MARKER_PROMPT + marker_row(이름 대조)
시작 점수 = 경기 구간 시작 +0.3/+0.5/+0.7초 3장 중 2장 이상 같은 값
득점 후 점수 = 경기 구간 마지막 3초 ~ 종료 후 구간을 0.5초 간격으로 읽어, 시작 점수와 다른 값이 연속 2회 처음 나온 값
판정 = scoreboard.decide(시작, 득점 후) — 한 포인트 변화로 설명될 때만 decided
화면 위치 대응 = 서브 표시 줄 + 1차 영상 예측의 서브 선수(variable) — 서브 선수가 미확정이면 대응 불가
최종 후보 규칙
  영상·점수판 모두 결정 + 같음 → agree, 최종 후보 = 그 값
  다름 → disagree, 최종 후보 = 미확정(사람 검수)
  점수판 판정 불가 → scoreboard_unavailable, 최종 후보 = 미확정(영상 예측은 '미검증 후보'로만 남김)
  영상 미확정 + 점수판 결정 → scoreboard_only, 최종 후보 = 미확정(점수판 값은 참고로 기록, 사람 검수)
출력: results/scoreboard_crosscheck.jsonl, results/crosscheck_summary.json
"""
from __future__ import annotations
import json, re, sys
from collections import Counter
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-varframes-scoreboard-20261122'))
sys.path.insert(0, str(PROJECT / 'experiments/scoreboard-feasibility-20261122'))
sys.path.insert(0, str(PROJECT / 'experiments/finetune-20261121-d9de859ba5'))
import scoreboard as sb  # noqa: E402
import common as ft  # noqa: E402
from reader_v2_check import PROMPT_V2, TAIL  # noqa: E402
NCOLS = {'set_01': 2, 'set_02': 3}
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}


def parse_fmt(text, ncols):
    t = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip(); i = t.find('{')
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[i:]) if i >= 0 else (None, None)
    except Exception:
        return None
    if not isinstance(obj, dict) or obj.get('visible') is False or not isinstance(obj.get('rows'), list) or len(obj['rows']) != 2:
        return None
    state, names = [], []
    for row in obj['rows']:
        s = re.sub(r'[\(（]\s*\d{1,2}\s*[\)）]', ' ', str(row)).upper(); m = TAIL.search(' ' + s)
        if not m:
            return None
        toks = m.group(1).split()
        if len(toks) >= ncols:
            g, p = toks[-2], toks[-1]
        elif len(toks) == ncols - 1:
            g, p = toks[-1], ''
        else:
            return None
        if not g.isdigit() or not (0 <= int(g) <= 7) or not (p in sb.POINTS or p.isdigit()):
            return None
        state.append((int(g), p)); names.append((' ' + s)[:m.start()].strip())
    if state[0][1] == 'AD' and state[1][1] != 'AD':
        state[1] = (state[1][0], '')
    elif state[1][1] == 'AD' and state[0][1] != 'AD':
        state[0] = (state[0][0], '')
    return {'state': (state[0][0], state[0][1], state[1][0], state[1][1]), 'names': names}


def main():
    vp_path = ROOT / 'results/video_predictions.jsonl'; out_p = ROOT / 'results/scoreboard_crosscheck.jsonl'
    if not vp_path.exists():
        raise SystemExit('1차 영상 예측이 먼저 저장돼야 함')
    if out_p.exists():
        raise FileExistsError('기존 결과 보존')
    vp = {(r['point_id'], r['frames_kind']): r for r in map(json.loads, vp_path.read_text().splitlines())}
    man = json.loads((ROOT / 'results/frame_manifest.json').read_text())['points']
    final = {p['point_id']: p for p in json.loads((ROOT / 'results/points_final.json').read_text())['points']}
    processor = ft.load_processor(); model = ft.load_base(training=False); model.eval()
    caps = {}; rows = []
    for pid, e in man.items():
        sid = final[pid]['set_id']; nc = NCOLS[sid]; fps = e['source_fps']; a, en = e['window']; pe = e['post'][1]
        cap = caps.setdefault(e['video_path'], cv2.VideoCapture(e['video_path']))
        rd = lambda i: (cap.set(cv2.CAP_PROP_POS_FRAMES, i), cap.read())[1][1]
        starts = []
        for i in (a + 9, a + 15, a + 21):
            rgb = sb.crop(rd(i)); raw = sb.ask(model, processor, rgb, PROMPT_V2, ft.generate, max_new_tokens=96); r = parse_fmt(raw, nc)
            mk = sb.marker_row(sb.ask(model, processor, rgb, sb.MARKER_PROMPT, ft.generate), r['names']) if r else None
            starts.append({'frame': i, 'raw': raw, 'state': r['state'] if r else None, 'marker_row': mk})
        c = Counter(s['state'] for s in starts if s['state']).most_common(1)
        before = c[0][0] if c and c[0][1] >= 2 else None
        mc = Counter(s['marker_row'] for s in starts if s['marker_row']).most_common(1)
        marker = mc[0][0] if mc and mc[0][1] >= 2 else None
        late, after, prev = [], None, None
        for i in range(max(a, en - int(3 * fps)), pe, 15):
            raw = sb.ask(model, processor, sb.crop(rd(i)), PROMPT_V2, ft.generate, max_new_tokens=96); r = parse_fmt(raw, nc)
            st = r['state'] if r else None; late.append({'frame': i, 't': round(i / fps, 2), 'raw': raw, 'state': st})
            if before and st and st != before and st == prev and after is None:
                after = st
            prev = st
        dec = sb.decide(before, after) if before and after else {'status': 'unreadable' if not before else 'not_updated', 'winner_row': None,
                                                                  'reason': '시작 점수 판독 실패' if not before else '득점 후 갱신 장면 없음/판독 실패'}
        for kind in ('variable', 'uniform8'):
            v = vp[(pid, kind)]['video_prediction']
            side, st = sb.winner_side(dec, marker, v['server'] if v['server'] in OPP else None)
            vw = v['point_winner'] if v['point_winner'] in OPP else None
            if side and vw:
                agree = 'agree' if side == vw else 'disagree'
            elif side and not vw:
                agree = 'scoreboard_only'
            else:
                agree = 'scoreboard_unavailable'
            fin = side if agree == 'agree' else '미확정'
            review = []
            if agree != 'agree':
                review.append('point_winner')
            if v['server'] not in OPP:
                review.append('server')
            review.append('finish_type')   # 종료 방식은 점수판으로 검증 불가 → 항상 사람 확인
            rows.append({'point_id': pid, 'frames_kind': kind, 'video_prediction': v, 'scoreboard': {
                'reader': 'Qwen3-VL-4B base + PROMPT_V2 + format parse', 'format_cols': nc, 'before': before, 'after': after,
                'serving_row': marker, 'decision': dec, 'winner_side': side, 'mapping_status': st,
                'start_reads': starts, 'late_reads': late},
                'winner_agreement': agree, 'final_candidate': {'server': v['server'], 'point_winner': fin, 'finish_type': v['finish_type']},
                'final_note': '종료 방식·서브 선수는 영상 예측 그대로(점수판으로 수정하지 않음)', 'needs_human_review': review})
        print(pid, before, '→', after, dec['status'], 'marker', marker, '| var', rows[-2]['winner_agreement'], rows[-2]['scoreboard']['winner_side'],
              'vs', vp[(pid, 'variable')]['video_prediction']['point_winner'], flush=True)
    out_p.write_text(''.join(json.dumps(r, ensure_ascii=False, default=list) + '\n' for r in rows))


if __name__ == '__main__':
    main()
