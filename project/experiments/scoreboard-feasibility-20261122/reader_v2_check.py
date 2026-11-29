"""점수판 판독기 시드 혼동 수정 가능성 점검 (1회 비교, 반복 조정 없음).

v1 (기존, multimodal-varframes-scoreboard/scoreboard.py): VLM 이 games/points 를 직접 JSON 으로 채움 → 시드 '(5)' 를 게임 수로 읽는 오류
v2 (수정안): VLM 은 각 줄의 글자를 그대로 옮겨 적기만 하고, 파싱은 규칙으로 처리
    - 괄호 안 숫자(시드) 제거 → 줄 끝의 숫자/AD 토큰만 점수로 사용
    - 끝 토큰 2개: (게임 수, 포인트) / 1개: (게임 수, 빈 포인트) / 포인트가 0·15·30·40·AD 가 아니면 빈 포인트로 보고 그 값을 게임 수로
    - 한쪽 AD 면 다른 쪽 빈칸(기존 규칙 재사용)
비교 대상: 수동 판독표(manual_reference.py)의 포인트 시작 점수. 각 영상 경기 구간 시작 +6/+12/+18 프레임.
출력: results/reader_v2_check.json
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-varframes-scoreboard-20261122'))
sys.path.insert(0, str(PROJECT / 'experiments/finetune-20261121-d9de859ba5'))
import common as ft  # noqa: E402
import scoreboard as sb  # noqa: E402
from manual_reference import REF  # noqa: E402

PROMPT_V2 = ('이 이미지는 테니스 중계 점수판입니다. 두 줄 각각에 보이는 글자와 숫자를 왼쪽에서 오른쪽 순서대로 빠짐없이 그대로 옮겨 적으세요. '
             '괄호와 그 안의 숫자도 그대로 적으세요. JSON 한 줄로만 답하세요: {"visible": true, "rows": ["첫째 줄 내용", "둘째 줄 내용"]}\n'
             '점수판이 없거나 읽을 수 없으면 {"visible": false}')
TAIL = re.compile(r'((?:\s+(?:AD|\d{1,2}))+)\s*$')


def parse_v2(text):
    t = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.M).strip(); i = t.find('{')
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[i:]) if i >= 0 else (None, None)
    except Exception:
        return None
    if not isinstance(obj, dict) or obj.get('visible') is False or not isinstance(obj.get('rows'), list) or len(obj['rows']) != 2:
        return None
    state, names = [], []
    for row in obj['rows']:
        s = re.sub(r'[\(（]\s*\d{1,2}\s*[\)）]', ' ', str(row)).upper()          # 시드 제거
        m = TAIL.search(' ' + s)
        if not m:
            return None
        toks = m.group(1).split()
        name = (' ' + s)[:m.start()].strip()
        if len(toks) >= 2 and (toks[-1] in sb.POINTS) and toks[-2].isdigit():
            g, p = int(toks[-2]), toks[-1]
        else:
            g, p = (int(toks[-1]), '') if toks[-1].isdigit() else (None, None)
        if g is None or not (0 <= g <= 7):
            return None
        state.append((g, p)); names.append(name)
    if state[0][1] == 'AD' and state[1][1] != 'AD':
        state[1] = (state[1][0], '')
    elif state[1][1] == 'AD' and state[0][1] != 'AD':
        state[0] = (state[0][0], '')
    return {'state': (state[0][0], state[0][1], state[1][0], state[1][1]), 'names': names}


def main():
    fm = json.loads((PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json').read_text())['clips']
    processor = ft.load_processor(); model = ft.load_base(training=False); model.eval()
    res = {}; tally = {'v1_state': 0, 'v2_state': 0, 'v2_marker': 0, 'frames': 0}
    for cid, (before, *_rest) in REF.items():
        marker = _rest[2]
        if before is None:
            continue
        c = fm[cid]; cap = cv2.VideoCapture(c['video_path']); rs = []
        for off in (6, 12, 18):
            cap.set(cv2.CAP_PROP_POS_FRAMES, c['window'][0] + off); ok, f = cap.read(); rgb = sb.crop(f)
            r1 = sb.parse_reading(sb.read_crop(model, processor, rgb, ft.generate))
            raw2 = sb.ask(model, processor, rgb, PROMPT_V2, ft.generate, max_new_tokens=96); r2 = parse_v2(raw2)
            mrow = None
            if r2:
                mrow = sb.marker_row(sb.ask(model, processor, rgb, sb.MARKER_PROMPT, ft.generate), r2['names'])
            item = {'frame': c['window'][0] + off, 'v1': r1['state'] if r1 else None, 'v2_raw': raw2, 'v2': r2['state'] if r2 else None,
                    'v2_marker': mrow}
            item['v1_ok'] = item['v1'] == tuple(before); item['v2_ok'] = item['v2'] == tuple(before); item['marker_ok'] = mrow == marker
            rs.append(item); tally['frames'] += 1
            tally['v1_state'] += item['v1_ok']; tally['v2_state'] += item['v2_ok']; tally['v2_marker'] += item['marker_ok']
        cap.release()
        res[cid] = {'expected': before, 'marker': marker, 'reads': rs}
        print(cid, before, '| v1', [r['v1'] for r in rs], '| v2', [r['v2'] for r in rs], '| marker', [r['v2_marker'] for r in rs], flush=True)
    by_src = {}
    for src in ('M', 'ADD'):
        ids = [c for c in res if c.startswith(src)]
        by_src[src] = {k: sum(r[k] for c in ids for r in res[c]['reads']) for k in ('v1_ok', 'v2_ok', 'marker_ok')}
        by_src[src]['frames'] = sum(len(res[c]['reads']) for c in ids)
    out = {'tally': tally, 'by_source': by_src, 'prompt_v2': PROMPT_V2, 'clips': res}
    (ROOT / 'results/reader_v2_check.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=list) + '\n')
    print(tally, by_src)


if __name__ == '__main__':
    main()
