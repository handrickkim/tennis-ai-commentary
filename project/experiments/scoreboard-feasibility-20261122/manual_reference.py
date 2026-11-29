"""46개 영상 점수판 수동 판독표(사람 판독 기준값) + 점수판 방식의 정답 일치 검증.

판독 출처: 점수판 확대 이미지(sheets/*.png)를 사람이 직접 읽은 값.
 - 기존 18개: 클립 안 + 원본 경기 영상(match-videos/*.mp4, 읽기 전용)의 포인트 종료 후 +1~+8초
 - 추가 28개: 클립 안(경기 구간 뒤의 클로즈업·리플레이 포함). 원본 경기 영상은 프로젝트에 없음
before = 포인트 시작 시 점수, after = 시작 점수와 처음으로 달라진 점수(없으면 None)
where  = after 가 보인 위치: in_window(경기 구간 안) / post_window(같은 클립의 구간 뒤) / source_after_clip(원본 영상의 클립 뒤)
marker = 포인트 시작 시 서브 표시가 있는 줄(1=위 줄, 2=아래 줄)
판정은 scoreboard.decide(기존 코드)로 하며, 화면 위치 대응에는 '정답' 서브 위치를 쓴다 → 점수판 방식 자체의 상한 확인용(배포용 아님).
출력: results/manual_reference.json
"""
from __future__ import annotations
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-varframes-scoreboard-20261122'))
import scoreboard as sb  # noqa: E402

DATASET = PROJECT / 'datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl'
W, P, S = 'in_window', 'post_window', 'source_after_clip'
REF = {
    # clip: (before, after, where, marker, note)
    'M01_P01': ((0, '40', 0, '40'), (0, '', 0, 'AD'), S, 1, ''),
    'M01_P02': ((0, '', 0, 'AD'), (0, '', 1, ''), W, 1, '클립 마지막 프레임에서 게임 갱신'),
    'M01_P03': ((0, '40', 1, '30'), (0, '40', 1, '40'), S, 2, ''),
    'M01_P04': ((0, '30', 2, '30'), (0, '40', 2, '40'), S, 1, '원본이 하이라이트 편집본: 종료 1초 뒤 이미 두 포인트 뒤 점수'),
    'M01_P05': ((0, '', 2, 'AD'), (0, '', 3, ''), S, 1, ''),
    'M02_P01': (None, (0, '30', 0, '0'), S, 1, '포인트 시작·종료 시 점수판에 점수 칸 없음(이름만) → 시작 점수 없음'),
    'M02_P02': ((1, '30', 0, '30'), (1, '30', 0, '40'), S, 2, ''),
    'M02_P03': ((1, '40', 0, '40'), (1, 'AD', 0, ''), S, 2, ''),
    'M02_P04': ((1, 'AD', 0, ''), (2, '', 0, ''), S, 2, ''),
    'M02_P05': ((2, '40', 0, '15'), (3, '', 0, ''), W, 1, ''),
    'M03_P01': ((0, '30', 0, '30'), (0, '30', 0, '40'), S, 1, ''),
    'M03_P02': ((0, '', 0, 'AD'), (0, '40', 0, '40'), S, 1, ''),
    'M03_P03': ((0, 'AD', 0, ''), (1, '', 0, ''), S, 1, ''),
    'M03_P04': ((2, '30', 2, '40'), (2, '40', 2, '40'), W, 1, ''),
    'M04_P01': ((0, '15', 1, '0'), (0, '15', 1, '15'), S, 1, ''),
    'M04_P02': ((0, '40', 1, '40'), (0, '', 1, 'AD'), W, 1, '클립 마지막 약 0.2초에만 흐리게 표시, 원본에서는 +1초에 선명'),
    'M04_P03': ((0, '', 1, 'AD'), (0, '', 2, ''), S, 1, ''),
    'M04_P04': ((0, '15', 2, '40'), (0, '', 3, ''), W, 2, ''),
    'ADD_01': ((3, '30', 2, '40'), None, None, 2, '클립이 경기 구간 끝에서 바로 끝남(종료 후 장면 없음)'),
    'ADD_02': ((3, '40', 3, '30'), (4, '', 3, ''), P, 1, ''),
    'ADD_03': ((1, '40', 0, '40'), (1, '', 0, 'AD'), P, 2, '251프레임은 갱신 애니메이션 중(위 칸 40 잔상), 274프레임의 확정 표시 사용'),
    'ADD_04': ((1, '', 0, 'AD'), (1, '', 1, ''), W, 2, ''),
    'ADD_05': ((3, '40', 3, '0'), (4, '', 3, ''), W, 1, ''),
    'ADD_06': ((4, 'AD', 4, ''), (5, '', 4, ''), P, 1, ''),
    'ADD_07': ((5, '30', 5, '30'), (5, '40', 5, '30'), P, 1, ''),
    'ADD_08': ((2, '30', 1, '40'), (2, '', 2, ''), P, 2, '갱신 애니메이션 중 프레임(게임 수만 먼저 바뀜) 이후 값'),
    'ADD_09': ((2, '30', 2, '30'), (2, '30', 2, '40'), P, 1, '클립 마지막 프레임 근처에서 갱신'),
    'ADD_10': ((2, '40', 2, '40'), (2, 'AD', 2, ''), W, 1, ''),
    'ADD_11': ((3, '15', 2, '40'), None, None, 2, '클립 끝(종료 후 1.2초)까지 갱신 없음'),
    'ADD_12': (None, None, None, None, '점수판이 화면에 없음'),
    'ADD_13': ((1, 'AD', 1, ''), (2, '', 1, ''), W, 1, ''),
    'ADD_14': ((2, '0', 1, '30'), (2, '0', 1, '40'), P, 2, ''),
    'ADD_15': ((2, '', 2, 'AD'), (2, '40', 2, '40'), P, 1, ''),
    'ADD_16': ((2, 'AD', 2, ''), (3, '', 2, ''), W, 1, ''),
    'ADD_17': ((4, '0', 3, '15'), (4, '0', 3, '30'), P, 2, ''),
    'ADD_18': ((4, '15', 4, '0'), (4, '30', 4, '0'), P, 1, ''),
    'ADD_19': ((1, '15', 1, '30'), (1, '30', 1, '30'), W, 1, ''),
    'ADD_20': ((1, '40', 1, '40'), (1, 'AD', 1, ''), P, 1, ''),
    'ADD_21': ((3, '15', 0, '0'), (3, '30', 0, '0'), P, 1, ''),
    'ADD_22': ((3, '30', 0, '0'), (3, '40', 0, '0'), P, 1, ''),
    'ADD_23': ((1, '40', 0, '15'), (2, '', 0, ''), P, 1, ''),
    'ADD_24': ((2, '', 0, ''), (2, '15', 0, '0'), P, 2, ''),
    'ADD_25': (None, None, None, None, '점수판이 화면에 없음'),
    'ADD_26': ((0, '40', 0, '30'), None, None, 2, '갱신 전에 점수판이 사라지고 클립 종료(다른 방송 양식)'),
    'ADD_27': ((5, '40', 3, '30'), None, None, 2, '갱신 전에 점수판이 사라지고 클립 종료(다른 방송 양식)'),
    'ADD_28': ((0, '15', 0, '30'), (0, '30', 0, '30'), P, 2, ''),
}


def main():
    gold = {r['clip_id']: r for r in map(json.loads, DATASET.read_text().splitlines())}
    assert sorted(REF) == sorted(gold), 'REF 가 46개를 덮지 않음'
    out = {}
    for cid, (before, after, where, marker, note) in REF.items():
        if before is None:
            status = 'unreadable'; dec = {'status': 'unreadable', 'winner_row': None}
        elif after is None:
            status = 'not_updated'; dec = {'status': 'not_updated', 'winner_row': None}
        else:
            dec = sb.decide(before, after); status = dec['status']
        side, st = sb.winner_side(dec, marker, gold[cid]['server_position'])
        out[cid] = {'source': gold[cid]['data_source'], 'before': before, 'after': after, 'where': where, 'marker': marker,
                    'status': status, 'winner_side_with_gold_server': side,
                    'matches_gold_winner': (side == gold[cid]['point_winner']) if side else None, 'note': note}
    groups = {'all_46': list(out), 'original_18': [c for c in out if c.startswith('M')], 'additional_28': [c for c in out if c.startswith('ADD')]}
    summary = {}
    for g, ids in groups.items():
        summary[g] = {'status': dict(Counter(out[c]['status'] for c in ids)),
                      'decided_where': dict(Counter(out[c]['where'] for c in ids if out[c]['status'] == 'decided')),
                      'decided_and_matches_gold': sum(out[c]['matches_gold_winner'] is True for c in ids),
                      'decided_but_mismatch': [c for c in ids if out[c]['matches_gold_winner'] is False]}
    # 기존 클립만(원본 영상 미사용)으로 가능한 수
    summary['original_18']['decided_within_clip_only'] = sum(out[c]['status'] == 'decided' and out[c]['where'] == W for c in groups['original_18'])
    res = {'method': __doc__, 'summary': summary, 'clips': out}
    (ROOT / 'results/manual_reference.json').write_text(json.dumps(res, ensure_ascii=False, indent=1, default=list) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
