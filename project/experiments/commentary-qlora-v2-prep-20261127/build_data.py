"""해설 QLoRA v2 학습 데이터 준비(학습 실행 없음). 기존 라벨·체크포인트·AF 파일은 읽기만(AF 는 읽지도 않음).

입력(모델이 보는 것) = {"server": 서브 선수 이름, "point_winner": 득점 선수 이름, "finish_type": 종료 방식}
  - 실제 시스템에서 제공되는 정보만: v3 예측 + E1 이름 매핑(판단불가면 '위쪽 선수'/'아래쪽 선수')
  - 타구 순서·타구 수·위치는 넣지 않는다
출력 = 1~2문장 한국어 해설. 지금 만드는 정답은 모두 '합성 초안'(phrase_bank.py, 사람 검수 전) — review_status='synthetic_unreviewed'

분할(경기·세트 단위, 실행 전 고정)
  train : 기존 18(M01–M04) + 추가 26(세션 A–E) + ZA 1세트 30 = 74 실제 포인트
  test  : ZA 2세트 50 — 정답 해설 없음(참조 없는 평가). 두 종류 입력:
          (1) test_gold_events  : 정답 이벤트 + 정답 이름(E1 육안 표시등 + 라벨 서브 위치) → 해설 생성기 평가
          (2) test_pipeline_v3  : v3 ZA fold 저장 예측 + E1 예측 매핑 → 전체 파이프라인 평가
  AF 122 는 어디에도 쓰지 않는다
증강: 실제 포인트마다 4개 — 학습용 이름 쌍 3개(test 이름 즈베레프·알카라스 및 AF 선수 이름 제외) + 위치 표현 1개('위쪽 선수'/'아래쪽 선수', 라벨 위치)
      모든 증강은 원본과 같은 split(group_id = 원본 clip_id). 문장 변형은 원본·사본마다 다르게(결정적 해시)
"""
from __future__ import annotations
import hashlib, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(HERE))
import phrase_bank as PB  # noqa: E402

VIEW = EXP / 'mm-retrain-prep-20261124/data/mm_events_v3_view.jsonl'
E1 = EXP / 'serve-name-20261127'
V3 = EXP / 'mm-retrain-prep-20261124/runs/variable16/folds/zverev_alcaraz_match_01/predictions.jsonl'
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
TRAIN_NAMES = ['메드베데프', '치치파스', '루드', '디미나우르', '셸턴', '룬', '정현', '오제알리아심', '키르기오스', '루블료프',
               '드레이퍼', '티아포', '하차노프', '무세티', '후르카치', '코르다', '드미트로프', '몽필스', '권순우', '베레티니']
TEST_NAMES = ['즈베레프', '알카라스']
EXCLUDED_NAMES = ['프리츠']   # AF 상대 선수 — 학습 이름에서 제외
INSTRUCTION = ('주어진 정보만 근거로 한국어 테니스 중계 해설을 1~2문장으로 작성하세요. 서브 선수, 득점 선수, 종료 방식을 정확히 쓰고 '
               '득점 선수를 바꾸지 마세요. 입력에 없는 타구 종류(포핸드·백핸드 등), 타구 수, 랠리 길이, 점수, 선수 정보는 쓰지 마세요. 해설 문장만 출력하세요.')


def h(s): return int(hashlib.sha256(s.encode()).hexdigest(), 16)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path, rows): path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def inp(server, winner, finish): return {'server': server, 'point_winner': winner, 'finish_type': finish}


def main():
    out = HERE / 'data'
    if out.exists(): raise FileExistsError(out)
    out.mkdir()
    V = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    train_pts = [v for v in V if v['session_id'] != 'zverev_alcaraz_match_01' or v['set_id'] == 'set_01']
    test_pts = [v for v in V if v['session_id'] == 'zverev_alcaraz_match_01' and v['set_id'] == 'set_02']
    assert len(train_pts) == 74 and len(test_pts) == 50
    train = []
    for v in train_pts:
        fin, ws = v['finish_type'], v['point_winner'] == v['server_position']
        base = h(v['clip_id'])
        for j in range(4):
            if j < 3:
                k = (base + 7 * j) % len(TRAIN_NAMES); a, b = TRAIN_NAMES[k], TRAIN_NAMES[(k + 1 + j) % len(TRAIN_NAMES)]
                srv, rcv, kind = a, b, 'name_pair'
            else:
                srv, rcv, kind = f"{v['server_position']} 선수", f"{OPP[v['server_position']]} 선수", 'position_label'
            win = srv if ws else rcv
            variant = (base + 3 * j) % len(PB.BANK[(fin, ws)])
            train.append({'example_id': f"{v['clip_id']}#{j}", 'group_id': v['clip_id'], 'split': 'train', 'session_id': v['session_id'], 'set_id': v.get('set_id'),
                          'augmentation': None if j == 0 else kind, 'name_kind': kind, 'input': inp(srv, win, fin),
                          'target': PB.render(fin, ws, variant, srv, win), 'bank_key': [fin, ws], 'bank_variant': variant,
                          'review_status': 'synthetic_unreviewed', 'label_source': 'mm_events_v3_view(사람 라벨)'})
    write(out / 'train.jsonl', train)
    # test (1) 정답 이벤트 + 정답 이름
    truth = json.loads((E1 / 'results/e1_truth_visual.json').read_text())['serve_row']
    rn = {k: v.split('.')[-1] for k, v in json.loads((E1 / 'config/za_match.json').read_text())['row_names'].items()}
    gold = []
    for v in test_pts:
        srv = rn[str(truth[v['clip_id']])]; rcv = rn['2' if truth[v['clip_id']] == 1 else '1']
        gold.append({'example_id': v['clip_id'], 'group_id': v['clip_id'], 'split': 'test_gold_events', 'input': inp(srv, srv if v['point_winner'] == v['server_position'] else rcv, v['finish_type'])})
    write(out / 'test_gold_events.jsonl', gold)
    # test (2) v3 예측 + E1 예측 매핑(판단불가 → 위치 표현)
    v3 = {}
    for l in V3.read_text().splitlines():
        x = json.loads(l)
        if x['system'] == 'lora': v3[x['clip_id']] = x['pred']
    e1 = {p['point_id']: p for p in json.loads((E1 / 'results/e1_za_predictions.json').read_text())['points']}
    pipe = []
    for v in test_pts:
        p = v3[v['clip_id']]; mp = e1[v['clip_id']]['mapping'] or {s: f'{s} 선수' for s in OPP}
        mp = {k: x.split('.')[-1] for k, x in mp.items()}
        pipe.append({'example_id': v['clip_id'], 'group_id': v['clip_id'], 'split': 'test_pipeline_v3', 'input': inp(mp[p['server']], mp[p['point_winner']], p['finish_type']),
                     'e1_undecided': e1[v['clip_id']]['undecided_reasons'], 'consistent_combo': PB.consistent(p['finish_type'], p['point_winner'] == p['server'])})
    write(out / 'test_pipeline_v3.jsonl', pipe)
    # B few-shot 예시: train 에서 고정 2개(서브 종료 1 + 랠리 종료 1, 이름 쌍, 결정적)
    cand = sorted([t for t in train if t['name_kind'] == 'name_pair'], key=lambda t: h('fewshot' + t['example_id']))
    fs = [next(t for t in cand if t['input']['finish_type'] in ('서브 에이스', '서비스 위너')), next(t for t in cand if t['input']['finish_type'] in ('아웃', '네트 실수'))]
    write(out / 'fewshot.jsonl', fs)
    meta = {'instruction': INSTRUCTION, 'sources_sha256': {'view': sha(VIEW), 'v3_predictions': sha(V3), 'e1_predictions': sha(E1 / 'results/e1_za_predictions.json'),
            'e1_truth': sha(E1 / 'results/e1_truth_visual.json'), 'phrase_bank.py': sha(HERE / 'phrase_bank.py'), 'build_data.py': sha(__file__)},
            'counts': {'train_real': len(train_pts), 'train_examples': len(train), 'test_gold_events': len(gold), 'test_pipeline_v3': len(pipe)},
            'train_names': TRAIN_NAMES, 'test_names': TEST_NAMES, 'excluded_names': EXCLUDED_NAMES,
            'files_sha256': {f.name: sha(f) for f in sorted(out.glob('*.jsonl'))}}
    (out / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(meta['counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()
