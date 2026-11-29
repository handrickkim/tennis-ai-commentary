"""독립 인간 평가용 평가 세트 생성·고정(CPU). 한 번만 실행 → manifest.json + FROZEN.json 이 있으면 다시 만들지 않는다(덮어쓰기 거부).

데이터 선택 근거
  - 검증 340: v3/v3.1 개발에 사용 → 제외.  공식 테스트(test.jsonl 400 → 380)·AF 122: 사용 금지 → 제외.
  - 남는 것은 TennisVL 학습 분할(train.jsonl 3,113, 165경기, 검증·테스트와 경기 중복 0). 해설 생성기(v2·v3·v3.1)는 학습 분할을 보지 않고 설계됨.
  - 단, 학습 분할은 r1(및 S2) VLM 학습에 쓰였다 → **이 평가는 VLM 일반화 성능 평가가 아니다.** VLM 예측을 쓰지 않고
    TennisVL 정답 5필드를 입력으로 해 해설 '표현'(자연스러움·중계 적합성)과 '문장이 입력·영상 사실을 정확히 전달하는가'를 본다.
  - 학습 분할의 영어 해설(commentary_en)은 이전 분석에서 단어 집계에만 읽었고 생성기 설계에는 쓰지 않았다.
표본: 상황(1 / 2(서브 종료) / 2(랠리 종료) / 3–4 / 5–8 / 9–11 / 12+) × 득점 쪽(서버/리시버) 층화, 층당 최대 9개, 경기당 최대 2개, 고정 시드.
입력 구성: 데모·이전 비교와 동일(make_input, 포/백은 불확실 표시 → 억제). 이름 = 메타데이터 server_name/returner_name 의 성(영문).
비교: v2(bridge_v2, '이름 선수' 표기 그대로) vs v3.1(bridge_v3_1, 호칭 없음). 각 항목은 단독 포인트(직전 문형 없음).
평가자별 순서·A/B 배치: 평가자 ID(R1–R6)마다 고정 시드로 미리 생성해 manifest 에 저장(평가 중 변경 없음)."""
import hashlib, json, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; EXP = ROOT.parent
sys.path.insert(0, str(ROOT)); import bridge_v3_1 as M31  # noqa: E402
V2, BR = M31.V2, M31.BR
DATA = EXP / 'tennisvl-qlora-20261128/data'; SEED = 20261128; PER_STRATUM = 9; PER_MATCH = 2; RATERS = [f'R{i}' for i in range(1, 7)]
MAN, FROZEN = HERE / 'manifest.json', HERE / 'FROZEN.json'
if MAN.exists() or FROZEN.exists(): sys.exit('이미 고정된 평가 세트가 있음 — 다시 만들지 않음(사전 고정 원칙).')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in open(p)]
train, val, test = rd(DATA / 'train.jsonl'), rd(DATA / 'val.jsonl'), rd(DATA / 'test.jsonl')
frame_man = json.loads((DATA / 'frame_manifest.json').read_text())['clips']
vm, tm = {r['match_id'] for r in val}, {r['match_id'] for r in test}
OTHER = M31.OTHER


def surname(full):
    p = full.split(); return ' '.join(p[-2:]) if len(p) > 2 and p[-2].lower() in ('de', 'van', 'von', 'del', 'da', 'di', 'le') else p[-1]


def make_input(t, players):
    inp = {'server': t['server'], 'point_winner': t['point_winner'], 'rally_count': t['shot_count'], 'last_shot': t['last_shot'], 'serve_or_rally': t['end_phase'], 'players': players}
    if t['last_shot'] in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']
    return inp


strata = defaultdict(list)
for r in train:
    if not (DATA / 'clips' / f"{r['clip_id']}.mp4").exists(): continue
    t = r['target']; players = {t['server']: surname(r['server_name']), OTHER[t['server']]: surname(r['returner_name'])}
    c, _ = BR.validate(make_input(t, players))
    if 'server' not in c or 'point_winner' not in c: continue
    sit = V2.situation(c); side = 'srv' if c['point_winner'] == c['server'] else 'ret'
    strata[(sit, side)].append((r, players))
rng = random.Random(SEED); per_match = Counter(); items = []
for key in sorted(strata):
    pool = sorted(strata[key], key=lambda x: x[0]['clip_id']); rng.shuffle(pool); k = 0
    for r, players in pool:
        if k >= PER_STRATUM: break
        if per_match[r['match_id']] >= PER_MATCH: continue
        per_match[r['match_id']] += 1; k += 1; items.append((key, r, players))
eval_items = []
for i, (key, r, players) in enumerate(items, 1):
    inp = make_input(r['target'], players)
    v2_players = {p: f'{n} 선수' for p, n in players.items()}   # v2 는 원래 '이름 선수' 표기로 동작
    b2 = V2.bridge_v2({**inp, 'players': v2_players}, seed_key=r['clip_id']); b31 = M31.bridge_v3_1(inp, seed_key=r['clip_id'])
    assert b2['route'] == 'rule_5field_v2' and b31['route'] == 'rule_5field_v3' and b31['check']['verdict'] == 'pass' and 'replaced_after' not in b31['check']
    eval_items.append({'item_id': f'E{i:03d}', 'clip_id': r['clip_id'], 'match_id': r['match_id'], 'stratum': f'{key[0]}/{key[1]}',
                       'input_label': r['target'], 'players': players, 'texts': {'v2': b2['text'], 'v3_1': b31['text']},
                       'v3_1_template': b31['template'], 'v2_template': b2['template'],
                       'in_r1_training': r['clip_id'] in frame_man})
# 평가자별 순서·A/B (사전 생성)
assign = {}
for rid in RATERS:
    rr = random.Random(f'{SEED}|{rid}'); order = [e['item_id'] for e in eval_items]; rr.shuffle(order)
    assign[rid] = {'order': order, 'A_is': {e['item_id']: ('v2' if rr.random() < 0.5 else 'v3_1') for e in eval_items}}
overlap = {'items': len(eval_items), 'matches': len({e['match_id'] for e in eval_items}),
           'clip_in_train_split': len(eval_items), 'clip_in_r1_training_frame_manifest': sum(e['in_r1_training'] for e in eval_items),
           'match_overlap_with_val(dev)': len({e['match_id'] for e in eval_items} & vm), 'match_overlap_with_test(금지)': len({e['match_id'] for e in eval_items} & tm),
           'clip_overlap_with_val_or_test': len({e['clip_id'] for e in eval_items} & {r['clip_id'] for r in val + test}),
           'statement': 'r1 학습 데이터와 클립 단위로 중복(학습 분할) → VLM 일반화 성능 평가가 아님. 입력은 정답 라벨이며 VLM 은 쓰지 않음.'}
manifest = {'created_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'seed': SEED, 'design': 'FOLLOWUP_HUMAN_EVAL_DESIGN_v3_1.md',
            'source': 'TennisVL train.jsonl (gold 5필드 입력)', 'strata_counts': dict(Counter(e['stratum'] for e in eval_items)),
            'generators': {'v2': {'file': 'tennisvl-commentary-bridge-v2-20261128/bridge_v2.py', 'sha256': sha(EXP / 'tennisvl-commentary-bridge-v2-20261128/bridge_v2.py')},
                           'v3_core': {'file': 'tennisvl-commentary-bridge-v3-20261128/bridge_v3.py', 'sha256': sha(EXP / 'tennisvl-commentary-bridge-v3-20261128/bridge_v3.py')},
                           'v3_1': {'file': 'tennisvl-commentary-bridge-v3_1-20261128/bridge_v3_1.py', 'sha256': sha(ROOT / 'bridge_v3_1.py')},
                           'v1_base': {'file': 'commentary-bridge-tvl-20261128/bridge.py', 'sha256': sha(EXP / 'commentary-bridge-tvl-20261128/bridge.py')}},
            'comparison': {'A/B': 'v2 vs v3_1, 같은 입력', 'v2_names': '"성 선수"', 'v3_1_names': '"성"(호칭 없음)', 'context': '단독 포인트(직전 문형 회피 미평가)'},
            'overlap_check': overlap, 'raters': RATERS, 'assignment': assign, 'items': eval_items}
if '--dry' in sys.argv:
    print(json.dumps({'DRY': True, 'n': len(eval_items), 'strata': manifest['strata_counts'], 'overlap': overlap}, ensure_ascii=False, indent=1))
    for e in eval_items[:200:12]: print(e['item_id'], e['stratum'], '|', e['texts']['v2'], '|', e['texts']['v3_1'])
    sys.exit(0)
MAN.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
FROZEN.write_text(json.dumps({'manifest_sha256': sha(MAN), 'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                              'rule': '평가 시작 후 manifest·문장·A/B 배치·순서를 바꾸지 않는다. 서버는 해시 불일치 시 시작을 거부한다.'}, ensure_ascii=False, indent=1))
print(json.dumps({'n': len(eval_items), 'strata': manifest['strata_counts'], 'overlap': overlap}, ensure_ascii=False, indent=1))
