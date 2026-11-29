"""demo_tvl_data.json 생성(CPU, 저장 결과만 읽음 — 모델 추론 없음).
데이터셋:
  (1) TennisVL 검증 340(val): Qwen QLoRA 저장 예측(기본 r1/epoch2) → 5필드 해설 연결기. 이 클립들에는 점수판 OCR 을 실행하지 않았음(표시: 미실행).
  (2) 그랜드슬램 OCR 개발 22쌍(실험적): RapidOCR v4(cell, 고정) 저장 판독. 이 클립들은 Qwen 미실행이고 서브 선수 위치 정보가 없어 해설 연결기는 보류(hold).
사용하지 않음: TennisVL 공식 테스트 380, AF 122, 독립 38쌍. 정답은 '표시용 채점'에만 쓰고 연결기 입력에는 넣지 않는다.
사용: python build_demo_tvl.py [--qwen r1/epoch2]"""
from __future__ import annotations
import argparse, ast, csv, hashlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; PROJ = HERE.parent; EXP = PROJ / 'experiments'
QL = EXP / 'tennisvl-qlora-20261128'; GS3 = EXP / 'scoreboard-ocr-gs-20261128'; GS4 = EXP / 'scoreboard-ocr-gs-v4-20261128'
sys.path.insert(0, str(EXP / 'commentary-bridge-tvl-20261128'))
import bridge as BR  # noqa: E402

OTHER = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
UNCERTAIN_FH_BH = True   # --trust-fh-bh 로 끔


def key(s):
    k = re.sub(r'[^A-Za-z0-9_\-]', '_', s)
    return k if len(k) <= 120 else k[:100] + '_' + hashlib.sha1(s.encode()).hexdigest()[:10]


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def val_items(system):
    pred_f = QL / f"results/eval/tvl_val__{system.replace('/', '-')}.jsonl"
    rows = {json.loads(l)['clip_id']: json.loads(l) for l in open(QL / 'data/val.jsonl')}
    items, videos = [], {}
    for l in open(pred_f):
        r = json.loads(l); meta = rows[r['id']]; p = r.get('pred') or {}
        # 위치→이름: 예측된 서버 위치에 서버 이름을 붙이는 대신, 이름은 표시하지 않고 위치만 사용(정답 서버 위치를 입력에 쓰지 않기 위해)
        inp = {'server': p.get('server'), 'point_winner': p.get('point_winner'), 'rally_count': p.get('shot_count'),
               'last_shot': p.get('last_shot'), 'serve_or_rally': p.get('end_phase'), 'players': {}}
        if UNCERTAIN_FH_BH and p.get('last_shot') in ('포핸드', '백핸드'): inp['uncertain'] = ['last_shot']   # 검증 340: r1/epoch2 백핸드 예측 0회 → 포/백 구분 신뢰 낮음
        b = BR.bridge(inp); b['input'] = inp
        g = r['gold']; ok = (p.get('point_winner') == g['point_winner']) if p.get('point_winner') in OTHER else None
        vid = QL / 'data/clips' / f"{r['id']}.mp4"; vk = key(r['id'])
        if vid.exists(): videos[vk] = str(vid)
        items.append({'id': key(r['id']), 'dataset': 'TennisVL 검증(val)', 'dataset_note': f"{meta['match_id']} — Qwen3-VL-4B QLoRA {system} 저장 예측(검증 340, 모델 선택에 쓴 세트)",
                      'video': vk if vid.exists() else None, 'start': None, 'end': None,
                      'ocr': {'winner': None, 'method': '이 클립에는 점수판 OCR 미실행', 'before': None, 'after': None, 'reason': '-'}, 'ocr_status': '미실행',
                      'qwen': {'model': f'TennisVL QLoRA {system} (저장)', 'point_winner': p.get('point_winner'), 'fields': p, 'parsed': r.get('parsed')},
                      'final_winner': p.get('point_winner') if p.get('point_winner') in OTHER else 'unknown',
                      'final_winner_source': 'Qwen' if p.get('point_winner') in OTHER else 'unknown', 'final_correct': ok,
                      'gold_display': g, 'route': b['route'], 'bridge': b,
                      'commentary': b.get('text') or b.get('fallback_text') or '', 'commentary_source': '5필드 연결기 규칙 문장(저장 시점 CPU 실행)'})
    return items, videos, pred_f


def gs_items():
    cell = GS4 / 'results/dev_cell.csv'; pairs = json.load(open(GS3 / 'sample_pairs.json'))
    R = list(csv.DictReader(open(cell, encoding='utf-8-sig'))); items, videos = [], {}
    for p, r in zip(pairs, R):
        assert p['match_id'] == r['match_id'] and str(p['k']) == r['k']
        w = r['pred_winner']; vid = GS3 / 'clips' / Path(p['clip_k']).name; vk = key(Path(p['clip_k']).stem)
        if vid.exists(): videos[vk] = str(vid)
        inp = {'server': None, 'point_winner': None, 'players': {}}; b = BR.bridge(inp); b['input'] = inp
        items.append({'id': key(f"GS_{r['match_id']}_{r['k']}"), 'dataset': '그랜드슬램 OCR 개발 22쌍(실험적)',
                      'dataset_note': f"{r['match_id']} 포인트 {r['k']} — RapidOCR v4(cell, 고정) 개발 세트 저장 결과. 독립 평가 전이므로 검증된 기능이 아님",
                      'video': vk if vid.exists() else None, 'start': None, 'end': None,
                      'ocr': {'winner': w, 'method': 'RapidOCR v4 cell + 점수 전이 규칙(듀스·AD·게임·타이브레이크)', 'before': r['state_before'] or None,
                              'after': r['state_after'] or None, 'reason': r['reason']}, 'ocr_status': '판별' if w != 'unknown' else 'unknown',
                      'qwen': {'model': '이 클립에는 Qwen 미실행', 'point_winner': None, 'fields': {}},
                      'final_winner': w, 'final_winner_source': 'OCR' if w != 'unknown' else 'unknown',
                      'final_correct': None if w == 'unknown' else r['correct'] == '1', 'route': b['route'], 'bridge': b,
                      'commentary': b['text'], 'commentary_source': '서버 위치 정보 없음 → 연결기 보류'})
    return items, videos, cell


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--qwen', default='r1/epoch2'); ap.add_argument('--trust-fh-bh', action='store_true'); a = ap.parse_args()
    global UNCERTAIN_FH_BH; UNCERTAIN_FH_BH = not a.trust_fh_bh
    v, vv, pf = val_items(a.qwen); g, gv, cf = gs_items()
    data = {'note': f'저장 결과 데모 — Qwen: {a.qwen}(검증 340; 포핸드/백핸드 구분 {"사용" if a.trust_fh_bh else "불확실 처리"}), OCR: 그랜드슬램 v4 개발 22쌍(실험적). 공식 테스트·AF 미포함. 정답 표시는 채점용이며 입력에 쓰지 않음.',
            'sources': {str(pf.relative_to(PROJ)): sha(pf), str(cf.relative_to(PROJ)): sha(cf)},
            'items': v + g, 'videos': {**vv, **gv}}
    (HERE / 'demo_tvl_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=0, default=str))
    from collections import Counter
    print(len(data['items']), 'items', len(data['videos']), 'videos', Counter(x['route'] for x in data['items']), Counter(x['final_winner_source'] for x in data['items']))


if __name__ == '__main__':
    main()
