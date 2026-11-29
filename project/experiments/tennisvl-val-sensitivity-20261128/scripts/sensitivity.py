"""저장 예측만으로 원본 라벨 vs 7건 보정 가정 라벨 득점자 지표 비교(CPU). 모든 시스템에 같은 가정 라벨 적용.
사용: python sensitivity.py name=path.jsonl [name=path.jsonl ...]   (Oracle 등 부분집합 파일은 해당 부분집합 안에서만 비교)
출력: results/sensitivity_<날짜시각>.json"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
A = {i['clip_id']: i['assumed_point_winner'] for i in json.loads((ROOT / 'assumed_labels_7.json').read_text())['items']}
def metrics(R, assumed):
    g_side = [A.get(r['id'], r['gold']['point_winner']) if assumed else r['gold']['point_winner'] for r in R]
    role = lambda r, w: None if w not in ('위쪽', '아래쪽') else ('server' if w == r['gold']['server'] else 'returner')
    g = [role(r, w) for r, w in zip(R, g_side)]; p = [role(r, r['pred'].get('point_winner')) for r in R]; out = {'n': len(R), 'acc': round(sum(a == b for a, b in zip(g, p)) / len(R), 4)}; f1 = []
    for l in ('server', 'returner'):
        tp = sum(a == l and b == l for a, b in zip(g, p)); fp = sum(a != l and b == l for a, b in zip(g, p)); fn = sum(a == l and b != l for a, b in zip(g, p))
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
        out[f'{l}_P'] = round(pr, 4); out[f'{l}_R'] = round(rc, 4); out[f'{l}_F1'] = round(f1[-1], 4)
    out['macro_f1'] = round(sum(f1) / 2, 4); out['pred_server_rate'] = round(sum(x == 'server' for x in p) / len(R), 4); out['assumed_cases_in_set'] = sum(r['id'] in A for r in R)
    return out
res = {'note': '기본 결과 = 원본 라벨. 보정 가정 = 사람 검수 7건 득점자만 바꾼 가상 라벨(민감도 분석, 공식 성능 아님).'}
for arg in sys.argv[1:]:
    name, path = arg.split('=', 1); R = [json.loads(l) for l in open(path)]
    res[name] = {'file': path, '원본 라벨(기본)': metrics(R, False), '7건 보정 가정(민감도)': metrics(R, True)}
(ROOT / 'results').mkdir(exist_ok=True)
p = ROOT / f"results/sensitivity_{time.strftime('%Y%m%d-%H%M%S')}.json"; p.write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1)); print(p)
