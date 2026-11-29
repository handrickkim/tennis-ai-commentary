"""검증 340 '보정 가정 라벨' 7건 별도 보존(원본 val.jsonl·평가 결과는 수정하지 않음). #8 _58464 는 판단 보류 → 보정하지 않음.
출처: ../tennisvl-label-review7-20261128/analysis/case_classification.csv 중 '라벨 오류 가능성 높음'(사람 블라인드=점수 변화=r1=해설 ≠ 기존 라벨).
출력: assumed_labels_7.json"""
import csv, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; R1 = EXP / 'tennisvl-qlora-20261128'; RV = EXP / 'tennisvl-label-review7-20261128'
out = ROOT / 'assumed_labels_7.json'
if out.exists(): raise FileExistsError('고정됨')
val = {json.loads(l)['clip_id']: json.loads(l) for l in open(R1 / 'data/val.jsonl')}
rows = list(csv.DictReader(open(RV / 'analysis/case_classification.csv', encoding='utf-8-sig')))
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}; RO = {'서버': 'server', '리시버': 'returner'}
items = []
for r in rows:
    if r['classification'] != '라벨 오류 가능성 높음': continue
    t = val[r['clip_id']]['target']; role = RO[r['human_blind']]
    items.append({'clip_id': r['clip_id'], 'review_no': int(r['no']), 'original_point_winner': t['point_winner'], 'assumed_point_winner': t['server'] if role == 'server' else OPP[t['server']],
                  'assumed_role': role, 'other_fields': '변경 없음(득점자만 가정 보정)', 'evidence': '사람 블라인드·점수 변화·r1·영어 해설 일치, 기존 라벨만 다름; AD→듀스 모순 패턴'})
assert len(items) == 7 and all(i['original_point_winner'] != i['assumed_point_winner'] for i in items)
assert not any(i['clip_id'].endswith('_58464_58552') for i in items)
out.write_text(json.dumps({'note': '민감도 분석용 가정 라벨. 원본 정답이 아니며 공식 성능·실제 모델 개선으로 표현하지 않는다. #8 _58464 는 판단 보류로 미보정.',
                           'source_sha256': {'val.jsonl': hashlib.sha256((R1 / 'data/val.jsonl').read_bytes()).hexdigest(),
                                             'case_classification.csv': hashlib.sha256((RV / 'analysis/case_classification.csv').read_bytes()).hexdigest()},
                           'items': items}, ensure_ascii=False, indent=1))
print(len(items), [(i['review_no'], i['original_point_winner'], '→', i['assumed_point_winner']) for i in items])
