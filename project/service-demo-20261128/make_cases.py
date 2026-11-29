"""발표 시연용 사례 선정(정답을 보고 고른 '시연용 선정 사례' — 전체 성능을 대표하지 않음). 규칙별 ID 순 첫 포인트."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
P = json.loads((HERE / 'demo_data.json').read_text())['points']
allok = lambda p: all(p['event_correct'].values())
first = lambda f: next((p['id'] for p in sorted(P, key=lambda x: x['id']) if f(p)), None)
cases = {
 'note': '정답을 기준으로 고른 시연용 사례입니다. 전체 성능을 대표하지 않습니다.',
 'success_all_correct': {'id': first(lambda p: p['dataset'] == 'AF' and allok(p) and p['names_correct'] is True and p['D_source'] == 'C_qlora'),
                         'rule': 'AF 중 영상 3항목 정답 + 이름 정답(육안 30 표본) + QLoRA 해설 유지'},
 'qlora_more_natural_than_base': {'id': first(lambda p: p['dataset'] == 'ZA' and allok(p) and p['claude_judgment'].get('C', {}).get('fact_ok') == 1
                                              and p['claude_judgment']['C']['naturalness'] > p['claude_judgment']['B']['naturalness']),
                                  'rule': 'ZA 2세트 중 영상 3항목 정답, QLoRA 사실 일치 + 자연스러움(Claude 잠정)이 Base 보다 높음'},
 'video_finish_error': {'id': first(lambda p: p['dataset'] == 'AF' and p['gold_events']['finish_type'] == '아웃' and p['v3_events'].get('finish_type') == '서비스 위너' and p['names_correct'] is True),
                        'rule': 'AF 중 정답 아웃을 서비스 위너로 예측(이름은 정답) — 영상 이벤트 모델의 대표 오류 유형'},
 'checker_caught_name': {'id': first(lambda p: p['D_source'] == 'A_fallback' and any('이름' in e for e in (p['D_check'] or {}).get('errors', []))),
                         'rule': '사실 점검기가 이름 훼손을 잡아 규칙 해설로 대체'},
 'checker_caught_finish': {'id': first(lambda p: p['D_source'] == 'A_fallback' and any(e.startswith('F') for e in (p['D_check'] or {}).get('errors', []))),
                           'rule': '사실 점검기가 종료 방식 누락을 잡아 규칙 해설로 대체'},
}
(HERE / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=1) + '\n')
for k, v in cases.items():
    if k == 'note': continue
    p = next(x for x in P if x['id'] == v['id']); print('==', k, v['id'])
    print('  v3', p['v3_events'], '| gold', p['gold_events'], '| names', p['name_mapping'], 'names_ok', p['names_correct'])
    print('  B:', p['commentary']['B']); print('  C:', p['commentary']['C']); print('  D:', p['commentary']['D'], p['D_source'], (p['D_check'] or {}).get('errors'))
