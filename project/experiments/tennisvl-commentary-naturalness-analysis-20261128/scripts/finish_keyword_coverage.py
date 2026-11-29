"""학습 분할(train.jsonl)의 TennisVL 영어 해설(commentary_en)에 종료 원인 단어가 얼마나 들어 있는지 — 정규식 단순 집계(정밀도 미검증, 후보 출처 탐색용).
검증 340·공식 테스트는 읽지 않음. 출력: ../results/finish_keyword_coverage_train.json"""
import json, re
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; EXP = HERE.parent.parent
T = [json.loads(l) for l in open(EXP / 'tennisvl-qlora-20261128/data/train.jsonl')]
P = {'더블폴트': r'double[- ]fault', '에이스': r'\bace\b|aces\b', '네트': r'\bnet\b|net[- ]cord|tape', '아웃(long/wide/out)': r'\blong\b|\bwide\b|\bout\b',
     '위너': r'\bwinner\b', '에러/실수': r'\berror\b|mistake|misses|miss\b', '네트코드/렛': r'net[- ]cord|clips the tape|\blet\b'}
c = Counter(); anyc = 0
for t in T:
    e = (t.get('commentary_en') or '').lower(); hit = [k for k, p in P.items() if re.search(p, e)]
    c.update(hit); anyc += bool(hit)
res = {'split': 'train', 'n': len(T), 'keyword_hits': dict(c), 'any_keyword': anyc, 'any_rate': round(anyc / len(T), 3),
       'caveat': '단어 일치일 뿐 종료 원인 라벨이 아님("out of", "long rally" 등 오검출 포함). 정밀도는 사람 확인 전까지 알 수 없음.'}
(HERE.parent / 'results/finish_keyword_coverage_train.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(res)
