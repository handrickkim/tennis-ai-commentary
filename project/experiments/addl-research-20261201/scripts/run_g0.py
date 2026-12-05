"""G0 GPU 실행기(별도 승인 후에만). evaluate.py(수정 없음)를 ROOT=g0/<cond> 로 호출. usage: run_g0.py normal|black|swap"""
import json, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]; R1 = A.parent / 'tennisvl-qlora-20261128'
sys.dont_write_bytecode = True; sys.path.insert(0, str(R1 / 'scripts'))
cond = sys.argv[1]; assert cond in ('normal', 'black', 'swap')
sel = json.loads((A / 'g0/selection.json').read_text()); exp = 20 if cond == 'normal' else sel['n_subset']
import evaluate as E
E.ROOT = A / 'g0' / cond
n = len(E.load_data('tvl_val'))
if n != exp: raise SystemExit(f'{cond}: 평가 클립 {n} != {exp}')
sys.argv = ['evaluate.py', '--data', 'tvl_val', '--systems', ','.join(sel['systems'])]; E.main()
