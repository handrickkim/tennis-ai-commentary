"""r1 evaluate.py 를 수정 없이 재사용, ROOT 만 변형 폴더(e0 / oracle / uniform_check)로 바꿔 r1/epoch2(심볼릭 링크) 추론. 학습 없음.
사용: python run_eval.py <variant> [--limit N]  → <variant>/results/eval/tvl_val__r1-epoch2.jsonl"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; R1 = HERE.parent / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(R1 / 'scripts'))
variant = sys.argv[1]; assert variant in ('e0', 'oracle', 'uniform_check')
import train as T  # noqa: E402
import evaluate as E  # noqa: E402
T.ROOT = E.ROOT = HERE / variant
sys.argv = ['evaluate.py', '--data', 'tvl_val', '--systems', 'r1/epoch2'] + sys.argv[2:]
E.main()
