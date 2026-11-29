"""S2 라벨 정제 실험: r1 train.py/evaluate.py 를 수정 없이 재사용, ROOT 만 이 폴더(data/train.jsonl = S2 2,997; 프레임 manifest·val·test·split = r1 심볼릭 링크).
사용: python run.py probe | python run.py train --tag s2 --epochs 2 --sampler natural --seed 42 | python run.py eval --data tvl_val --systems s2/epoch1,s2/epoch2"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; R1 = HERE.parent / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(R1 / 'scripts'))
mode = sys.argv[1]
import train as T  # noqa: E402
T.ROOT = HERE
if mode == 'eval':
    import evaluate as E
    E.ROOT = HERE; sys.argv = ['evaluate.py'] + sys.argv[2:]; E.main()
else:
    sys.argv = ['train.py'] + sys.argv[1:]

    a = __import__('argparse').ArgumentParser(); a.add_argument('mode'); a.add_argument('--tag'); a.add_argument('--epochs', type=int, default=2)
    a.add_argument('--limit', type=int, default=0); a.add_argument('--sampler', default='natural'); a.add_argument('--seed', type=int, default=42); x = a.parse_args(sys.argv[1:])
    T.probe() if x.mode == 'probe' else T.train(x.tag, x.epochs, x.limit, x.sampler, x.seed)
