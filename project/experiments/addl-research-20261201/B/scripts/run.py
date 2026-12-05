"""Experiment B (data scale 6,442, seed 42): r1 train.py / evaluate.py reused UNCHANGED, only ROOT = this folder.
data/val.jsonl, test.jsonl, split.json are read-only symlinks to tennisvl-qlora-20261128/data; data/train.jsonl is the frozen 6,442 list; data/frame_manifest.json is built by prepare_B.py after approval.
Only difference from r1: data/train.jsonl (6,442 = r1 3,113 + 3,329 new clips, same 165 matches, cap 40) and its frame manifest. Same pattern as tennisvl-s2clean-20261128/scripts/run.py.
Usage: python -B run.py probe | python -B run.py train --tag B_s42 --epochs 2 --sampler natural --seed 42 | python -B run.py eval --data tvl_val --systems B_s42/epoch1,B_s42/epoch2"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; R1 = HERE.parents[1] / 'tennisvl-qlora-20261128'
sys.dont_write_bytecode = True
sys.path.insert(0, str(R1 / 'scripts'))
mode = sys.argv[1]
import train as T  # noqa: E402
T.ROOT = HERE
if mode == 'eval':
    import evaluate as E
    E.ROOT = HERE; sys.argv = ['evaluate.py'] + sys.argv[2:]; E.main()
else:
    a = __import__('argparse').ArgumentParser(); a.add_argument('mode'); a.add_argument('--tag'); a.add_argument('--epochs', type=int, default=2)
    a.add_argument('--limit', type=int, default=0); a.add_argument('--sampler', default='natural'); a.add_argument('--seed', type=int, default=42); x = a.parse_args(sys.argv[1:])
    T.probe() if x.mode == 'probe' else T.train(x.tag, x.epochs, x.limit, x.sampler, x.seed)
