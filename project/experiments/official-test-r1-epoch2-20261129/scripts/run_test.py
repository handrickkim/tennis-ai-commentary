"""Official TennisVL test run (380 clips) of the final r1 epoch2, reusing tennisvl-qlora-20261128/scripts/evaluate.py UNCHANGED.
Same pattern as tennisvl-s2clean-20261128/scripts/run.py: import the module and set E.ROOT to this folder, so that
  - inputs come from ./data/test.jsonl (380, built by precheck.py) and ./data/frame_manifest.json (symlink to the r1 manifest)
  - the adapter is read from ./runs/r1 (symlink, read-only use)
  - outputs are written to ./results/eval/ (the original experiment folder is not written)
Per-clip timing is added by wrapping c3.encode / ft.generate at runtime (no file is modified).
Usage: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I -B run_test.py"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
R1 = HERE.parent / 'tennisvl-qlora-20261128'
sys.path.insert(0, str(R1 / 'scripts'))
import evaluate as E  # noqa: E402

E.ROOT = HERE
c3, ft, T = E.c3, E.ft, E.T
TIMES = []; _enc, _gen = c3.encode, ft.generate


def enc(*a, **k):
    t = time.perf_counter(); r = _enc(*a, **k); TIMES.append({'encode_s': time.perf_counter() - t}); return r


def gen(*a, **k):
    t = time.perf_counter(); r = _gen(*a, **k); TIMES[-1]['generate_s'] = time.perf_counter() - t
    TIMES[-1]['generated_tokens'] = r[1]['generated_tokens']; TIMES[-1]['ended_with_eos'] = r[1]['ended_with_eos']
    TIMES[-1]['reached_token_limit'] = r[1]['reached_token_limit']; return r


c3.encode, ft.generate = enc, gen
(HERE / 'results').mkdir(exist_ok=True)
(HERE / 'results/run_config.json').write_text(json.dumps({
    'evaluate_module': str(Path(E.__file__).resolve()), 'root_override': str(HERE), 'data': 'tvl_test', 'systems': ['r1/epoch2'], 'final_flag': True,
    'prompt_PROMPT5': T.PROMPT5, 'generation_settings': {**ft.GENERATION, 'max_new_tokens': 64},
    'model': getattr(ft, 'MODEL_ID', None) or getattr(ft, 'MODEL', None), 'revision': getattr(ft, 'REVISION', None) or getattr(ft, 'REV', None),
    'started_at': time.strftime('%F %T')}, ensure_ascii=False, indent=1, default=str))
t0 = time.time()
sys.argv = ['evaluate.py', '--data', 'tvl_test', '--systems', 'r1/epoch2', '--final']
E.main()
total = time.time() - t0
recs = [json.loads(l) for l in open(HERE / 'results/eval/tvl_test__r1-epoch2.jsonl')]
assert len(recs) == len(TIMES), (len(recs), len(TIMES))
with open(HERE / 'results/eval/tvl_test__r1-epoch2__timing.jsonl', 'w') as f:
    for r, t in zip(recs, TIMES):
        f.write(json.dumps({'id': r['id'], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()}}) + '\n')
(HERE / 'results/run_done.json').write_text(json.dumps({'wall_seconds_incl_model_load': round(total, 1), 'n': len(recs), 'finished_at': time.strftime('%F %T')}))
print('DONE', len(recs), round(total, 1))
