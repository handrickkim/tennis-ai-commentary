"""규모 실험 실행기(S2·A' 방식: r1 train.py/evaluate.py 를 수정 없이 import 하고 ROOT 만 교체). GPU 사용 — 승인 후에만 실행.

usage:
  run_scale.py --exp B|C|D probe
  run_scale.py --exp B|C|D train --tag B_s42 --epochs 2 --seed 42 [--save-steps 1558]
  run_scale.py --exp valB eval --systems r1/epoch2,aprime_s43/epoch2,B_s42/epoch1 --expect 680
--save-steps: 지정한 전역 optimizer step 직후 runs/<tag>/adapters/step<N> 에 어댑터를 추가 저장한다(epoch 저장은 그대로).
  train.py 에 중간 저장 기능이 없어, 실행기에서 torch.optim.AdamW 를 step 수를 세는 하위 클래스로 바꾸고 build_model 결과를 잡아
  model.save_pretrained(...) 만 호출한다. 학습 계산(손실·기울기·옵티마이저 상태·난수)은 바꾸지 않는다(tests/test_save_steps.py).
--expect: 평가 클립 수가 정확히 이 값이 아니면 중단(evaluate.load_data 는 프레임 없는 클립을 조용히 건너뛰므로).
"""
import argparse, hashlib, json, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]; R1 = A.parents[0] / 'tennisvl-qlora-20261128'
sys.dont_write_bytecode = True; sys.path.insert(0, str(R1 / 'scripts'))


def install_save_hook(T, run_dir_fn, steps):
    """T = train 모듈. steps: 저장할 전역 step 집합. 반환: 저장 기록 리스트."""
    import torch
    saved, holder = [], {}
    orig_build = T.build_model

    def build_model(*a, **k):
        holder['model'] = orig_build(*a, **k); return holder['model']
    T.build_model = build_model
    Base = torch.optim.AdamW

    class CountingAdamW(Base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); self._global_step = 0

        def step(self, *a, **k):
            out = super().step(*a, **k); self._global_step += 1
            if self._global_step in steps:
                d = run_dir_fn() / 'adapters' / f'step{self._global_step}'
                holder['model'].save_pretrained(d, safe_serialization=True)
                f = d / 'adapter_model.safetensors'
                saved.append({'step': self._global_step, 'dir': str(d), 'sha256': hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None})
                (run_dir_fn() / 'step_checkpoints.json').write_text(json.dumps(saved, indent=1))
            return out
    torch.optim.AdamW = CountingAdamW
    return saved


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--exp', required=True, choices=['B', 'C', 'D', 'valB']); ap.add_argument('mode', choices=['probe', 'train', 'eval'])
    ap.add_argument('--tag'); ap.add_argument('--epochs', type=int, default=2); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--sampler', default='natural')
    ap.add_argument('--save-steps', default=''); ap.add_argument('--systems'); ap.add_argument('--data', default='tvl_val'); ap.add_argument('--expect', type=int)
    x = ap.parse_args(); root = A / x.exp
    import train as T
    T.ROOT = root
    if x.mode == 'probe':
        T.probe(); return
    if x.mode == 'train':
        assert x.exp != 'valB' and x.tag and x.sampler == 'natural'
        # train.py 는 manifest 에 없는 학습 행을 조용히 뺀다 → 학습 전에 전부 있는지 확인하고, 하나라도 없으면 중단
        man = json.loads((root / 'data/frame_manifest.json').read_text())['clips']
        tr = [json.loads(l)['clip_id'] for l in open(root / 'data/train.jsonl') if l.strip()]
        miss = [c for c in tr if c not in man]
        if miss: raise SystemExit(f'{x.exp}: 프레임 없는 학습 클립 {len(miss)}개 {miss[:3]} — 학습하지 않음')
        print(f'[run_scale] {x.exp} train rows {len(tr)} all have frames', flush=True)
        steps = {int(s) for s in x.save_steps.split(',') if s}
        if steps: install_save_hook(T, lambda: root / 'runs' / x.tag, steps)
        T.train(x.tag, x.epochs, 0, x.sampler, x.seed); return
    import evaluate as E
    E.ROOT = root
    if x.expect is not None:
        n = len(E.load_data(x.data))
        if n != x.expect: raise SystemExit(f'평가 클립 수 {n} != {x.expect} (프레임 누락 확인). 평가하지 않음.')
    sys.argv = ['evaluate.py', '--data', x.data, '--systems', x.systems]; E.main()


if __name__ == '__main__':
    main()
