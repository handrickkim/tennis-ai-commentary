"""L1 학습률 스케줄 탐색 실험(승인 12-02 22시: D s43 완료 후 실행, 공식 선정 후보 아님). GPU 사용.

변경 변수 하나: 학습률 스케줄 = 선형 warmup 3% + cosine decay(0 까지), 최대 학습률 = r1 과 같은 V3CFG['learning_rate'](1e-4).
그 외(데이터 A 3,113 = r1 data 심볼릭 링크, seed 42, 2 epoch, PROMPT5, variable16, LoRA r16/α32, accumulation 4, grad clip, AdamW 기본값)는
r1 train.py / evaluate.py 를 수정 없이 import 해서 그대로 쓴다(run_scale.py 와 같은 방식, ROOT 만 L1/ 로 교체).

스케줄 정의(transformers.get_cosine_schedule_with_warmup 과 같은 식, update 번호 k = 0..T-1):
  k < W : lr = peak * k / W            (W = round(0.03 * T) = 47, 첫 update 는 lr 0)
  k >= W: lr = peak * 0.5 * (1 + cos(pi * (k - W) / (T - W)))
  T = epochs * ceil(n_train / accumulation) = 2 * 779 = 1558 (r1 과 같은 update 수, 학습 후 일치 검사)
구현: torch.optim.AdamW 를 하위 클래스로 바꿔 step() 전에 param_group lr 을 위 값으로 둔다. 손실·기울기·클리핑·난수·데이터 순서는 그대로.
기록: runs/L1_s42/lr_log.jsonl(실제 적용 lr, update 마다), runs/L1_s42/schedule.json.
같은 데이터 순서: 학습 전 CPU 로 seed 42 순서를 재현해 r1 steps.jsonl 과 비교(불일치면 학습하지 않음), 학습 후 L1 steps.jsonl 과도 비교(analyze_l1.py).

usage:
  run_l1.py check                      # CPU: 데이터 순서·update 수 확인만
  run_l1.py train                      # GPU: tag L1_s42 (기존 폴더 있으면 train.py 가 거부)
  run_l1.py eval                       # GPU: L1/valB 루트에서 L1_s42/epoch1,epoch2 val-B 680 평가(공식 valB/results 와 분리)
"""
import json, math, random, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]; X = A.parent; R1 = X / 'tennisvl-qlora-20261128'; L1 = A / 'L1'
sys.dont_write_bytecode = True; sys.path.insert(0, str(R1 / 'scripts'))
TAG, SEED, EPOCHS, WARM = 'L1_s42', 42, 2, 0.03


def order_check():
    man = json.loads((L1 / 'data/frame_manifest.json').read_text())['clips']
    rows = [json.loads(l) for l in open(L1 / 'data/train.jsonl') if l.strip()]; rows = [r for r in rows if r['clip_id'] in man]
    rng = random.Random(SEED); order = []
    for _ in range(EPOCHS):
        idx = list(range(len(rows))); rng.shuffle(idx); order += [rows[i]['clip_id'] for i in idx]
    ref = [c for l in open(R1 / 'runs/r1/steps.jsonl') if l.strip() for c in json.loads(l)['examples']]
    return {'n_train': len(rows), 'order_equal_r1': order == ref, 'n_examples': len(order)}


def lr_factor(k, W, T):
    return k / max(1, W) if k < W else max(0.0, 0.5 * (1 + math.cos(math.pi * (k - W) / max(1, T - W))))


def main():
    mode = sys.argv[1]
    import train as T
    T.ROOT = L1
    acc = T.V3CFG['gradient_accumulation']; peak = T.V3CFG['learning_rate']
    oc = order_check(); TOT = EPOCHS * math.ceil(oc['n_train'] / acc); W = round(WARM * TOT)
    print(json.dumps({**oc, 'total_updates': TOT, 'warmup_updates': W, 'peak_lr': peak, 'accumulation': acc}), flush=True)
    if not oc['order_equal_r1']: raise SystemExit('데이터 순서가 r1 과 다름 — 학습하지 않음')
    if mode == 'check': return
    if mode == 'eval':
        import evaluate as E
        E.ROOT = L1 / 'valB'
        n = len(E.load_data('tvl_val'))
        if n != 680: raise SystemExit(f'평가 클립 {n} != 680')
        sys.argv = ['evaluate.py', '--data', 'tvl_val', '--systems', f'{TAG}/epoch1,{TAG}/epoch2']; E.main(); return
    assert mode == 'train'
    import torch
    Base = torch.optim.AdamW; run = L1 / 'runs' / TAG; log = {'f': None}

    class ScheduledAdamW(Base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); self._k = 0; self._set()

        def _set(self):
            for g in self.param_groups: g['lr'] = peak * lr_factor(self._k, W, TOT)

        def step(self, *a, **k):
            if log['f'] is None:   # train.py 가 run 폴더를 만든 뒤(첫 update 시점)에 연다
                (run / 'schedule.json').write_text(json.dumps({'type': 'linear warmup + cosine to 0 (transformers get_cosine_schedule_with_warmup 식)', 'peak_lr': peak,
                                                               'warmup_updates': W, 'total_updates': TOT, 'warmup_ratio': WARM, 'note': 'config.json 의 learning_rate 는 r1 고정 표기(최대값)'}, indent=1))
                log['f'] = open(run / 'lr_log.jsonl', 'w')
            used = self.param_groups[0]['lr']; out = super().step(*a, **k); self._k += 1
            log['f'].write(json.dumps({'update': self._k, 'lr': used}) + '\n'); log['f'].flush(); self._set(); return out
    torch.optim.AdamW = ScheduledAdamW
    T.train(TAG, EPOCHS, 0, 'natural', SEED)
    n = sum(1 for _ in open(run / 'lr_log.jsonl'))
    if n != TOT: raise SystemExit(f'update 수 {n} != {TOT}')
    print('L1_TRAIN_OK', n, flush=True)


if __name__ == '__main__':
    main()
