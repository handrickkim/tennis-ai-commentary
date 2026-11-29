"""QLoRA v2 학습 래퍼 — finetune-20261121-d9de859ba5/train_lora.py 를 수정 없이 재사용(모듈 전역값만 교체).

교체: ROOT → runs/v2 (어댑터·보고서 위치), FOLDS → ('v2_za_set2_holdout',), build_messages → v2 지시문·입력 형식,
      mean_loss → 빈 목록이면 nan (평가 세트에 정답 문장이 없어 held-out 손실은 기록하지 않음 — 원래도 선택에 쓰지 않음)
데이터: data/train.jsonl(296) → runs/v2/data/<fold>/train.jsonl 로 변환(events=input, target, session_id), test.jsonl 은 빈 파일
설정: train_config_v2.json 과 같아야 실행(seed 42 등 인자를 설정 파일에서 읽음). freeze_pretrain.json 해시가 맞아야 실행
사용: python -B train_v2.py
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; FT = HERE.parent / 'finetune-20261121-d9de859ba5'
sys.path.insert(0, str(FT)); sys.path.insert(0, str(HERE))
FOLD = 'v2_za_set2_holdout'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def user_text_v2(inp, instruction):
    return instruction + '\n\n입력:\n' + json.dumps(inp, ensure_ascii=False)


def messages_v2(inp, instruction, fewshot=()):
    m = []
    for ex_in, ex_out in fewshot:
        m += [{'role': 'user', 'content': [{'type': 'text', 'text': user_text_v2(ex_in, instruction)}]},
              {'role': 'assistant', 'content': [{'type': 'text', 'text': ex_out}]}]
    return m + [{'role': 'user', 'content': [{'type': 'text', 'text': user_text_v2(inp, instruction)}]}]


def verify_freeze():
    fz = json.loads((HERE / 'freeze_pretrain.json').read_text())
    bad = [f for f, h in fz['sha256'].items() if sha(HERE / f) != h] + [f for f, h in fz['reused_unchanged'].items() if sha(HERE.parent / f) != h]
    if bad: raise SystemExit(f'고정 해시 불일치: {bad}')
    return fz


def main():
    verify_freeze()
    cfg = json.loads((HERE / 'train_config_v2.json').read_text())
    run = HERE / 'runs/v2'; d = run / 'data' / FOLD
    if (run / 'adapters').exists(): raise FileExistsError(run / 'adapters')
    d.mkdir(parents=True, exist_ok=True)
    tr = [json.loads(l) for l in (HERE / 'data/train.jsonl').read_text().splitlines() if l.strip()]
    (d / 'train.jsonl').write_text(''.join(json.dumps({'example_id': t['example_id'], 'clip_id': t['group_id'], 'source_clip_id': t['group_id'],
                                                       'session_id': t['session_id'], 'synthetic': t['augmentation'] is not None,
                                                       'events': t['input'], 'target': t['target']}, ensure_ascii=False) + '\n' for t in tr))
    (d / 'test.jsonl').write_text(''); (d / 'fewshot.jsonl').write_text((HERE / 'data/fewshot.jsonl').read_text())
    import train_lora as TL
    TL.ROOT = run; TL.FOLDS = (FOLD,)
    TL.build_messages = lambda events, fewshot=(): messages_v2(events, cfg['instruction'], fewshot)
    _orig = TL.mean_loss; TL.mean_loss = lambda items: _orig(items) if items else float('nan')
    t = cfg['train']; L = cfg['lora']
    sys.argv = ['train_lora.py', '--fold', FOLD, '--epochs', str(t['epochs']), '--accumulation', str(t['gradient_accumulation']),
                '--learning-rate', str(t['learning_rate']), '--rank', str(L['r']), '--alpha', str(L['alpha']), '--dropout', str(L['dropout']), '--seed', str(cfg['seed'])]
    TL.main()


if __name__ == '__main__':
    main()
