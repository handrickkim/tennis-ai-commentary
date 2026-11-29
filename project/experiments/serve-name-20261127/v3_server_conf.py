"""v3 서브 위치 예측의 신뢰도(확률) 계산 — 기존 어댑터 읽기 전용, 생성·학습 없음.

같은 입력(variable16 프레임, v3 프롬프트, c3.encode)에 두 답 접두 '{"server":"위쪽","' / '{"server":"아래쪽","' 를 붙여
교사 강제(teacher forcing)로 각 접두 토큰의 로그확률 합을 구하고 두 값만으로 정규화: p(위쪽) = e^a / (e^a + e^b).
재현 확인: 확률이 큰 쪽이 저장된 v3 예측(server)과 같아야 한다(다르면 serve_name 에서 판단불가).
대상: ZA 80 포인트(fold 'zverev_alcaraz_match_01' — ZA 미학습 fold). 정답 라벨은 읽지 않는다.
출력: results/v3_server_conf_za.jsonl (있으면 거부)
"""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124'))
import train_v3 as tv  # noqa: E402  (setup: 해시 확인 후 c3 전역값 설정, 파일 쓰기 없음 — config 사본은 이미 존재)

FOLD = 'zverev_alcaraz_match_01'
ADAPTER = EXP / 'mm-retrain-prep-20261124/runs/variable16/adapters' / FOLD
PRED = EXP / 'mm-retrain-prep-20261124/runs/variable16/folds' / FOLD / 'predictions.jsonl'
CANDS = {'위쪽': '{"server":"위쪽","', '아래쪽': '{"server":"아래쪽","'}


def main():
    import torch
    from peft import PeftModel
    out = HERE / 'results/v3_server_conf_za.jsonl'
    if out.exists(): raise FileExistsError(out)
    _, rows, clips = tv.setup('variable16'); c3 = tv.c3
    saved = {}
    for l in PRED.read_text().splitlines():
        x = json.loads(l)
        if x['system'] == 'lora': saved[x['clip_id']] = x['pred']['server']
    ids = [r['clip_id'] for r in rows if r['clip_id'].startswith('ZA_')]
    processor = c3.ft.load_processor(); tok = processor.tokenizer
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), ADAPTER); model.eval()
    recs = []
    for cid in ids:
        b, _ = c3.encode(processor, clips[cid]); lp = {}
        for side, txt in CANDS.items():
            suf = tok(txt, add_special_tokens=False, return_tensors='pt')['input_ids']
            bb = dict(b); bb['input_ids'] = torch.cat((b['input_ids'], suf), 1); bb['attention_mask'] = torch.ones_like(bb['input_ids'])
            if 'mm_token_type_ids' in b:
                m = b['mm_token_type_ids']; bb['mm_token_type_ids'] = torch.cat((m, torch.zeros_like(suf, dtype=m.dtype)), 1)
            bb = {k: v.to(0) for k, v in bb.items()}
            with torch.inference_mode():
                logits = model(**bb).logits[0].float()
            n = suf.shape[1]; L = bb['input_ids'].shape[1]
            logp = torch.log_softmax(logits[L - n - 1:L - 1], -1).gather(1, bb['input_ids'][0, L - n:].unsqueeze(1)).sum()
            lp[side] = float(logp)
        a, c = lp['위쪽'], lp['아래쪽']; p_up = float(torch.sigmoid(torch.tensor(a - c)))
        top = '위쪽' if p_up >= 0.5 else '아래쪽'
        recs.append({'clip_id': cid, 'logp': lp, 'p_위쪽': round(p_up, 6), 'argmax': top, 'p_max': round(max(p_up, 1 - p_up), 6),
                     'saved_pred': saved.get(cid), 'reproduced': top == saved.get(cid)})
        print(cid, recs[-1]['argmax'], recs[-1]['p_max'], recs[-1]['reproduced'], flush=True)
    out.parent.mkdir(exist_ok=True)
    out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs))


if __name__ == '__main__':
    main()
