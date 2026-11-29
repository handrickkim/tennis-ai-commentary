"""영상 의존성 진단 — 기존 F형 F42·F43·F44 어댑터(읽기만), ZA 2세트 50(개발), 생성만(학습 없음). AF 미사용.

조건(모두 기존 v3 프롬프트·greedy·max_new_tokens 64, variable16 프레임 manifest)
  A  정상: 해당 포인트의 기존 프레임 그대로 (저장된 F 예측과 같은지 재현 확인)
  B1 영상 없음: 동영상 토큰 없이 프롬프트 문자열만(채팅 템플릿에서 video 항목 제거) — 학습 때 없던 입력 형식
  B2 검은 화면: 같은 프레임 수·해상도·시각 메타데이터, 픽셀만 0 — 입력 형식은 유지(무정보 영상). B1 이 형식을 벗어나므로 B2 를 주 비교로 사용
  C  다른 포인트 영상: 정렬된 50 개 ID 에서 25 칸 뒤(순환)의 포인트 프레임 — 정답을 보지 않은 고정 교체. 프레임 수는 교체 영상 것(8/12/16)
     화면 기준 위/아래 표기는 같은 중계(ZA 2세트) 안에서 같은 정의 → 교체 영상 정답과 비교 가능
입력 제거·교체는 학습 분포 밖 입력이다(결과 해석 주의).
출력: outputs/preds_F<seed>.jsonl (+ sha256), 이후 analyze.py
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124'))
import train_v3 as tv  # noqa: E402
c3 = tv.c3; CFG = tv.CFG
MAN = Path(CFG['frame_manifests']['variable16']); VIEW = EXP / 'hier-finish-20261125/data/view_za_split.jsonl'
ADAPTERS = {42: EXP / 'za-adapt-20261125/runs/B/adapters/za_set2_eval', 43: EXP / 'hier-finish-20261125/runs/F43/adapters/za_set2_eval',
            44: EXP / 'hier-finish-20261125/runs/F44/adapters/za_set2_eval'}
STORED = {42: EXP / 'za-adapt-20261125/runs/B/folds/za_set2_eval/predictions.jsonl', 43: EXP / 'hier-finish-20261125/runs/F43/folds/za_set2_eval/predictions.jsonl',
          44: EXP / 'hier-finish-20261125/runs/F44/folds/za_set2_eval/predictions.jsonl'}
SHIFT = 25
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_ids():
    rows = [json.loads(l) for l in VIEW.read_text().splitlines() if l.strip()]
    return sorted(r['clip_id'] for r in rows if r['session_id'] == 'za_set2_eval')


def donor_map(ids): return {ids[i]: ids[(i + SHIFT) % len(ids)] for i in range(len(ids))}


def encode_textonly(processor):
    msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': c3.PROMPT}]}]
    t = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return dict(processor(text=[t], return_tensors='pt'))


def encode_black(processor, clip):
    orig = c3.load_frames
    def black(cl):
        px, meta = orig(cl); return px * 0, meta
    c3.load_frames = black
    try:
        return c3.encode(processor, clip)
    finally:
        c3.load_frames = orig


def run(seed):
    import torch
    from peft import PeftModel
    out = HERE / f'outputs/preds_F{seed}.jsonl'
    if out.exists(): raise FileExistsError(out)
    ids = test_ids(); assert len(ids) == 50; dm = donor_map(ids); clips = json.loads(MAN.read_text())['clips']
    stored = {json.loads(l)['clip_id']: json.loads(l)['output'] for l in STORED[seed].read_text().splitlines() if json.loads(l)['system'] == 'lora'}
    processor = c3.ft.load_processor(); mx = CFG['generation']['max_new_tokens']
    model = PeftModel.from_pretrained(c3.ft.load_base(training=False), str(ADAPTERS[seed])); model.eval(); recs = []; t0 = time.time()
    for cid in ids:
        enc = {'A': c3.encode(processor, clips[cid])[0], 'B1': encode_textonly(processor), 'B2': encode_black(processor, clips[cid])[0], 'C': c3.encode(processor, clips[dm[cid]])[0]}
        rec = {'clip_id': cid, 'donor': dm[cid]}
        for k, b in enc.items():
            text, st = c3.ft.generate(model, processor, {kk: v.to(0) for kk, v in b.items()}, max_new_tokens=mx)
            _, p = c3.parse(text); rec[k] = {'output': text, 'pred': {f: (p or {}).get(f) for f in ('server', 'point_winner', 'finish_type')}, 'input_tokens': int(b['input_ids'].shape[1])}
        rec['A_equals_stored'] = rec['A']['output'] == stored[cid]
        recs.append(rec); print(seed, cid, rec['A_equals_stored'], {k: rec[k]['output'] for k in ('A', 'B1', 'B2', 'C')}, flush=True)
    out.parent.mkdir(exist_ok=True); out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs))
    (HERE / f'outputs/preds_F{seed}.sha256').write_text(sha(out) + '\n')
    (HERE / f'outputs/meta_F{seed}.json').write_text(json.dumps({'seconds': round(time.time() - t0, 1), 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 3),
                                                                 'adapter_sha256': sha(ADAPTERS[seed] / 'adapter_model.safetensors')}, indent=1))


if __name__ == '__main__':
    run(int(sys.argv[1]))
