"""고정 시각 특징 추출 — Qwen3-VL-4B 기본 모델(어댑터 없음)의 visual(시각 인코더) + merger 출력, 가중치 동결·추론만.
입력: v3 variable16 프레임(mm-retrain-prep frame_manifest_variable16.json) — F형과 같은 전처리(core3_fold.encode 그대로)
대상: F형 분할의 학습 74 + ZA 2세트 50 (AF 미사용). 라벨은 읽지 않음(클립 ID 만)
표현(토큰 = merger 출력, 시간 패치 1개 = 프레임 2장, 토큰은 시간 패치 순서로 연속):
  all_mean  : 전체 토큰 평균
  tail_mean : 마지막 ceil(N/8) 개 시간 패치 평균(= 끝 N/4 장 프레임; variable16 의 tail 구간. N=8 은 마지막 2장)
  last      : 마지막 시간 패치 1개(마지막 프레임 2장) 평균 — 시간 패치가 2장을 묶으므로 '마지막 1장'만 따로 뽑을 수 없음
영상 길이·프레임 수·시각 문자열은 특징에 넣지 않음(평균 풀링, 텍스트 미사용)
출력: features.npz(ids, all_mean, tail_mean, last), feature_meta.json(형태·토큰 범위)
"""
from __future__ import annotations
import hashlib, json, math, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
sys.path.insert(0, str(EXP / 'mm-retrain-prep-20261124'))
import train_v3 as tv  # noqa: E402
c3 = tv.c3; CFG = tv.CFG
MAN = Path(CFG['frame_manifests']['variable16']); VIEW = EXP / 'hier-finish-20261125/data/view_za_split.jsonl'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    import numpy as np, torch
    out = HERE / 'features.npz'
    if out.exists(): raise FileExistsError(out)
    ids = [json.loads(l)['clip_id'] for l in VIEW.read_text().splitlines() if l.strip()]
    clips = json.loads(MAN.read_text())['clips']; proc = c3.ft.load_processor()
    model = c3.ft.load_base(training=False); model.eval(); vm = model.model; sm = vm.visual.spatial_merge_size
    torch.cuda.reset_peak_memory_stats(0); t0 = time.time(); F = {'all_mean': [], 'tail_mean': [], 'last': []}; meta = {}
    for cid in ids:
        b, info = c3.encode(proc, clips[cid])
        thw = b['video_grid_thw']
        with torch.inference_mode():
            o = vm.get_video_features(b['pixel_values_videos'].to(0), thw.to(0))
        tok = o.pooler_output[0].float().cpu()                     # [n_tokens, D]
        T, H, W = thw[0].tolist(); per = (H // sm) * (W // sm); N = len(clips[cid]['frames'])
        assert tok.shape[0] == T * per == info['video_tokens'], (cid, tok.shape, T, per)
        g = math.ceil(N / 8)
        F['all_mean'].append(tok.mean(0).numpy()); F['tail_mean'].append(tok[(T - g) * per:].mean(0).numpy()); F['last'].append(tok[(T - 1) * per:].mean(0).numpy())
        meta[cid] = {'frames': N, 'grid_thw': [T, H, W], 'tokens': int(tok.shape[0]), 'tokens_per_temporal_patch': per, 'D': int(tok.shape[1]),
                     'all_range': [0, int(tok.shape[0])], 'tail_range': [(T - g) * per, int(tok.shape[0])], 'last_range': [(T - 1) * per, int(tok.shape[0])]}
        print(cid, meta[cid]['grid_thw'], tok.shape, flush=True)
    np.savez_compressed(out, ids=np.array(ids), **{k: np.stack(v) for k, v in F.items()})
    (HERE / 'feature_meta.json').write_text(json.dumps({'seconds': round(time.time() - t0, 1), 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 3),
                                                        'peak_allocated_gib': round(torch.cuda.max_memory_allocated(0) / 2 ** 30, 3), 'manifest_sha256': sha(MAN),
                                                        'model': CFG.get('model'), 'adapter': None, 'clips': meta}, ensure_ascii=False, indent=1) + '\n')
    print('saved', sha(out))


if __name__ == '__main__':
    main()
