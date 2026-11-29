"""추론 전용 GPU 메모리 테스트: 8 → 12 → 16 → 24프레임 (가중치 변경 없음).
가장 긴 평가 영상 M04_P01 + 해당 fold 어댑터(match_session_M04 를 평가용으로 남긴 core3 어댑터).
OOM 이 나거나 예약 메모리가 STOP_RESERVED_GIB 를 넘으면 다음 단계로 가지 않고 중단한다.
재사용: core3_fold.encode(프롬프트·인코딩), finetune common(load_base, generate, gpu_memory)
출력: results/memory_test.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-core3-20261122'))
import core3_fold as c3  # noqa: E402
ft = c3.ft

CLIP = 'M04_P01'
ADAPTER = PROJECT / 'experiments/multimodal-core3-20261122/adapters/match_session_M04'
STOP_RESERVED_GIB = 11.0
G = 2 ** 30


def clip_for(entry, n):
    return {'frames': entry['by_count'][str(n)], 'source_frames': entry['source_frames'], 'source_fps': entry['source_fps']}


def main():
    import torch
    from peft import PeftModel
    man = json.loads((ROOT / 'results/frame_manifest_variable.json').read_text())['clips'][CLIP]
    processor = ft.load_processor()
    torch.cuda.reset_peak_memory_stats(0)
    model = PeftModel.from_pretrained(ft.load_base(training=False), ADAPTER); model.eval()
    out = {'clip': CLIP, 'adapter': str(ADAPTER), 'gpu': torch.cuda.get_device_name(0), 'after_load': ft.gpu_memory(),
           'stop_reserved_gib': STOP_RESERVED_GIB, 'runs': [], 'stopped': None}
    b, _ = c3.encode(processor, clip_for(man, 8)); ft.generate(model, processor, {k: v.to(0) for k, v in b.items()}, max_new_tokens=64)  # warm-up
    for n in (8, 12, 16, 24):
        try:
            b, info = c3.encode(processor, clip_for(man, n)); b = {k: v.to(0) for k, v in b.items()}
            torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0)
            t0 = time.perf_counter()
            text, stats = ft.generate(model, processor, b, max_new_tokens=64)
            torch.cuda.synchronize()
            g = ft.gpu_memory()
            run = {'frames': n, 'video_tokens': info['video_tokens'], 'input_tokens': info['prompt_tokens'],
                   'seconds': round(time.perf_counter() - t0, 2), 'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2),
                   'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2), 'device_free_gib': round(g['device_free_bytes'] / G, 2),
                   'output': text, 'generated_tokens': stats['generated_tokens']}
            out['runs'].append(run); print(run, flush=True)
            if run['peak_reserved_gib'] > STOP_RESERVED_GIB:
                out['stopped'] = f'{n}프레임에서 예약 메모리 {run["peak_reserved_gib"]} GiB > {STOP_RESERVED_GIB} — 중단'; break
            del b
        except torch.cuda.OutOfMemoryError as e:
            out['stopped'] = f'{n}프레임 OOM: {str(e)[:300]}'; break
    (ROOT / 'results/memory_test.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')
    print('stopped:', out['stopped'])


if __name__ == '__main__':
    main()
