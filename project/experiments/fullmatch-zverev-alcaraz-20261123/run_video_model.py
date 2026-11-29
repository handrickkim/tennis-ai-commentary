"""1차 영상 기반 예측 — 점수판 정보 없이 실행·저장 (학습·가중치 변경 없음). 규칙은 실행 전 고정.

입력: results/frame_manifest.json 의 경기 구간 프레임(uniform8, variable). 종료 후 구간·점수판 판독 결과는 읽지 않는다.
모델: Qwen3-VL-4B-Instruct NF4 (finetune common.load_base) + 기존 LoRA 어댑터(변경 없음)
 - core3 fold 어댑터 4개(match_session_M01~M04; 모두 이 경기를 본 적 없음): 서브 선수·득점 선수·종료 방식
   집계: 항목별 4개 중 3개 이상 같은 값 → 그 값(후보), 아니면 '미확정'. 프롬프트·생성 설정은 core3 와 동일
 - 전체 이벤트 어댑터(multimodal-events-20261122-v2/adapters/final): shot_sequence 의 마지막 항목(마지막 타구 주체·종류) — 참고용
   (이전 평가 18개에서 마지막 타구 주체 13/18, 타구 수 정확 2/18 → 신뢰도 낮음 표시)
주 결과 = variable 프레임, 비교 = uniform8 (같은 포인트·같은 어댑터)
사전 점검: 가장 긴 포인트의 variable 입력으로 메모리 측정, 예약 메모리 > 11 GiB 면 중단
출력: results/video_predictions.jsonl, results/video_memory.json
"""
from __future__ import annotations
import json, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-core3-20261122'))
import core3_fold as c3  # noqa: E402
from train_events import encode as ev_encode, parse  # noqa: E402  (core3_fold 가 경로 추가)
ft = c3.ft
CORE3 = PROJECT / 'experiments/multimodal-core3-20261122/adapters'
EVENTS = PROJECT / 'experiments/multimodal-events-20261122-v2/adapters/final'
G = 2 ** 30
STOP_RESERVED_GIB = 11.0
KEYS = ('server', 'point_winner', 'finish_type')


def vote(vals):
    v, n = Counter(vals).most_common(1)[0]
    return (v, n) if (v is not None and n >= 3) else ('미확정', n)


def main():
    import torch
    from peft import PeftModel
    out_p = ROOT / 'results/video_predictions.jsonl'
    if out_p.exists():
        raise FileExistsError('기존 결과 보존')
    man = json.loads((ROOT / 'results/frame_manifest.json').read_text())['points']
    processor = ft.load_processor()
    model = PeftModel.from_pretrained(ft.load_base(training=False), CORE3 / c3.FOLDS[0], adapter_name=c3.FOLDS[0])
    for f in c3.FOLDS[1:]:
        model.load_adapter(CORE3 / f, adapter_name=f)
    model.load_adapter(EVENTS, adapter_name='events_v2'); model.eval()
    clip = lambda e, kind: {'frames': e[kind], 'source_frames': e['source_frames'], 'source_fps': e['source_fps']}

    # 메모리 사전 점검 (가장 긴 포인트)
    longest = max(man, key=lambda k: len(man[k]['variable']))
    mem = {'gpu': torch.cuda.get_device_name(0), 'point': longest, 'frames': len(man[longest]['variable']), 'runs': []}
    for name, enc, mx in (('core3', lambda c: c3.encode(processor, c), 64), ('events_v2', lambda c: ev_encode(processor, c)[:2], 1024)):
        model.set_adapter(c3.FOLDS[0] if name == 'core3' else 'events_v2')
        b, info = enc(clip(man[longest], 'variable')); b = {k: v.to(0) for k, v in b.items()}
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(0); t0 = time.perf_counter()
        text, _ = ft.generate(model, processor, b, max_new_tokens=mx); torch.cuda.synchronize(); g = ft.gpu_memory()
        r = {'adapter': name, 'video_tokens': info['video_tokens'], 'input_tokens': info['prompt_tokens'], 'seconds': round(time.perf_counter() - t0, 2),
             'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 2), 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 2)}
        mem['runs'].append(r); print('memory', r, flush=True)
        if r['peak_reserved_gib'] > STOP_RESERVED_GIB:
            (ROOT / 'results/video_memory.json').write_text(json.dumps(mem, ensure_ascii=False, indent=1) + '\n')
            raise SystemExit('메모리 한도 초과 — 중단')
    (ROOT / 'results/video_memory.json').write_text(json.dumps(mem, ensure_ascii=False, indent=1) + '\n')

    rows = []
    for pid, e in man.items():
        for kind in ('variable', 'uniform8'):
            c = clip(e, kind); b, info = c3.encode(processor, c); b = {k: v.to(0) for k, v in b.items()}
            folds = {}; t0 = time.perf_counter()
            for f in c3.FOLDS:
                model.set_adapter(f); text, _ = ft.generate(model, processor, b, max_new_tokens=64); _, p = parse(text)
                folds[f] = {'output': text, 'pred': {k: (p.get(k) if p else None) for k in KEYS}}
            agg = {k: vote([folds[f]['pred'][k] for f in c3.FOLDS]) for k in KEYS}
            model.set_adapter('events_v2'); b2, _, _ = ev_encode(processor, c); b2 = {k: v.to(0) for k, v in b2.items()}
            text2, _ = ft.generate(model, processor, b2, max_new_tokens=1024); _, p2 = parse(text2)
            seq = p2.get('shot_sequence') if p2 else None
            last = seq[-1] if isinstance(seq, list) and seq and isinstance(seq[-1], dict) else None
            row = {'point_id': pid, 'frames_kind': kind, 'frame_count': len(c['frames']), 'video_tokens': info['video_tokens'],
                   'frame_times': [f['time_seconds'] for f in c['frames']], 'frame_indices': [f['source_index'] for f in c['frames']],
                   'model': f'{ft.MODEL_ID}@{ft.REVISION}', 'adapters': {'core3': [str(CORE3 / f) for f in c3.FOLDS], 'events': str(EVENTS)},
                   'core3_folds': folds,
                   'video_prediction': {k: agg[k][0] for k in KEYS}, 'vote_counts': {k: agg[k][1] for k in KEYS},
                   'events_v2': {'output': text2, 'shot_count': p2.get('shot_count') if p2 else None,
                                 'last_shot': last, 'reliability': 'low (이전 평가 마지막 타구 주체 13/18, 타구 수 2/18)'},
                   'scoreboard_used': False, 'seconds': round(time.perf_counter() - t0, 2)}
            rows.append(row)
            print(pid, kind, len(c['frames']), row['video_prediction'], row['vote_counts'], 'last', last, row['seconds'], 's', flush=True)
    out_p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


if __name__ == '__main__':
    main()
