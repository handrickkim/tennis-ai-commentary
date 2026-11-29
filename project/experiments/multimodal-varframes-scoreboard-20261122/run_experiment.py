"""[탐색 실험] 가변 프레임 + 점수판 분석 — 추론만, 학습·가중치 변경 없음.

1) 모델 추론: 평가 18개 × 8/12/16/24프레임. 각 영상은 '자기 경기를 평가용으로 남긴' core3 fold 어댑터로 추론
   (예: M01_* → adapters/match_session_M01). 프롬프트·생성 설정은 core3 와 동일.
2) 점수판: 같은 모델 객체에서 어댑터를 끄고(기본 모델) 경기 구간 시작 5프레임·끝 5프레임의 점수판을 판독,
   서브 표시는 시작 5프레임에서 이름 방식으로 판독. 판정은 scoreboard.decide (라벨 미사용).
정답은 이 스크립트에서 쓰지 않는다(채점은 analyze.py).
출력: results/model_predictions.jsonl, results/scoreboard_reads.json, crops/eval/*.png
"""
from __future__ import annotations
import json, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT / 'experiments/multimodal-core3-20261122'))
import core3_fold as c3  # noqa: E402
import scoreboard as sb  # noqa: E402
ft = c3.ft
ADAPTERS = PROJECT / 'experiments/multimodal-core3-20261122/adapters'
COUNTS = (8, 12, 16, 24)
G = 2 ** 30


def main():
    import cv2, torch
    from peft import PeftModel
    out_pred = ROOT / 'results/model_predictions.jsonl'; out_sb = ROOT / 'results/scoreboard_reads.json'
    if out_pred.exists() or out_sb.exists():
        raise FileExistsError('기존 결과 보존')
    man = json.loads((ROOT / 'results/frame_manifest_variable.json').read_text())['clips']
    processor = ft.load_processor()
    base = ft.load_base(training=False)
    model = PeftModel.from_pretrained(base, ADAPTERS / c3.FOLDS[0], adapter_name=c3.FOLDS[0])
    for f in c3.FOLDS[1:]:
        model.load_adapter(ADAPTERS / f, adapter_name=f)
    model.eval()
    fold_of = lambda cid: f'match_session_{cid[:3]}'

    # 1) 모델 추론
    rows = []
    for cid, e in man.items():
        model.set_adapter(fold_of(cid))
        for n in COUNTS:
            clip = {'frames': e['by_count'][str(n)], 'source_frames': e['source_frames'], 'source_fps': e['source_fps']}
            b, info = c3.encode(processor, clip); b = {k: v.to(0) for k, v in b.items()}
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(0); t0 = time.perf_counter()
            text, stats = ft.generate(model, processor, b, max_new_tokens=c3.CONFIG['generation']['max_new_tokens'])
            torch.cuda.synchronize()
            g = ft.gpu_memory()
            _, p = c3.parse(text)
            row = {'clip_id': cid, 'frames': n, 'rule_count': e['rule_count'], 'adapter': fold_of(cid), 'output': text,
                   'json_valid_strict': c3.parse(text)[0], 'pred': {k: (p.get(k) if p else None) for k in ('server', 'point_winner', 'finish_type')},
                   'video_tokens': info['video_tokens'], 'input_tokens': info['prompt_tokens'], 'seconds': round(time.perf_counter() - t0, 3),
                   'peak_allocated_gib': round(g['peak_allocated_bytes'] / G, 3), 'peak_reserved_gib': round(g['peak_reserved_bytes'] / G, 3),
                   'source_indices': [f['source_index'] for f in clip['frames']]}
            rows.append(row)
            print(cid, n, row['seconds'], 's', row['peak_allocated_gib'], 'GiB', text, flush=True)
    out_pred.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))

    # 2) 점수판 (어댑터 비활성 = 기본 모델)
    (ROOT / 'crops/eval').mkdir(parents=True, exist_ok=True)
    reads = {'settings': {'crop': sb.CROP, 'crop_width': sb.CROP_WIDTH, 'early_offsets': sb.EARLY_OFFSETS, 'late_offsets': sb.LATE_OFFSETS,
                          'min_agree': sb.MIN_AGREE, 'read_prompt': sb.PROMPT, 'marker_prompt': sb.MARKER_PROMPT,
                          'reader': 'Qwen3-VL-4B base (adapter disabled)'}, 'clips': {}}
    with model.disable_adapter():
        for cid, e in man.items():
            a, b_ = e['window']; cap = cv2.VideoCapture(e['video_path']); ph = {}
            t0 = time.perf_counter()
            for phase, idxs in (('early', [a + o for o in sb.EARLY_OFFSETS]), ('late', [b_ - 1 - o for o in sb.LATE_OFFSETS])):
                rs = []
                for i in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, frame = cap.read()
                    if not ok:
                        rs.append({'frame': i, 'error': 'decode'}); continue
                    rgb = sb.crop(frame)
                    cv2.imwrite(str(ROOT / f'crops/eval/{cid}_{phase}_{i:05d}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    raw = sb.read_crop(model, processor, rgb, ft.generate); parsed = sb.parse_reading(raw)
                    r = {'frame': i, 'raw': raw, 'parsed': parsed}
                    if phase == 'early' and parsed:
                        ans = sb.ask(model, processor, rgb, sb.MARKER_PROMPT, ft.generate)
                        r['marker_answer'] = ans; r['marker_row'] = sb.marker_row(ans, parsed['names'])
                    rs.append(r)
                cons = sb.consensus([r.get('parsed') for r in rs])
                ph[phase] = {'reads': rs, 'consensus': {k: v for k, v in cons.items() if k != 'serving_row'}}
            cap.release()
            mk = Counter(r.get('marker_row') for r in ph['early']['reads'] if r.get('marker_row'))
            top = mk.most_common(1)
            serving_row = top[0][0] if top and top[0][1] >= sb.MIN_AGREE else None
            before = ph['early']['consensus']['state']; after = ph['late']['consensus']['state']
            dec = sb.decide(tuple(before) if before else None, tuple(after) if after else None)
            reads['clips'][cid] = {'early': ph['early'], 'late': ph['late'], 'serving_row': serving_row, 'marker_votes': dict(mk),
                                   'decision': dec, 'seconds': round(time.perf_counter() - t0, 1)}
            print(cid, 'before', before, 'after', after, 'serve_row', serving_row, dec['status'], dec['winner_row'], flush=True)
    out_sb.write_text(json.dumps(reads, ensure_ascii=False, indent=1, default=list) + '\n')


if __name__ == '__main__':
    main()
