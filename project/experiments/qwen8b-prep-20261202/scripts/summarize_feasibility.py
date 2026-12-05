"""8B 실행 가능성 시험 결과 요약(CPU 전용). 4B 값은 기존 기록에서만 읽는다(새 GPU 작업 없음).
출력: results/FEASIBILITY_8B_REPORT.md, results/feasibility_summary.json
주의: 3클립은 r1 학습 데이터 → 인식 성능·일반화 비교 목적이 아니다(하드웨어·기술적 실행 가능성만)."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import json, re, struct
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; X = HERE.parent; WEB = X.parent / 'inference-web-20261201/logs'
HUB = Path((_WS + '/.cache/tennis-vlm/huggingface/hub'))
SNAP = {'4B': HUB / 'models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17',
        '8B': HUB / 'models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'}
STEPS = {'A(r1, 2ep)': 1558, 'B(2ep)': 3222, 'C(2ep)': 4770, 'D(1ep)': 5309}
rj = lambda p: json.loads(Path(p).read_text()) if Path(p).exists() else None


def params(snap):   # safetensors 헤더만 읽어 원소 수 합산(가중치 본문은 읽지 않음)
    tot = vis = 0; size = 0
    for f in sorted(snap.glob('*.safetensors')):
        size += f.resolve().stat().st_size
        with open(f, 'rb') as h:
            n = struct.unpack('<Q', h.read(8))[0]; hd = json.loads(h.read(n))
        for k, v in hd.items():
            if k == '__metadata__': continue
            m = 1
            for d in v['shape']: m *= d
            tot += m; vis += m if '.visual.' in k or k.startswith('visual.') else 0
    return {'total_b': round(tot / 1e9, 2), 'visual_b': round(vis / 1e9, 2), 'language_b': round((tot - vis) / 1e9, 2), 'weights_gb': round(size / 1e9, 2)}


def smi_peak(p):
    if not Path(p).exists(): return None
    v = [int(x.split()[1]) for x in Path(p).read_text().splitlines() if len(x.split()) == 2 and x.split()[1].isdigit()]
    return max(v) if v else None


def mean(x): return round(sum(x) / len(x), 2) if x else None


def main():
    S = {k: params(v) for k, v in SNAP.items()}
    inf = rj(HERE / 'results/infer_8b.json'); tr = rj(HERE / 'results/train_probe_8b.json')
    b42 = [json.loads(l) for l in (X / 'addl-research-20261201/B/runs/B_s42/steps.jsonl').read_text().splitlines() if l.strip()]
    st4 = [json.loads(l) for l in (WEB / 'server_8782_qwen.log').read_text().splitlines() if l.startswith('{"qwen_stats"')]
    ld4 = next(x for x in st4 if x['qwen_stats'] == 'model_loaded'); pr4 = [x for x in st4 if x['qwen_stats'] == 'predict'][-3:]
    four = {'mode': '미세조정 어댑터(r1 epoch2) 웹 통합 시험 12-02 04:28', 'load_s': ld4['load_seconds'], 'infer_mean_s': mean([x['seconds'] for x in pr4]),
            'infer_peak_reserved_gib': max(x['peak_reserved_gib'] for x in pr4), 'infer_smi_mib': smi_peak(WEB / 'gpu_mem_integration_1202.txt'), 'parsed': '3/3',
            'train_step_s': mean([x['seconds'] for x in b42]), 'train_peak_reserved_gib': max(x['peak_reserved_gib'] for x in b42), 'train_src': 'B_s42 steps.jsonl 3222 step 평균'}
    eight = {'mode': '제로샷(어댑터 없음)'}
    if inf:
        c = inf['clips']; eight.update({'load_s': inf['load_seconds'], 'infer_mean_s': mean([x['infer_seconds'] for x in c]), 'infer_each_s': [x['infer_seconds'] for x in c],
                                       'infer_peak_reserved_gib': inf['peak_reserved_gib'], 'infer_peak_allocated_gib': inf['peak_allocated_gib'], 'reserved_after_load_gib': inf['reserved_after_load_gib'],
                                       'infer_smi_mib': smi_peak(HERE / 'logs/gpu_mem_infer_8b.txt'), 'parsed': f"{sum(x['parsed'] for x in c)}/{len(c)}",
                                       'commentary': f"{sum(bool(x['commentary']['text']) for x in c)}/{len(c)}", 'watchdog_infer': inf['watchdog_tripped']})
    if tr:
        s = tr.get('steps', []); later = [x['seconds'] for x in s[1:]]
        eight.update({'train_status': tr['status'], 'train_fail_phase': tr['phase'] if tr['status'] != 'success' else None, 'train_error_type': tr.get('error_type'),
                      'train_steps_done': len(s), 'train_losses': [x['loss'] for x in s], 'train_step_s_all': [x['seconds'] for x in s], 'train_step_s': mean(later) if later else None,
                      'train_peak_reserved_gib': tr.get('peak_reserved_gib'), 'train_peak_allocated_gib': tr.get('peak_allocated_gib'), 'train_smi_mib': smi_peak(HERE / 'logs/gpu_mem_train_8b.txt'),
                      'reload': tr.get('reload'), 'lora_checks': tr.get('lora_checks'), 'watchdog_train': tr.get('watchdog_tripped')})
    est = {k: {'4B_h': round(n * four['train_step_s'] / 3600, 1), '8B_h': round(n * eight['train_step_s'] / 3600, 1) if eight.get('train_step_s') else None} for k, n in STEPS.items()}
    out = {'params': S, '4B': four, '8B': eight, 'train_time_estimate': est,
           'notes': ['3클립은 r1 학습 데이터 — 정확도·일반화 비교 아님', '4B=미세조정 어댑터, 8B=제로샷 → 차이를 모델 규모 효과로 해석 금지',
                     '8B step 시간은 step2-5(무작위 16클립) 평균; step1 은 16프레임 최악 조건', '4B step 시간은 B_s42 전체 평균(자연 프레임 분포)']}
    (HERE / 'results').mkdir(exist_ok=True); (HERE / 'results/feasibility_summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    g = lambda d, k: '—' if d.get(k) is None else d[k]
    ok_inf = bool(inf) and not inf['watchdog_tripped'] and all(x['parsed'] for x in inf['clips'])
    ok_tr = bool(tr) and tr['status'] == 'success'
    tr_cell = '예' if ok_tr else ('미실행' if not tr else f"아니오 — {tr['phase']} ({tr.get('error_type', '')})")
    L = ['# Qwen3-VL 4B vs 8B 실행 가능성 (RTX 4070 12 GB, 11 GiB 자동 중단)', '',
         '하드웨어·기술적 실행 가능성 시험이다. 3클립 결과로 인식 성능·일반화 우열을 주장하지 않는다.', '',
         '| 항목 | 4B (기존 기록) | 8B (12-02 시험) |', '|---|---|---|',
         f"| 파라미터(전체 / 시각 / 언어) | {S['4B']['total_b']}B / {S['4B']['visual_b']}B / {S['4B']['language_b']}B | {S['8B']['total_b']}B / {S['8B']['visual_b']}B / {S['8B']['language_b']}B |",
         f"| 원본 가중치 용량 | {S['4B']['weights_gb']} GB | {S['8B']['weights_gb']} GB |",
         f"| 추론 가능 | 예 | {'예' if ok_inf else '아니오/확인 필요'} |",
         f"| QLoRA 학습 가능(≤11 GiB) | 예 | {tr_cell} |",
         f"| 추론 GPU 메모리(PyTorch 예약 최대 / nvidia-smi 최대) | {four['infer_peak_reserved_gib']} GiB / {four['infer_smi_mib']} MiB | {g(eight, 'infer_peak_reserved_gib')} GiB / {g(eight, 'infer_smi_mib')} MiB |",
         f"| 학습 GPU 메모리(예약 최대 / nvidia-smi 최대) | {four['train_peak_reserved_gib']} GiB / — | {g(eight, 'train_peak_reserved_gib')} GiB / {g(eight, 'train_smi_mib')} MiB |",
         f"| 모델 로딩 시간 | {four['load_s']} s | {g(eight, 'load_s')} s |",
         f"| 평균 추론 시간(클립당) | {four['infer_mean_s']} s | {g(eight, 'infer_mean_s')} s |",
         f"| optimizer step 당 학습 시간 | {four['train_step_s']} s | {g(eight, 'train_step_s')} s |",
         f"| JSON 파싱 성공 | {four['parsed']} | {g(eight, 'parsed')} |",
         '', '동일 데이터 규모 예상 학습 시간(step 수 × step 시간, 데이터 로딩 겹침 가정):', '', '| 설정 | step | 4B | 8B |', '|---|---|---|---|']
    L += [f"| {k} | {STEPS[k]} | {v['4B_h']} h | {'—' if v['8B_h'] is None else str(v['8B_h']) + ' h'} |" for k, v in est.items()]
    L += ['', '조건 차이: 4B 추론 = 미세조정 어댑터(웹 경로), 8B = 제로샷(같은 프레임·PROMPT5·greedy 64토큰·c3.parse·v2). 크기 효과로 해석 금지.',
          '8B 학습 step 시간은 step2–5(무작위 16클립) 평균, step1 은 16프레임 4개(최악 메모리). 4B 는 B_s42 전체 평균.', '']
    if tr: L += ['8B 학습 step 기록: ' + json.dumps(tr.get('steps', []), ensure_ascii=False), '', f"8B 학습 상태: {tr['status']} / 단계 {tr['phase']} / {tr.get('error_type', '')}", '']
    (HERE / 'results/FEASIBILITY_8B_REPORT.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
