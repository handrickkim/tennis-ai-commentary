"""AF 독립 평가 추론 (GPU, 기존 어댑터 읽기만, 학습 없음). 정답 라벨 CSV·검수 메모를 읽지 않는다.
입력 = frame_manifest_af.json 의 프레임 + 기존 프롬프트 그대로. 구간 길이(분할 메타데이터)만 길이 기준 제약에 사용.

  python -B run_eval_af.py <system>
  system: base | v3_<fold> | F42 F43 F44 | H42 H43 H44
 1) 재현 검사: 기존 저장 출력이 있는 ZA 클립 2개를 같은 코드로 다시 생성 → 문자열 완전 일치해야 AF 진행
 2) AF 122포인트: 자유 생성(greedy, max_new_tokens 64)
    + v3·F: 길이 기준 제약 생성(constrained_gen.gen_constrained 그대로, 길이 > gate 면 finish_type ∈ 랠리 3종)
    + H  : B3(자기 예측 end_phase 그룹 안으로 finish_type 제한, hier.evaluate 와 동일)
출력: runs/<system>.jsonl, runs/<system>_meta.json (덮어쓰지 않음)
"""
from __future__ import annotations
import _thread, hashlib, json, os, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
sys.path.insert(0, str(EXP / 'hier-finish-20261125'))
import hier  # noqa: E402  (tv·c3·cg·PROMPT_H·GROUP 재사용, 파일 수정 없음)
c3, cg, tv = hier.c3, hier.cg, hier.tv
CFG = json.loads((HERE / 'config.json').read_text())
MAN = HERE / 'frame_manifest_af.json'
G = 2 ** 30


def sha(b): return hashlib.sha256(b).hexdigest()


def watchdog(tag):
    import torch
    st = {'max_reserved_gib': 0.0, 'tripped': False}
    def loop():
        while True:
            try: m = torch.cuda.max_memory_reserved(0)
            except Exception: m = 0  # noqa: E701
            st['max_reserved_gib'] = max(st['max_reserved_gib'], m / G)
            if m > 11 * G and not st['tripped']:
                st['tripped'] = True; print(f'!! 예약 메모리 {m / G:.2f} GiB > 11 GiB — 중단', flush=True); _thread.interrupt_main(); return
            time.sleep(0.05)
    threading.Thread(target=loop, daemon=True).start(); return st


def main(system):
    import torch
    from peft import PeftModel
    spec = CFG['systems'][system]
    out = HERE / 'runs' / f'{system}.jsonl'; meta_p = HERE / 'runs' / f'{system}_meta.json'
    if out.exists(): raise FileExistsError(out)
    assert sha(MAN.read_bytes()) == CFG['frame_manifest_sha256'], 'AF 프레임 manifest 변경됨'
    hier.gpu_free_or_exit(); torch.cuda.init(); wd = watchdog(system)
    c3.PROMPT = hier.PROMPT_H if spec['form'] == 'H' else hier.PROMPT_F
    mx = CFG['max_new_tokens']; processor = c3.ft.load_processor()
    base = c3.ft.load_base(training=False)
    if spec['adapter']:
        a = Path(spec['adapter']); assert sha((a / 'adapter_model.safetensors').read_bytes()) == spec['adapter_sha256'], '어댑터 변경됨'
        model = PeftModel.from_pretrained(base, str(a))
    else:
        model = base
    model.eval()
    # 1) 재현 검사
    rman = json.loads(Path(spec['repro']['manifest']).read_text())['clips']; rep = []
    for cid, stored in spec['repro']['clips'].items():
        b, _ = c3.encode(processor, rman[cid]); b = {k: v.to(0) for k, v in b.items()}
        text, _ = c3.ft.generate(model, processor, b, max_new_tokens=mx)
        rep.append({'clip': cid, 'stored': stored, 'now': text, 'equal': text == stored}); print('repro', rep[-1], flush=True)
    if not all(r['equal'] for r in rep):
        meta_p.parent.mkdir(exist_ok=True); meta_p.write_text(json.dumps({'system': system, 'repro': rep, 'status': 'repro_failed'}, ensure_ascii=False, indent=1))
        raise SystemExit('재현 검사 실패 — AF 추론 안 함')
    # 2) AF
    clips = json.loads(MAN.read_text())['clips']; recs = []; t0 = time.time()
    for pid, clip in clips.items():
        b, info = c3.encode(processor, clip); b = {k: v.to(0) for k, v in b.items()}
        free, st = c3.ft.generate(model, processor, b, max_new_tokens=mx)
        rec = {'point_id': pid, 'duration_seconds': clip['duration_seconds'], 'frames': len(clip['frames']), 'video_tokens': info['video_tokens'],
               'free': free, 'free_stats': {k: st[k] for k in ('generated_tokens', 'ended_with_eos', 'reached_token_limit')}}
        if spec['form'] == 'H':
            _, p = c3.parse(free); ph = (p or {}).get('end_phase')
            rec['pred_phase'] = ph if ph in hier.GROUP else None
            if ph in hier.GROUP:
                rec['constrained'], cst = cg.gen_constrained(model, processor, b, hier.GROUP[ph], mx); rec['constrained_stats'] = cst
            else:
                rec['constrained'] = None; rec['note'] = 'end_phase 없음/무효 — B3 불가(무효로 집계)'
        else:
            gate = spec['gate_seconds']; rec['gated'] = clip['duration_seconds'] > gate
            if rec['gated']:
                rec['constrained'], cst = cg.gen_constrained(model, processor, b, cg.RALLY, mx); rec['constrained_stats'] = cst
            else:
                rec['constrained'] = free
        recs.append(rec); print(pid, free, '|', rec['constrained'], flush=True)
    out.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in recs))
    meta_p.write_text(json.dumps({'system': system, 'spec': spec, 'repro': rep, 'n': len(recs), 'seconds': round(time.time() - t0, 1),
                                  'max_reserved_gib': round(wd['max_reserved_gib'], 3), 'watchdog_tripped': wd['tripped'],
                                  'output_sha256': sha(out.read_bytes()), 'status': 'success'}, ensure_ascii=False, indent=1))
    print('DONE', system, len(recs), round(time.time() - t0), 's', round(wd['max_reserved_gib'], 2), 'GiB', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
