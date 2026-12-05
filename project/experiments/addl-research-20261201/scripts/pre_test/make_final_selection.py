"""공식 최종 모델 선정 문서 작성(CPU, 읽기만 + 새 파일 3개). PROTOCOL.md §4 판정은 service_fit_analysis.py 가 compare_models.py 결과로 이미 계산한 값(official)을 그대로 옮긴다.
usage: make_final_selection.py            → results/pre_test/FINAL_SELECTION.{md,json}, FINAL_SELECTION.sha256  (이미 있으면 거부)
- 필수 실험(D_s43_e1 포함) 모두 '완료'(service_fit.json final=true)일 때만 작성. 아니면 종료.
- approved_by_user = false 로 쓴다 → run_testB_final.py 가 거부(test-B 개봉·GPU 평가는 보고 확인 후 별도 승인). 승인 시 이 두 필드만 기록.
- 탐색 연구(L1·G0·B·D 결합·생략 정책 분석)는 선정 근거에 넣지 않는다. test-B 결과로 재선정하지 않는다."""
import hashlib, json, sys, time
from pathlib import Path
A = Path(__file__).resolve().parents[2]; X = A.parent; OUT = A / 'results/pre_test'
J, M, H = OUT / 'FINAL_SELECTION.json', OUT / 'FINAL_SELECTION.md', OUT / 'FINAL_SELECTION.sha256'
if any(p.exists() for p in (J, M, H)): raise SystemExit('FINAL_SELECTION 이미 있음 — 덮어쓰지 않음')
SF = json.loads((A / 'results/service_fit/valB/service_fit.json').read_text())
if not SF['final'] or SF['missing_required']: raise SystemExit(f"필수 실험 미완료 {SF['missing_required']} — 선정 보류")
O = SF['official']; sel = O['selected']
RUN = {'A_s42': 'r1', 'A_s43': 'aprime_s43'}
def system(name):
    exp, seed, ck = name.split('_'); tag = RUN.get(f'{exp}_{seed}', f'{exp}_{seed}')
    return f"{tag}/{'epoch' + ck[1:] if ck.startswith('e') else 'step' + ck[1:]}"
ADIR = {'r1': X / 'tennisvl-qlora-20261128/runs/r1', 'aprime_s43': A / 'aprime/runs/aprime_s43'}
def adapter_dir(sys_):
    tag, ck = sys_.split('/'); return ADIR.get(tag, A / tag[0] / 'runs' / tag) / 'adapters' / ck
S = system(sel); AD = adapter_dir(S)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
FILES = [AD / 'adapter_model.safetensors', AD / 'adapter_config.json',
         X / 'tennisvl-qlora-20261128/scripts/evaluate.py', X / 'tennisvl-qlora-20261128/scripts/train.py',
         X / 'multimodal-core3-20261122/core3_fold.py', X / 'finetune-20261121-d9de859ba5/common.py',
         X / 'commentary-bridge-tvl-20261128/bridge.py', X / 'tennisvl-commentary-bridge-v2-20261128/bridge_v2.py',
         A / 'scripts/pre_test/commentary_policy_eval.py', A / 'results/pre_test/COMMENTARY_POLICY_FREEZE.md',
         A / 'scripts/pre_test/run_testB_final.py', A / 'scripts/compare_models.py', A / 'protocol/PROTOCOL.md',
         A / 'protocol/test_B_ids.jsonl', A / 'pool/data/frame_manifest.json']
sys.path.insert(0, str(X / 'finetune-20261121-d9de859ba5'))
src = (X / 'finetune-20261121-d9de859ba5/common.py').read_text()
rev = next((l.split('=', 1)[1].strip().strip("'\"") for l in src.splitlines() if l.startswith('REVISION')), None)
rank = SF['ranks']['서비스(기본)']; svc_top = min(rank, key=rank.get)
rec = {'system': S, 'model_name': sel, 'approved_by_user': False, 'approved_at': None, 'test_B_opened': False,
       'selected_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'rule': 'PROTOCOL.md §4 (val-B 득점자 Macro-F1, 허용 범위, 개선 조건, 동점 규칙)', 'reason': O['reason'],
       'threshold': O['threshold'], 'reference': SF['ref'], 'base_model': {'id': 'Qwen/Qwen3-VL-4B-Instruct', 'revision': rev, 'quantization': 'NF4 double quant, bf16 compute (QLoRA r16 α32)'},
       'inference': {'prompt': 'PROMPT5 (train.PROMPT5)', 'frames': 'variable16 (frame_manifest)', 'decoding': 'greedy, max_new_tokens=64', 'commentary': 'bridge_v2 배포 설정(포/백 uncertain)'},
       'candidates': O['per_model'], 'service_score_rank(탐색, 선정 근거 아님)': rank, 'service_top(탐색)': svc_top,
       'exploratory_excluded': ['L1(학습률 일정)', 'G0(영상 의존성)', 'B·D 결합', '해설 생략 정책 분석', '분석 전용 중간 체크포인트(@step)', 'C(건너뜀)'],
       'no_reselection_on_test_B': True, 'sha256': {str(p.relative_to(X)): sha(p) for p in FILES}}
J.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
L = [f'# 공식 최종 모델 선정 (val-B 680, PROTOCOL.md §4) — {rec["selected_at"]}', '',
     f'- **선정: {sel}** (`{S}`) — {O["reason"]}. 기준 {SF["ref"]}, 개선 임계(MF1 차) {O["threshold"]:.4f}.',
     '- test-B 미개봉. `approved_by_user=false`이므로 run_testB_final.py가 거부한다. test-B 개봉과 GPU 평가는 별도 승인 뒤에 한다. test-B 결과로 재선정하지 않는다.',
     '- 탐색 연구(L1, G0, B·D 결합, 해설 생략 정책 분석, 중간 체크포인트, C 건너뜀)는 선정 근거가 아니다.', '',
     '## 후보별 판정', '', '| 후보 | 득점자 MF1 | 기준 대비 | 95% CI | McNemar p | 허용 범위 | 개선 인정 | 선정·탈락 근거 |', '|---|---|---|---|---|---|---|---|']
for o in O['per_model']:
    why = []
    if o['model'] == SF['ref']: why.append('기준 모델')
    if o['diff_vs_ref'] <= O['threshold'] and o['model'] != SF['ref']: why.append(f"차이 {o['diff_vs_ref']:+.3f} ≤ 임계 {O['threshold']:.3f}")
    ci = o.get('ci95(compare_models)')
    if ci and ci[0] <= 0 and o['model'] != SF['ref']: why.append(f'CI 하한 {ci[0]} ≤ 0')
    if not o['tolerance_pass']: why.append('허용 범위 위반: ' + ', '.join(o['tolerance_fail']))
    if o['model'] == sel: why = ['**선정**: ' + O['reason']]
    elif o['official_improvement']: why.append('개선 인정이나 MF1 더 낮음/동점 규칙')
    L.append(f"| {o['model']} | {o['winner_macro_f1']:.3f} | {o['diff_vs_ref']:+.3f} | {ci or '-'} | {'-' if o.get('mcnemar_p') is None else o['mcnemar_p']} | {'통과' if o['tolerance_pass'] else '위반'} | {'예' if o['official_improvement'] else '아니오'} | {'; '.join(why) or '-'} |")
L += ['', '## 서비스 적합성 점수와 비교 (탐색, 선정 근거 아님)', '',
      f"- 기본 가중 서비스 점수 순위: " + ', '.join(f'{k} {v}' for k, v in sorted(rank.items(), key=lambda x: x[1])),
      f"- 서비스 점수 1위 {svc_top}, 공식 선정 {sel} → {'같다' if svc_top == sel else '**다르다**. 공식 규칙은 득점자 MF1과 허용 범위만 보지만, 서비스 점수는 마지막 타구, 5항목, 해설도 함께 반영한다. 공식 선정을 따른다.'}",
      '', '## 고정 설정과 해시', '', f"- 기반 모델 Qwen/Qwen3-VL-4B-Instruct revision `{rev}`, NF4. PROMPT5, variable16, greedy 64, bridge_v2 배포 설정.",
      '- sha256: `FINAL_SELECTION.json`의 `sha256` 항목과 `FINAL_SELECTION.sha256` (`sha256sum -c`로 확인할 수 있다).']
M.write_text('\n'.join(L) + '\n')
H.write_text(''.join(f'{sha(p)}  {p}\n' for p in FILES + [J, M]))
print('\n'.join(L))
