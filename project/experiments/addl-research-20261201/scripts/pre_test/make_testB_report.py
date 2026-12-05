"""test-B 최종 1회 평가 보고서 생성(CPU, 읽기만). 결과 파일의 수치를 그대로 옮긴다. 있으면 거부.
입력: results/compare_testB_final.json, results/pre_test/policy_testB_{B_s42_e2,r1_e2}.json, FINAL_SELECTION.json, TESTB_EXPOSURE_NOTE_1203.md
출력: results/pre_test/TESTB_FINAL_REPORT.md"""
import json
from pathlib import Path
A = Path(__file__).resolve().parents[2]; P = A / 'results/pre_test'; OUT = P / 'TESTB_FINAL_REPORT.md'
if OUT.exists(): raise SystemExit('보고서 이미 있음 — 덮어쓰지 않음')
cmp = json.loads((A / 'results/compare_testB_final.json').read_text()); fs = json.loads((P / 'FINAL_SELECTION.json').read_text())
pol = {k: json.loads((P / f'policy_testB_{k}.json').read_text()) for k in ('B_s42_e2', 'r1_e2')}
M = cmp['metrics']; f = lambda x: '-' if x is None else (f'{x:.4f}' if isinstance(x, float) else str(x))
rows = [('득점자 Macro-F1(역할)', 'winner_macro_f1'), ('득점자 Accuracy', 'winner_acc'), ('서버 식별', 'server_acc'), ('종료 국면', 'end_phase_acc'), ('타구 수 정확', 'shot_exact'),
        ('타구 수 ±1', 'shot_within1'), ('마지막 타구 Macro-F1', 'last_shot_macro_f1'), ('5항목 전부', 'all_5_fields'), ('파싱 실패율', 'parse_failure_rate'), ('예측 서버득점률', 'pred_server_win_rate')]
md = ['# test-B 최종 1회 평가 보고서', '',
      f"- 공식 최종 모델: **{fs['model_name']}** (`{fs['system']}`), 사용자 승인 {fs['approved_at']}. 기준 비교: r1_e2(A_s42_e2).",
      f"- 평가셋: test-B {cmp['n_clips']}클립, {cmp['n_matches']}경기(TennisVL test 분할). PROMPT5, variable16, greedy 64. **1회 실행**이며 재평가하지 않는다.",
      '- 이 결과는 모델 재선정, 추가 학습, 프롬프트 수정, 해설 정책 결정에 쓰지 않는다. val-B는 선정용이었고, 독립 성능은 이 결과로만 말한다.', '',
      '## ⚠ test-B 정보 노출 가능성 (`TESTB_EXPOSURE_NOTE_1203.md`)',
      '- 12-03 약 11:50–12:00에 TennisVL test 분할 파일에서 한 포인트의 기술형 주석 발췌(Sinner 포핸드 위너, Alcaraz 실점, 전사 문장 1개)가 화면에 출력됐다. clip_id는 출력되지 않았다.',
      '- 같은 경기(`20250907-M-US_Open-F-Jannik_Sinner-Carlos_Alcaraz`)가 test-B에 20클립 포함돼 있다. 노출된 포인트가 test-B에 속하는지는 **미확인**이다(확인하려면 test 데이터를 더 읽어야 해서 확인하지 않음).',
      '- 최악의 경우 test-B 1클립의 득점자와 마지막 타구가 노출된 것이다. 노출 시점에 모델, 학습 설정, 선정 규칙, 해설 정책, G1·G2 설정은 이미 고정돼 있었고, 노출 내용은 어디에도 쓰지 않았다. 표본은 바꾸지 않았다.', '',
      '## 1. 경기 정보 인식 (5항목)', '', '| 지표 | ' + ' | '.join(M) + ' |', '|' + '---|' * (len(M) + 1)]
for lab, k in rows: md.append(f'| {lab} | ' + ' | '.join(f(M[s].get(k)) for s in M) + ' |')
md.append('| v2 해설 서술 사실 모두 정답 | ' + ' | '.join(f(M[s]['commentary_v2']['all_stated_facts_correct']) for s in M) + ' |')
for s in M:
    v = M[s].get('vs_ref')
    if v: md.append(f'\n- {s} − r1_e2: {json.dumps(v, ensure_ascii=False)}')
md += ['', '## 2. 해설 정책 P0(기존 v2) 대 P1(타구 수 생략) — 같은 예측', '', '| 모델 | 정책 | 해설 사실 정확도 | 치명 오류율 | 정보 제공률 | 해설 제공률 |', '|---|---|---|---|---|---|']
for k, d in pol.items():
    for p, v in d['point'].items(): md.append(f"| {k} | {p} | {v['해설 사실 정확도']} | {v['치명 오류율']} | {v['정보 제공률']} | {v['해설 제공률']} |")
for k, d in pol.items(): md.append(f"\n- {k} P1−P0 차(경기 군집 95% CI): {json.dumps(d['diff_P1_minus_P0'], ensure_ascii=False)}")
md += ['', '- P1의 사실 정확도 향상은 **말하는 정보를 줄인 효과**다(정보 제공률 감소와 함께 읽는다). 모델 인식 성능 개선이 아니다.',
       '- 서비스 코드는 P0 그대로다. P1 적용은 별도 승인 사항이다.', '',
       '## 3. 해석 한계', '- seed 1개 모델의 1회 평가다. 두 seed로 안정성을 주장하지 않는다.', '- test-B 정답은 TennisVL 원시 메타에서 자동 변환한 것이다(11-27 기존 분석에서 기술형 주석과 비교한 일치율: 서버 100%, 득점자 92.4%, 타구 수 85%).',
       '- 노출 가능성(위)이 있으나 영향 범위는 최대 1클립이다.', '', f"출처: `results/compare_testB_final.{{json,csv,md}}`, `results/pre_test/policy_testB_*.json`, `testB/results/eval/`"]
OUT.write_text('\n'.join(md)); print('\n'.join(md))
