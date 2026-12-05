"""발표용 '저장 결과 재현' 화면(정적 HTML, CPU, 읽기만). 실시간 추론이 아니라 저장된 실제 추론 결과를 보여 준다(모든 화면 상단에 배너).
출력: presentation_1203/screens_1204/
- m1_answers.html: M1 G2 실제 답변(8클립 × Q0–Q5) + 정답. 판정용이 아니다(판정은 qa/RATING_CLIPS.md).
- za_cases.html / af_cases.html: 전체 경기 처리 결과에서 성공·실패 사례(분할 구간, 입력 프레임, 모델 JSON 원문, 정답, 해설).
방송 영상·프레임은 로컬 상대 경로로만 연결한다(외부 배포 금지)."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import html, json, os
from pathlib import Path
A = Path(__file__).resolve().parents[2]; O = A / 'presentation_1203/screens_1204'; O.mkdir(parents=True, exist_ok=True)
R = A / 'service_1204/results'; WEBJ = Path((_WS + '/tennis-commentary/inference-web-20261201/final_test_1204/jobs'))
e = lambda x: html.escape(str(x))
CSS = ('<style>body{font-family:sans-serif;margin:24px;max-width:1300px}.ban{background:#fde68a;padding:8px;font-weight:bold}'
       'td,th{border:1px solid #ccc;padding:6px;vertical-align:top}table{border-collapse:collapse}.ok{color:#166534}.bad{color:#b91c1c}img{height:90px;margin:1px}</style>')
rel = lambda p: os.path.relpath(p, O)


def page(name, title, banner, body):
    (O / name).write_text(f'<!DOCTYPE html><html lang=ko><meta charset=utf-8><title>{e(title)}</title>{CSS}<div class=ban>{e(banner)}</div><h1>{e(title)}</h1>{body}</html>')


# M1 답변
qc = json.loads((A / 'presentation_1203/qa/qa_clips.json').read_text())['clips']; qq = {q['id']: q for q in json.loads((A / 'presentation_1203/qa/qa_questions.json').read_text())['questions']}
m1 = [json.loads(l) for l in open(A / 'M1/results/qa_outputs_m1.jsonl')]; meta = json.loads((A / 'M1/results/gen_meta.json').read_text())
b = []
for i, c in enumerate(qc, 1):
    b.append(f"<h2>클립 {i}</h2><p>정답: {e(json.dumps(c['gold'], ensure_ascii=False))}</p><table><tr><th>질문</th><th>M1 답변(원문)</th><th>토큰 / 한도 도달</th></tr>")
    for r in [r for r in m1 if r['clip_id'] == c['clip_id']]:
        q = qq[r['question']]; b.append(f"<tr><td>{e(r['question'])}<br><small>{e(q['prompt'] if q['prompt'] != '@PROMPT5' else 'PROMPT5(JSON)')}</small></td><td>{e(r['output'])}</td><td>{r['generated_tokens']} / {r['reached_token_limit']}</td></tr>")
    b.append('</table>')
page('m1_answers.html', 'M1 멀티태스크 모델의 실제 답변(G2 같은 질문)', f"저장된 실제 생성 결과의 재현 화면 — 실시간 추론 아님(생성 {meta['at']}, M1/results/qa_outputs_m1.jsonl). M1은 음성 결과이며 서비스에 쓰지 않는다. 방송 영상 외부 배포 금지.", ''.join(b))


def cases(which, title, banner):
    ev = json.loads((R / f'eval_{which}.json').read_text()); b = []
    for s, S in ev['sets'].items():
        if 'error' in S: b.append(f'<h2>{e(s)}: {e(S["error"])}</h2>'); continue
        rows = [r for r in S['rows'] if r['status'] == 'ok']
        good = [r for r in rows if r['judge']['sev'] == 'none'][:3]; bad = [r for r in rows if r['judge']['sev'] == 'critical'][:3]
        fails = [r for r in S['rows'] if r['status'] != 'ok']
        b.append(f"<h2>{e(s)} — 분할 F1 {S['seg@0.5']['f1']} (검출 {S['seg@0.5']['detections_evaluated']}, 정답 {S['gold']}, 누락 {len(S['seg@0.5']['missed_gold'])}, 초과 {len(S['unmatched_detections@0.5'])})</h2>")
        for lab, L in (('성공 사례(해설 사실 모두 정답)', good), ('실패 사례(서버·득점자 오류 = 치명)', bad)):
            b.append(f'<h3>{lab}</h3><table><tr><th>포인트</th><th>입력 프레임</th><th>모델 JSON</th><th>정답</th><th>해설(P0)</th></tr>')
            for r in L:
                fr = sorted((WEBJ / 'ffd71f540b45' / 'frames').glob(f"{r['point_id']}_r*/*.png")) if which == 'za' else sorted((A / f'service_1204/af/{s}/frames').glob(f"{r['point_id']}_r*/*.png"))
                imgs = ''.join(f'<img src="{e(rel(p))}">' for p in fr[::2])
                pm = ''.join(f"<div class={'ok' if r.get(k + '_ok') else 'bad'}>{e(k)}: {e(r['pred'].get(k))}</div>" for k in r['gold'] if r['gold'][k] is not None)
                b.append(f"<tr><td>{e(r['point_id'])}<br>tIoU {r['tiou']}</td><td>{imgs}</td><td>{pm}</td><td>{e(json.dumps(r['gold'], ensure_ascii=False))}</td><td>{e(r['commentary'])}</td></tr>")
            b.append('</table>')
        if fails: b.append(f"<h3>분석 실패 {len(fails)}</h3><pre>{e(json.dumps(fails, ensure_ascii=False, indent=1))}</pre>")
    page(f'{which}_cases.html', title, banner, ''.join(b))


for w, t, bn in (('za', 'ZA 1세트 전체 처리 — 성공·실패 사례', '저장 결과 재현 화면 — 12-04 웹 리허설(8783, 실제 B_s42_e2 추론)에서 저장된 결과. 실시간 추론 아님. 분할 정답은 순환(개발용). 방송 영상 외부 배포 금지.'),
                 ('af', 'AF 외부 보조 평가 — 성공·실패 사례', '저장 결과 재현 화면 — 12-04 AF 오프라인 1회(실제 B_s42_e2 추론)에서 저장된 결과. 실시간 추론 아님. AF는 완전한 독립 데이터가 아님. 방송 영상 외부 배포 금지.')):
    if (R / f'eval_{w}.json').exists(): cases(w, t, bn)
print(sorted(p.name for p in O.glob('*.html')))
