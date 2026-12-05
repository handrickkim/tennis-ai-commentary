"""ext_eval.py CPU 시험(인공 라벨·도구 시험 영상만, scratch 폴더에만 씀, 모델 추론 없음). usage: test_ext_eval.py <scratch>"""
import csv, json, os, shutil, subprocess, sys
from pathlib import Path
S = Path(__file__).resolve().parent; A = S.parent; P = A.parents[1]; TOOL = P / 'ext-label-tool-20261201'; PY = sys.executable
sys.dont_write_bytecode = True; sys.path.insert(0, str(TOOL)); sys.path.insert(0, str(S))
from ext_store import ExtLabelStore  # noqa: E402
work = Path(sys.argv[1]).resolve(); proj = work / 'ext_proj'
if proj.exists():
    for p in proj.rglob('*'): os.chmod(p, 0o700)
    shutil.rmtree(proj)
work.mkdir(parents=True, exist_ok=True); res = []
def check(n, c, info=''): res.append((n, bool(c))); print(('PASS ' if c else 'FAIL ') + n + ('' if c else f' — {info}'), flush=True)
run = lambda *a: subprocess.run([PY, '-I', '-B', *map(str, a)], capture_output=True, text=True)
EE = S / 'ext_eval.py'

run(TOOL / 'tests/make_tooltest_config.py', work / 'src.json', 10)
r = run(TOOL / 'build_manifest.py', '--config', work / 'src.json', '--project', proj, '--test-allow-known-videos'); check('시험 목록 고정', r.returncode == 0, r.stderr[-300:])
r = run(EE, 'frames', '--project', proj); check('봉인 전 프레임 추출 거부', r.returncode != 0 and '봉인되지 않은' in r.stdout + r.stderr)
s = ExtLabelStore(proj); base = {'round': 'r1', 'base_revision': 0, 'server': '아래쪽', 'point_winner': '아래쪽', 'shot_count': '5', 'last_shot': '포핸드',
                                  'end_phase': '랠리 종료', 'certainty': '확실', 'reasons': [], 'reviewer': '시험', 'note': ''}
special = {0: {'certainty': '판단불가', 'reasons': ['리플레이·화면 전환'], 'server': '판단불가', 'point_winner': '판단불가', 'shot_count': '판단불가', 'last_shot': '판단불가', 'end_phase': '판단불가'},
           1: {'last_shot': '지원 안 함'}, 2: {'certainty': '불확실', 'reasons': ['타구 수 불확실'], 'shot_count': '판단불가'}, 3: {'shot_count': '15'},
           4: {'point_winner': '위쪽'}, 5: {'shot_count': '1', 'last_shot': '서브', 'end_phase': '서브 종료'}}
for i, p in enumerate(s.order):
    s.save(p, {**base, **special.get(i, {}), 'point_id': p})
for p in s.recheck:
    s.save(p, {**base, 'point_id': p, 'round': 'r2', 'reviewer': '시험2'})
r = run(TOOL / 'agreement.py', '--project', proj, '--freeze'); r2 = run(TOOL / 'seal.py', '--project', proj); check('인공 라벨 일치도 고정·봉인', r.returncode == 0 and r2.returncode == 0, (r.stderr + r2.stderr)[-300:])
r = run(EE, 'rows', '--data', 'ext', '--project', proj); check('프레임 추출 전 rows 는 조용히 진행하지 않음', r.returncode != 0)
r = run(EE, 'frames', '--project', proj); check('봉인 후 프레임 추출 15포인트', r.returncode == 0 and '"extracted_points": 15' in r.stdout, (r.stdout + r.stderr)[-500:])
man = json.loads((proj / 'eval/frame_manifest.json').read_text())['clips']; pts = {p['point_id']: p for p in json.loads((proj / 'manifest/points.json').read_text())['points']}
def nexp(T): return min(8 if T <= 5 else 12 if T <= 10 else 16, 16)
okn = all(len(m['frames']) == nexp((pts[k]['end_seconds'] - pts[k]['start_seconds'])) or abs(len(m['frames']) - nexp(pts[k]['end_seconds'] - pts[k]['start_seconds'])) <= 1 for k, m in man.items())
okt = all(pts[k]['start_seconds'] - 0.05 <= m['frames'][0]['time_seconds'] and m['frames'][-1]['time_seconds'] <= pts[k]['end_seconds'] + 0.05 for k, m in man.items())
check('프레임 수 = variable16 규칙(8/12/16)', okn); check('프레임 시각이 포인트 구간 안', okt)
r = run(EE, 'frames', '--project', proj); check('프레임 재추출(덮어쓰기) 거부', r.returncode != 0)
r = run(EE, 'rows', '--data', 'ext', '--project', proj); d = json.loads(r.stdout) if r.returncode == 0 else {}
check('포인트 제외 = 판단불가 1개(사유 기록)', d.get('points') == 14 and len(d.get('excluded_points', [])) == 1 and d['excluded_points'][0]['reasons'] == '리플레이·화면 전환', str(d)[:300])
check('항목 제외: 마지막 타구 지원 안 함 1 · 타구 수 판단불가 1', d.get('field_excluded', {}).get('last_shot') == {'지원 안 함(포·백 구분 없는 타구)': 1} and d['field_excluded']['shot_count'] == {'판단불가': 1}, str(d.get('field_excluded')))
r = run(EE, 'rows', '--data', 'ext', '--project', proj, '--certain-only'); d2 = json.loads(r.stdout) if r.returncode == 0 else {}
check('민감도(확실만) = 13포인트', d2.get('points') == 13)
# 인공 예측: (1) 정답 복사 (2) 항상 서버 득점·포핸드 (3) 하나 누락
sys.argv = ['x']; import ext_eval as X  # noqa: E402
rows, dropped = X.rows_ext(proj)
lab = {r['point_id']: r for r in csv.DictReader(open(proj / 'sealed/labels_r1.csv', encoding='utf-8-sig'))}
oracle = [{'id': r['id'], 'parsed': True, 'pred': {**{f: r['gold'][f] for f in X.FIELDS}, 'shot_count': int(lab[r['id']]['shot_count']) if lab[r['id']]['shot_count'].isdigit() else 3}} for r in rows]
(work / 'oracle.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in oracle))
r = run(EE, 'score', '--data', 'ext', '--project', proj, '--pred', work / 'oracle.jsonl', '--out', work / 'oracle_score.json'); M = json.loads((work / 'oracle_score.json').read_text()) if r.returncode == 0 else {}
check('정답 복사 예측 → 평가 항목 정확도 1.0(타구 수 15→12+ 묶음 반영)', M and all(v.get('acc') in (1.0, None) for v in M['fields'].values()) and M['winner']['acc'] == 1.0, r.stderr[-300:])
check('항목별 평가 수 기록(n)', M and M['fields']['last_shot']['n'] == 13 and M['fields']['shot_count']['n'] == 13 and M['fields']['server']['n'] == 14)
alw = [{'id': r['id'], 'parsed': True, 'pred': {**{f: r['gold'][f] for f in X.FIELDS}, 'point_winner': r['gold']['server'], 'last_shot': '포핸드'}} for r in rows]
(work / 'always.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in alw))
r = run(EE, 'score', '--data', 'ext', '--project', proj, '--pred', work / 'always.jsonl', '--out', work / 'always_score.json'); M2 = json.loads((work / 'always_score.json').read_text()) if r.returncode == 0 else {}
check('항상 서버 예측 정확도 = 항상 서버 기준선', M2 and M2['winner']['acc'] == M2['winner']['always_server_baseline'] and M2['winner']['pred_server_win_rate'] == 1.0)
check('백핸드 예측 수 집계', M2 and M2['fields']['last_shot']['pred_backhand_n'] == 0)
check('경기 2개 → CI 산출 안 함 명시', M2 and 'ci_note' in M2['winner'])
(work / 'missing.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in oracle[1:]))
r = run(EE, 'score', '--data', 'ext', '--project', proj, '--pred', work / 'missing.jsonl'); check('예측 누락은 조용히 제외하지 않고 중단', r.returncode != 0 and '예측 없는' in r.stdout + r.stderr)
r = run(EE, 'infer', '--data', 'ext', '--project', proj, '--root', work, '--systems', 'x/epoch2'); check('--final 없는 추론 거부', r.returncode != 0 and '--final' in r.stdout + r.stderr)
# ZA: 새 추출기와 기존 ZA 프레임이 같은 방식인지(2포인트 재추출 → RGB 해시 비교)
import cv2, extract_frames_var as xf  # noqa: E402
xf.var_count = X.var_count16
zman = json.loads((A.parent / 'mm-retrain-prep-20261124/results/frame_manifest_variable16.json').read_text())['clips']
za = [json.loads(l) for l in open(P / 'datasets/gold-match-zverev-alcaraz-20261124-153323-65b8b315/match_points_reviewed.jsonl')][:2]
same = True
for z in za:
    cap = cv2.VideoCapture(z['video_path']); fps = cap.get(cv2.CAP_PROP_FPS); a, e = round(z['clip_start_seconds'] * fps), round(z['clip_end_seconds'] * fps)
    idx, _ = xf.var_indices(a, e, fps); td = work / 'za_check' / z['clip_id']; td.mkdir(parents=True, exist_ok=True)
    got = [xf.save(cap, i, td / f'{k}.png', fps)[0]['rgb_sha256'] for k, i in enumerate(idx)]
    same &= got == [f['rgb_sha256'] for f in zman[z['clip_id']]['frames']]
check('외부용 추출 = 기존 ZA variable16 프레임(RGB 해시 동일, 2포인트)', same)
nf = sum(not ok for _, ok in res); (work / 'test_ext_eval_results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(f'\n{len(res) - nf}/{len(res)} passed'); sys.exit(1 if nf else 0)
