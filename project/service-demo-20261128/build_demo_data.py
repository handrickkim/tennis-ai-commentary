"""발표용 데모 데이터 조립 — 저장된 결과만 읽음(모델 추론·학습 없음, 기존 파일 수정 없음) → demo_data.json

포인트마다: 데이터셋(ZA 2세트 개발 50 / AF 최종 평가 122), 영상 파일·구간, v3 영상 이벤트 예측(위치), 이름 매핑(E1),
공통 입력, 해설 A(규칙)·B(Base few-shot)·C(QLoRA v2)·D(C+사실 점검+A 대체), 점검 결과, 정답 이벤트(라벨), 이름 정답(육안 확인한 경우만).
"""
from __future__ import annotations
import csv, hashlib, json, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; PROJ = HERE.parent; EXP = PROJ / 'experiments'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rd = lambda p: [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
OPP = {'위쪽': '아래쪽', '아래쪽': '위쪽'}
SRC = {}


def src(p):
    SRC[str(p)] = sha(p); return p


def za():
    cq = EXP / 'commentary-qlora-v2-prep-20261127'; e1 = EXP / 'serve-name-20261127'
    view = {v['clip_id']: v for v in rd(src(EXP / 'hier-finish-20261125/data/view_za_split.jsonl'))}
    v3 = {}
    for x in rd(src(EXP / 'mm-retrain-prep-20261124/runs/variable16/folds/zverev_alcaraz_match_01/predictions.jsonl')):
        if x['system'] == 'lora': v3[x['clip_id']] = x['pred']
    e1p = {p['point_id']: p for p in json.loads(src(e1 / 'results/e1_za_predictions.json').read_text())['points']}
    truth = json.loads(src(e1 / 'results/e1_truth_visual.json').read_text())['serve_row']
    rn = json.loads((e1 / 'config/za_match.json').read_text())['row_names']
    pipe = {t['example_id']: t for t in rd(src(cq / 'data/test_pipeline_v3.jsonl'))}
    gen = {}
    for r in rd(src(cq / 'results_eval/outputs.jsonl')):
        if r['split'] == 'test_pipeline_v3': gen.setdefault(r['example_id'], {})[r['method']] = r['text']
    d = {x['example_id']: x for x in rd(src(cq / 'factcheck/d_outputs.jsonl')) if x['split'] == 'test_pipeline_v3'}
    mj = {}
    for r in json.loads(src(cq / 'results_eval/claude_manual_judgments.json').read_text())['rows']:
        if r['split'] == 'test_pipeline_v3': mj[(r['example_id'], r['method'])] = r
    pf = {p['point_id']: p for p in json.loads((EXP / 'fullmatch-zverev-alcaraz-20261123/results/points_final.json').read_text())['points']}
    out = []
    for pid in sorted(pipe):
        v = view[pid]; p = pf[pid]; fps = p['source_fps']; t = truth[pid]; srv = rn[str(t)]; oth = rn['2' if t == 1 else '1']
        out.append({'dataset': 'ZA', 'dataset_note': 'ZA 2세트 개발 데이터(점검기·규칙을 이 결과를 보고 만듦)', 'id': pid,
                    'video': 'ZA_set_02', 'start': round(p['window'][0] / fps, 3), 'end': round(p['window'][1] / fps, 3),
                    'v3_events': v3[pid], 'name_mapping': e1p[pid]['mapping'], 'name_undecided': e1p[pid]['undecided_reasons'],
                    'input': pipe[pid]['input'], 'commentary': {'A': gen[pid]['A_template'], 'B': gen[pid]['B_base_fewshot'], 'C': gen[pid]['C_qlora_v2'], 'D': d[pid]['d_text']},
                    'D_source': d[pid]['source'], 'D_check': d[pid]['check'],
                    'gold_events': {'server': v['server_position'], 'point_winner': v['point_winner'], 'finish_type': v['finish_type']},
                    'gold_names': {v['server_position']: srv, OPP[v['server_position']]: oth}, 'gold_names_source': 'E1 육안 표시등 확인(80개 전체)',
                    'claude_judgment': {m: {k: mj[(pid, f)][k] for k in ('fact_ok', 'naturalness', 'note')} for m, f in (('A', 'A_template'), ('B', 'B_base_fewshot'), ('C', 'C_qlora_v2')) if (pid, f) in mj}})
    return out


def af():
    ae = EXP / 'af-commentary-eval-20261127'
    sys.path.insert(0, str(ae)); import pipeline_af as PA  # noqa: E402  (points() 재사용 — 라벨 CSV 미사용 구간 계산)
    ids, P = PA.points()
    X = {x['example_id']: x for x in rd(src(ae / 'outputs/inputs_af.jsonl'))}
    G = {}
    for r in rd(src(ae / 'outputs/generations_af.jsonl')): G.setdefault(r['example_id'], {})[r['method']] = r
    lab = {r['point_id']: r for r in csv.DictReader(open(src(PA.LABELS), encoding='utf-8-sig'))}
    nt = json.loads(src(ae / 'name_truth/visual_truth.json').read_text())['points']
    out = []
    for pid in ids:
        x = X[pid]; g = G[pid]; L = lab[pid]; gold_names = None
        if pid in nt:
            s = nt[pid]['server_name']; o = 'C.알카라스' if s == 'T.프리츠' else 'T.프리츠'; gold_names = {L['server']: s, OPP[L['server']]: o}
        out.append({'dataset': 'AF', 'dataset_note': 'AF 최종 평가(학습·튜닝에 사용 안 함)', 'id': pid, 'video': 'AF_' + P[pid]['set_key'],
                    'start': P[pid]['start_seconds'], 'end': P[pid]['end_seconds'], 'v3_events': x['v3_events'], 'name_mapping': x['name_mapping'],
                    'name_undecided': x['name_undecided'], 'input': x['input'],
                    'commentary': {k: g[m]['text'] for k, m in (('A', 'A_template'), ('B', 'B_base_fewshot'), ('C', 'C_qlora_v2'), ('D', 'D_qlora_check_A'))},
                    'D_source': g['D_qlora_check_A'].get('source'), 'D_check': g['D_qlora_check_A'].get('check'),
                    'gold_events': {'server': L['server'], 'point_winner': L['point_winner'], 'finish_type': L['finish_type']},
                    'gold_names': gold_names, 'gold_names_source': '육안 확인 30 표본만' if gold_names else '이름 정답 미확인(30 표본 밖)', 'claude_judgment': {}})
    return out


def main():
    pts = za() + af()
    for p in pts:
        e, g = p['v3_events'], p['gold_events']
        p['event_correct'] = {k: e.get(k) == g[k] for k in ('server', 'point_winner', 'finish_type')}
        p['names_correct'] = None if not (p['gold_names'] and p['name_mapping']) else p['name_mapping'] == p['gold_names']
    videos = {'ZA_set_02': str(PROJ / 'full-match-videos/zverev-alcaraz/즈베알카2SET.mp4')}
    vm = json.loads((EXP / 'af-independent-eval-20261125/results/videos_manifest.json').read_text())
    videos.update({f'AF_{s}': vm[s]['path'] for s in ('S1', 'S2', 'S3')})
    doc = {'note': '저장된 예측·해설만 표시하는 데모 데이터(실시간 영상 추론 아님)', 'videos': videos, 'sources_sha256': SRC, 'points': pts}
    (HERE / 'demo_data.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n')
    print(len(pts), sum(p['dataset'] == 'ZA' for p in pts), sum(p['dataset'] == 'AF' for p in pts), sha(HERE / 'demo_data.json'))


if __name__ == '__main__':
    main()
