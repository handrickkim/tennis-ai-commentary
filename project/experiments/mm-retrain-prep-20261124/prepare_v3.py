"""재학습 준비 2단계 — 학습용 데이터 보기(view)·프레임·분할·설정 사전 고정. 학습은 하지 않는다.

1) data/mm_events_v3_view.jsonl : 기존 46(gold-mm-events-v2) + 신규 80(gold-match 최신 내보내기)을 한 형식으로 모은 '보기'.
   사람 라벨(서브·득점·종료 방식·타구 순서·타구 수)은 원본 값을 그대로 복사한다(정규화·수정 없음).
   서브로 끝난 포인트의 타구 수 기록 기준 차이는 serve_count_convention 필드로만 표시(현재 학습 목표에는 타구 수를 쓰지 않음).
2) 프레임(원본 MP4 읽기만, 라벨 미사용):
   - uniform8   : 기존 방식 linspace(a, e-1, 8) — 46 은 multimodal-smoke PNG, 80 은 fullmatch uniform8 PNG 재사용(새로 만들지 않음)
   - variable16 : fullmatch extract_frames_var.var_indices 규칙 그대로, 장수만 16 장 상한
                  (≤5초 8장 균등 / ≤10초 12장 / >10초 16장: 시작 min(2.5, T/4)초 N/4 · 가운데 N/2 · 끝 N/4)
3) results/split_plan.json : 경기(session_id) 단위 2-fold + 최종 학습 그룹. 즈베레프-알카라스 1·2세트는 같은 그룹.
4) config.json : 학습 전 설정 사전 고정(core3 와 같은 하이퍼파라미터). 이미 있으면 덮어쓰지 않는다.
사용법: python -I -B prepare_v3.py
"""
from __future__ import annotations
import hashlib, json, sys
from collections import Counter
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT / 'experiments/fullmatch-zverev-alcaraz-20261123'))
import extract_frames_var as xf  # noqa: E402

V2 = PROJECT / 'datasets/gold-mm-events-v2-20261122-014536-d6e349f4/tennis_mm_events_v2.jsonl'
SMOKE = PROJECT / 'experiments/multimodal-smoke-20261122-1160ee81'
FM = PROJECT / 'experiments/fullmatch-zverev-alcaraz-20261123'
MAX_FRAMES = 16
EXCLUDED = {'ADD_12': '원본 경기(session) 미확정 — 이전 실험과 같게 제외', 'ADD_25': '원본 경기 미확정(TORINO 경기장만 확인 → 즈베레프-알카라스 경기일 가능성 배제 불가)'}
ZA = 'zverev_alcaraz_match_01'
M_GROUPS = ('match_session_M01', 'match_session_M02', 'match_session_M03', 'match_session_M04')
# 경기 하나씩 빼는(leave-one-match-out) 5-fold. fold 이름 = 평가 그룹(session_id) → core3_fold.run_fold 를 그대로 재사용.
# M01~M04 fold 는 이전 core3 4-fold 와 같은 평가 구성(차이: 학습에 신규 80 추가 + 프레임 방식) → 직접 비교 가능.
# add_session_A~E 는 평가 그룹으로 쓰지 않고 항상 학습(포인트 수가 적고 서브 종료 위주)
FOLDS = {ZA: {'eval_groups': [ZA], 'purpose': '신규 경기 80개 평가(학습에 쓴 적 없는 경기 — 단, 1차 분석·검수 화면에서 이미 사용)'},
         **{m: {'eval_groups': [m], 'purpose': '기존 18개 중 한 경기(이전 실험에서 반복 사용된 개발용 평가 — 독립 평가셋 아님)'} for m in M_GROUPS}}
PROMPT_NOTE = 'core3 와 같은 프롬프트·출력 3항목(server, point_winner, finish_type)'


def sha(b): return hashlib.sha256(b).hexdigest()


def var_count16(T):
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, MAX_FRAMES)


def main():
    val = json.loads((ROOT / 'results/data_validation.json').read_text())
    exp = Path(val['export_dir'])
    rev_p = exp / 'match_points_reviewed.jsonl'
    if sha(rev_p.read_bytes()) != val['export_files_sha256']['match_points_reviewed.jsonl']:
        raise SystemExit('검증 이후 내보내기 파일이 바뀜 — validate_data.py 다시 실행')
    v2_bytes = V2.read_bytes()
    v2 = [json.loads(l) for l in v2_bytes.decode().splitlines() if l.strip()]
    rev = [json.loads(l) for l in rev_p.read_text().splitlines() if l.strip()]
    smoke = json.loads((SMOKE / 'results/frame_manifest.json').read_text())['clips']
    fman = json.loads((FM / 'results/frame_manifest.json').read_text())['points']
    pf = {p['point_id']: p for p in json.loads((FM / 'results/points_final.json').read_text())['points']}

    # ---- 1. 보기(view)
    keep = ('server_position', 'receiver_position', 'point_winner', 'finish_type', 'shot_count', 'serve_attempts', 'rally_shot_count', 'shot_sequence')
    view, src = [], {}
    for r in v2:
        if r['clip_id'] in EXCLUDED:
            continue
        s = smoke[r['clip_id']]
        view.append({'clip_id': r['clip_id'], 'session_id': r['session_id'], 'data_source': r['data_source'], 'set_id': None,
                     'video_path': r['video_path'], 'window': s['window'], 'source_fps': s['source_fps'], 'source_frames': s['source_frames'],
                     **{k: r[k] for k in keep}, 'serve_count_convention': 'gold-mm-events-v2 (정규화 규칙 적용본)',
                     'label_source': {'file': str(V2), 'sha256': sha(v2_bytes)}})
    for r in rev:
        p = pf[r['clip_id']]
        view.append({'clip_id': r['clip_id'], 'session_id': r['split_group'], 'data_source': r['data_source'], 'set_id': r['set_id'],
                     'video_path': r['video_path'], 'window': p['window'], 'source_fps': p['source_fps'], 'source_frames': p['source_frames'],
                     **{k: r[k] for k in keep}, 'serve_count_convention': 'semiauto 검수 화면 원본(서비스 위너 1구, 더블폴트 None)',
                     'label_source': {'file': str(rev_p), 'sha256': val['export_files_sha256']['match_points_reviewed.jsonl']}})
    # 사용자 결정(2026-11-24) — 학습용 파생 데이터에만 적용, 원본 검수 기록·내보내기 파일은 그대로:
    #  1) 서비스 위너 = 서브 + 실패한 리턴 2구 (v2 와 같은 형식: shot_count 2, rally 1, 끝에 {리시버, '리턴'}, return_contact true)
    #  2) 더블폴트 = 랠리 타구 0구(shot_count 0, rally 0), 서브 시도 2회
    #  4) ZA_S1_P09 = 타구 수 불일치 → 정답 확인 전까지 타구 수 학습 제외(shot_count_trainable false)
    for r in view:
        r['normalization'] = []; r['shot_count_trainable'] = True
        if r['data_source'] != ZA:
            continue
        r['serve_count_convention'] = 'v2 규칙으로 정규화(사용자 결정 2026-11-24)'
        def ch(field, new, reason):
            r['normalization'].append({'field': field, 'original': r[field], 'normalized': new, 'reason': reason}); r[field] = new
        if r['finish_type'] == '서비스 위너':
            ch('shot_count', 2, '서비스 위너 = 서브 + 실패한 리턴 2구')
            ch('rally_shot_count', 1, '리턴 1구')
            ch('shot_sequence', r['shot_sequence'] + [{'player_position': r['receiver_position'], 'shot': '리턴'}], '실패한 리턴 항목 추가(종류 미기록)')
            r['return_contact'] = True
        elif r['finish_type'] == '더블폴트':
            ch('shot_count', 0, '더블폴트: 랠리 타구 0구, 서브 시도 2회는 serve_attempts')
            assert r['rally_shot_count'] == 0 and r['serve_attempts'] == 2
        elif r['finish_type'] == '서브 에이스':
            r['return_contact'] = False
        if r['clip_id'] == 'ZA_S1_P09':
            r['shot_count_trainable'] = False
            r['normalization'].append({'field': 'shot_count_trainable', 'original': True, 'normalized': False,
                                       'reason': '검수 의견 4구 ≠ 기록 6구 — 정답 확인 전까지 타구 수 학습 제외'})
    for r in view:   # 학습 목표(3항목)와 타구 순서 앞부분은 원본과 같아야 함
        orig = next(x for x in (v2 if r['data_source'] != ZA else rev) if x['clip_id'] == r['clip_id'])
        assert all(orig[k] == r[k] for k in ('server_position', 'receiver_position', 'point_winner', 'finish_type')), r['clip_id']
        assert r['shot_sequence'][:len(orig['shot_sequence'])] == orig['shot_sequence'], r['clip_id']
        if not r['normalization']:
            assert all(orig[k] == r[k] for k in keep), r['clip_id']
    if any(r['session_id'] is None for r in view) or len({r['clip_id'] for r in view}) != len(view):
        raise SystemExit('그룹 없음 또는 중복 clip_id')
    (ROOT / 'data').mkdir(exist_ok=True)
    vtext = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in view)
    vp = ROOT / 'data/mm_events_v3_view.jsonl'
    if vp.exists() and vp.read_text() != vtext:
        raise SystemExit('기존 view 와 다름(덮어쓰지 않음)')
    vp.write_text(vtext)

    # ---- 2. 프레임
    out_u, out_v = {}, {}
    caps = {}
    for r in view:
        cid = r['clip_id']
        if r['data_source'] == ZA:
            out_u[cid] = {'frames': fman[cid]['uniform8'], 'source_frames': r['source_frames'], 'source_fps': r['source_fps']}
        else:
            fr = [{**f, 'file': str((SMOKE / f['file']).resolve())} for f in smoke[cid]['frames']]
            out_u[cid] = {'frames': fr, 'source_frames': r['source_frames'], 'source_fps': r['source_fps']}
        a, e = r['window']; fps = r['source_fps']
        xf.var_count = var_count16
        idx, info = xf.var_indices(a, e, fps)
        d = ROOT / 'frames/variable16' / cid; d.mkdir(parents=True, exist_ok=True)
        cap = caps.setdefault(r['video_path'], cv2.VideoCapture(r['video_path']))
        frames = []
        for k, i in enumerate(idx):
            p = d / f'f{k:02d}_{i:05d}.png'
            frames.append(xf.save(cap, i, p, fps)[0])
        out_v[cid] = {'frames': frames, 'source_frames': r['source_frames'], 'source_fps': fps,
                      'rule': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}}
        for f in frames:
            assert a <= f['source_index'] < e
    for name, clips in (('uniform8', out_u), ('variable16', out_v)):
        (ROOT / f'results/frame_manifest_{name}.json').write_text(json.dumps(
            {'settings': {'kind': name, 'max_frames': 8 if name == 'uniform8' else MAX_FRAMES, 'labels_used': False,
                          'rule': xf.__doc__ if name == 'variable16' else 'np.linspace(a, e-1, 8) (기존 PNG 재사용)'},
             'clips': clips}, ensure_ascii=False, indent=1) + '\n')

    # ---- 3. 분할
    groups = Counter(r['session_id'] for r in view)
    plan = {'unit': 'session_id (경기 = 같은 두 선수 + 같은 경기장). 즈베레프-알카라스 1·2세트는 한 그룹', 'excluded': EXCLUDED,
            'groups': dict(groups), 'folds': {}}
    rgb = lambda rs, man: {f['rgb_sha256'] for r in rs for f in man[r['clip_id']]['frames']}
    for fold, f in FOLDS.items():
        test = [r for r in view if r['session_id'] in f['eval_groups']]
        train = [r for r in view if r['session_id'] not in f['eval_groups']]
        chk = {'group_overlap': sorted({r['session_id'] for r in train} & {r['session_id'] for r in test}),
               'clip_overlap': sorted({r['clip_id'] for r in train} & {r['clip_id'] for r in test}),
               'frame_rgb_overlap_uniform8': len(rgb(train, out_u) & rgb(test, out_u)),
               'frame_rgb_overlap_variable16': len(rgb(train, out_v) & rgb(test, out_v)),
               'za_sets_together': len({r['set_id'] for r in view if r['session_id'] == ZA} - {r['set_id'] for r in (train if ZA in {x['session_id'] for x in train} else test)}) == 0}
        if chk['group_overlap'] or chk['clip_overlap'] or chk['frame_rgb_overlap_uniform8'] or chk['frame_rgb_overlap_variable16'] or not chk['za_sets_together']:
            raise SystemExit(f'분리 검사 실패 {fold} {chk}')
        fin = lambda rs: dict(Counter(r['finish_type'] for r in rs))
        plan['folds'][fold] = {**f, 'train_groups': sorted({r['session_id'] for r in train}), 'train': len(train), 'test': len(test),
                               'train_ids': [r['clip_id'] for r in train], 'test_ids': [r['clip_id'] for r in test],
                               'train_finish': fin(train), 'test_finish': fin(test),
                               'train_server_won': [sum(r['point_winner'] == r['server_position'] for r in train), len(train)],
                               'test_server_won': [sum(r['point_winner'] == r['server_position'] for r in test), len(test)],
                               'train_serve_ended': sum(r['finish_type'] in ('서브 에이스', '서비스 위너', '더블폴트') for r in train),
                               'checks': chk}
    plan['final_adapter'] = {'train': len(view), 'groups': sorted(groups),
                             'use': '교차 평가 후, 새로 확보한 봉인 평가 경기(학습·검수·분석에 쓰지 않은 경기) 1회 평가에만 사용'}
    plan['frame_token_estimate'] = {name: dict(Counter(len(c['frames']) for c in clips.values())) for name, clips in (('uniform8', out_u), ('variable16', out_v))}
    (ROOT / 'results/split_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=1) + '\n')

    # ---- 4. 설정 사전 고정
    cfg_p = ROOT / 'config.json'
    if not cfg_p.exists():
        sys.path.insert(0, str(PROJECT / 'experiments/multimodal-core3-20261122'))
        import core3_fold as c3
        cfg = {'experiment': 'mm-retrain-v3 — 핵심 3항목, 경기 단위 5-fold(leave-one-match-out) (정규화 v3.1)',
               'view': str(vp), 'view_sha256': sha(vtext.encode()),
               'frame_manifests': {k: str(ROOT / f'results/frame_manifest_{k}.json') for k in ('uniform8', 'variable16')},
               'frame_manifest_sha256': {k: sha((ROOT / f'results/frame_manifest_{k}.json').read_bytes()) for k in ('uniform8', 'variable16')},
               'primary_frames': 'variable16', 'ablation_frames': 'uniform8',
               'model': c3.ft.MODEL_ID, 'revision': c3.ft.REVISION, 'quantization': c3.CONFIG['quantization'],
               'folds': {k: v['eval_groups'] for k, v in FOLDS.items()}, 'excluded_clips': sorted(EXCLUDED),
               **{k: c3.CONFIG[k] for k in ('lora', 'epochs', 'batch_size', 'gradient_accumulation', 'learning_rate', 'optimizer', 'scheduler',
                                            'max_grad_norm', 'seed', 'gradient_checkpointing', 'augmentation', 'resampling', 'adapter_selection',
                                            'generation', 'target_format', 'prompt', 'fewshot_examples', 'json_parsing')},
               'prompt_note': PROMPT_NOTE,
               'memory_gate': {'stop_reserved_gib': 11.0, 'fallback': ['PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'max_frames 12', 'max_side 512']},
               'hyperparameters_note': 'core3 와 같은 값 — 평가 결과로 재선정하지 않음. 최종 epoch 어댑터만 사용',
               'video_only_first': '영상 예측을 먼저 저장(해시 고정)한 뒤에만 점수판 보조 검증 실행'}
        cfg_p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'view_rows': len(view), 'groups': dict(groups),
                      'folds': {k: {kk: v[kk] for kk in ('train', 'test', 'train_finish', 'test_finish', 'train_server_won', 'test_server_won', 'train_serve_ended', 'checks')}
                                for k, v in plan['folds'].items()},
                      'frames': plan['frame_token_estimate']}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
