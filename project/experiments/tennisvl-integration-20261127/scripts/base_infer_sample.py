"""TennisVL 샘플 24개: (1) 기존 variable16 규칙으로 프레임 추출 (2) 기존 3항목 정답 형식 변환 (3) Qwen3-VL-4B **Base**(어댑터 없음) 추론.
재사용: extract_frames_var.var_indices/save, prepare_v3.var_count16 규칙, core3_fold.encode/score/PROMPT, common.load_base/generate.
기존 파일·체크포인트는 읽기만 한다. 학습 없음.
정답 변환(3항목):
  server        : 원시 rally[0].hitter_pos_xy 의 y<0 → '위쪽'(axis_y: positive is near) / y>0 → '아래쪽'
  point_winner  : 기술형 outcome.point_winner(이름) → 서버와 같으면 서버 위치, 아니면 반대 위치
  finish_type   : label_mapping.desc_label (서비스 위너? 는 '서비스 위너'로 간주, 정의 확인 필요 표시)
"""
import json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT.parent
sys.path.insert(0, str(EXP / 'fullmatch-zverev-alcaraz-20261123'))
sys.path.insert(0, str(EXP / 'multimodal-core3-20261122'))
import cv2  # noqa: E402
import extract_frames_var as xf  # noqa: E402
import core3_fold as c3  # noqa: E402

OUT = ROOT / 'results'


def var_count16(T):  # prepare_v3.var_count16 과 동일(MAX_FRAMES=16)
    return min(8 if T <= 5 else 12 if T <= 10 else 16 if T <= 20 else 24 if T <= 25 else 32, 16)


def gold_of(p, raw, desc):
    sy = raw['rally'][0]['hitter_pos_xy'][1]; srv = '위쪽' if sy < 0 else '아래쪽'
    opp = '아래쪽' if srv == '위쪽' else '위쪽'
    winner = desc['outcome'].get('point_winner'); server_name = raw['score_state']['server']
    ft = p['desc_label'].rstrip('?')
    return {'server_position': srv, 'point_winner': srv if winner == server_name else opp, 'finish_type': ft,
            'names': {'server': server_name, 'point_winner': winner}, 'finish_note': '리턴 실수 → 서비스 위너로 간주' if p['desc_label'].endswith('?') else ''}


def main():
    import ast
    pick = json.load(open(ROOT / 'meta/sample24.json'))
    raw = {json.loads(l)['video']: json.loads(l)['meta'] for l in open(ROOT / 'meta/rallies_test.jsonl')}
    ts = json.load(open(ROOT / 'downloads/github/data/tennis_data_test_stats_.json')); desc = {}
    for item in ts:
        gs = [t['value'] for t in item['conversations'] if t['from'] == 'gpt']
        for v, g in zip(item['videos'], gs):
            if 'Metadata:' in g: desc[v] = ast.literal_eval(g.split('Metadata: ', 1)[1])
    xf.var_count = var_count16; clips, golds = {}, {}
    for p in pick:
        f = ROOT / 'samples/clips' / Path(p['video']).name; cap = cv2.VideoCapture(str(f)); fps = cap.get(5); n = int(cap.get(7))
        idx, info = xf.var_indices(0, n, fps); cid = f.stem; d = ROOT / 'samples/frames_variable16' / cid; d.mkdir(parents=True, exist_ok=True)
        clips[cid] = {'frames': [xf.save(cap, i, d / f'f{k:02d}_{i:05d}.png', fps)[0] for k, i in enumerate(idx)], 'source_frames': n, 'source_fps': fps, 'rule': {k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}}
        golds[cid] = {**gold_of(p, raw[p['video']], desc[p['video']]), 'stratum': p['stratum'], 'raw_label': p['raw_label'], 'video': p['video']}
    OUT.mkdir(exist_ok=True)
    json.dump({'clips': clips}, open(OUT / 'frame_manifest_sample24.json', 'w'), ensure_ascii=False)
    json.dump(golds, open(OUT / 'gold_sample24.json', 'w'), ensure_ascii=False, indent=1)
    import torch
    processor = c3.ft.load_processor(); model = c3.ft.load_base(training=False); model.eval()
    torch.cuda.reset_peak_memory_stats(); recs = []; t0 = time.time()
    for cid, g in golds.items():
        b, info = c3.encode(processor, clips[cid]); b = {k: v.to(0) for k, v in b.items()}
        text, _ = c3.ft.generate(model, processor, b, max_new_tokens=64)
        m, pred, gold = c3.score(text, {**g})
        recs.append({'clip': cid, 'stratum': g['stratum'], 'frames': len(clips[cid]['frames']), **info, 'output': text, 'pred': pred, 'gold': gold, 'metrics': m})
        print(cid[-30:], pred, gold, flush=True)
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    (OUT / 'base_sample24.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs))
    k = ('server', 'point_winner', 'finish_type'); summ = {x: sum(r['metrics'][x] for r in recs) for x in k}
    summ.update(n=len(recs), all3=sum(all(r['metrics'][x] for x in k) for r in recs), json_parsed=sum(r['metrics']['json_parsed'] for r in recs),
                pred_finish=dict(__import__('collections').Counter(str(r['pred']['finish_type']) for r in recs)),
                pred_winner_is_server=sum(r['pred']['point_winner'] == r['pred']['server'] for r in recs), seconds=round(time.time() - t0, 1), peak_reserved_gib=round(peak, 2),
                model=c3.ft.MODEL_ID, revision=c3.ft.REVISION, adapter=None, prompt=c3.PROMPT)
    json.dump(summ, open(OUT / 'base_sample24_summary.json', 'w'), ensure_ascii=False, indent=1); print(json.dumps(summ, ensure_ascii=False))


if __name__ == '__main__':
    main()
