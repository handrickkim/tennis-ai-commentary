"""[개발용] 점수판 판독기 확인 — 평가에 쓰지 않는 추가 영상(ADD) 8개만 사용.
기대값은 사람이 점수판 확대 이미지를 보고 읽은 값(세션 판정 때 확인). 평가 18개는 여기서 쓰지 않는다.
출력: results/dev_ocr_check.json, crops/dev/*.png"""
import json, sys
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(PROJECT / 'experiments/finetune-20261121-d9de859ba5'))
import common as ft
import scoreboard as sb
EXPECT = {  # (start_state, start_serving_row, end_state, end_serving_row)
 'ADD_02': ((3,'40',3,'30'),1,(3,'40',3,'30'),1), 'ADD_03': ((1,'40',0,'40'),2,(1,'40',0,'40'),2),
 'ADD_05': ((3,'40',3,'0'),1,(4,'',3,''),2), 'ADD_10': ((2,'40',2,'40'),1,(2,'AD',2,''),1),
 'ADD_16': ((2,'AD',2,''),1,(3,'',2,''),2), 'ADD_19': ((1,'15',1,'30'),1,(1,'30',1,'30'),1),
 'ADD_21': ((3,'15',0,'0'),1,(3,'15',0,'0'),1), 'ADD_24': ((2,'',0,''),2,(2,'',0,''),2)}
fm = json.loads((PROJECT/'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json').read_text())['clips']
processor = ft.load_processor(); model = ft.load_base(training=False); model.eval()
(ROOT/'crops/dev').mkdir(parents=True, exist_ok=True); res = {}
for cid, exp in EXPECT.items():
    c = fm[cid]; a, b = c['window']; cap = cv2.VideoCapture(c['video_path']); out = {}
    for phase, idxs in (('early', [a + o for o in sb.EARLY_OFFSETS]), ('late', [b - 1 - o for o in sb.LATE_OFFSETS])):
        reads = []
        for i in idxs:
            cap.set(1, i); ok, f = cap.read(); rgb = sb.crop(f)
            cv2.imwrite(str(ROOT/f'crops/dev/{cid}_{phase}_{i}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            raw = sb.read_crop(model, processor, rgb, ft.generate); reads.append({'frame': i, 'raw': raw, 'parsed': sb.parse_reading(raw)})
        out[phase] = {'reads': reads, 'consensus': sb.consensus([r['parsed'] for r in reads])}
    ok_s = out['early']['consensus']['state'] == exp[0]; ok_e = out['late']['consensus']['state'] == exp[2]
    ok_sr = out['early']['consensus']['serving_row'] == exp[1]
    res[cid] = {'expected': exp, 'early': out['early']['consensus'], 'late': out['late']['consensus'], 'start_ok': ok_s, 'end_ok': ok_e,
                'serving_ok': ok_sr, 'reads': out}
    print(cid, 'start', out['early']['consensus']['state'], ok_s, 'sr', out['early']['consensus']['serving_row'], ok_sr,
          '| end', out['late']['consensus']['state'], ok_e, '| raw0:', out['early']['reads'][0]['raw'][:150], flush=True)
s = lambda k: sum(v[k] for v in res.values())
summary = {'clips': len(res), 'start_ok': s('start_ok'), 'end_ok': s('end_ok'), 'serving_ok': s('serving_ok')}
print(summary)
(ROOT/'results').mkdir(exist_ok=True)
(ROOT/'results/dev_ocr_check.json').write_text(json.dumps({'summary': summary, 'prompt': sb.PROMPT, 'crop': sb.CROP, 'clips': res}, ensure_ascii=False, indent=1, default=str))
