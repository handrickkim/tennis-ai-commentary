"""[개발용] 점수판 서브 표시 줄 판독 방식 비교 — 평가에 쓰지 않는 ADD 23개만 사용.
기대값: 사람이 점수판 확대 이미지에서 확인한 서브 표시 줄(포인트 시작 시점). 출력: results/dev_marker_check.json"""
import json, sys, difflib
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent; PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(PROJECT / 'experiments/finetune-20261121-d9de859ba5'))
import common as ft
import scoreboard as sb
EXP = {'ADD_01': 2, 'ADD_03': 2, 'ADD_08': 2, 'ADD_11': 2, 'ADD_14': 2, 'ADD_17': 2, 'ADD_24': 2, 'ADD_28': 2,
       'ADD_02': 1, 'ADD_05': 1, 'ADD_06': 1, 'ADD_07': 1, 'ADD_09': 1, 'ADD_10': 1, 'ADD_13': 1, 'ADD_15': 1,
       'ADD_16': 1, 'ADD_18': 1, 'ADD_19': 1, 'ADD_20': 1, 'ADD_21': 1, 'ADD_22': 1, 'ADD_23': 1}
V2 = ('테니스 점수판 이미지입니다. 두 선수 중 한 명의 이름 바로 왼쪽에만 서브권을 뜻하는 작은 색깔 점이 있습니다. '
      '그 점이 위 줄 선수 옆에 있으면 1, 아래 줄 선수 옆에 있으면 2 를 답하세요. 숫자 하나만 출력하세요.')
V3 = ('테니스 점수판 이미지입니다. 선수 이름 왼쪽에 서브권을 뜻하는 작은 색깔 점이 붙어 있는 선수는 누구입니까? 그 선수 이름만 그대로 출력하세요.')
fm = json.loads((PROJECT/'experiments/multimodal-smoke-20261122-1160ee81/results/frame_manifest.json').read_text())['clips']
processor = ft.load_processor(); model = ft.load_base(training=False); model.eval()
def ask(rgb, prompt, n=32):
    m = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
    t = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    b = {k: v.to(0) for k, v in dict(processor(text=[t], images=[rgb], return_tensors='pt')).items()}
    return ft.generate(model, processor, b, max_new_tokens=n)[0]
res = {}; score = {'v1': 0, 'v2': 0, 'v3': 0}
for cid, e in EXP.items():
    c = fm[cid]; cap = cv2.VideoCapture(c['video_path']); cap.set(1, c['window'][0] + 12); ok, f = cap.read(); rgb = sb.crop(f)
    main = sb.parse_reading(sb.read_crop(model, processor, rgb, ft.generate))
    v1 = main['serving_row'] if main else None
    r2 = ask(rgb, V2, 4).strip(); v2 = int(r2[0]) if r2[:1] in ('1', '2') else None
    r3 = ask(rgb, V3).strip(); v3 = None
    if main:
        sims = [difflib.SequenceMatcher(None, r3.replace(' ', ''), n.replace(' ', '')).ratio() for n in main['names']]
        if max(sims) >= 0.5 and abs(sims[0] - sims[1]) >= 0.15:
            v3 = 1 + sims.index(max(sims))
    res[cid] = {'expected': e, 'v1': v1, 'v2': v2, 'v2_raw': r2, 'v3': v3, 'v3_raw': r3, 'names': main['names'] if main else None}
    for k, v in (('v1', v1), ('v2', v2), ('v3', v3)):
        score[k] += v == e
    print(cid, e, v1, v2, v3, r3, main['names'] if main else None, flush=True)
print(score, 'of', len(EXP))
(ROOT/'results/dev_marker_check.json').write_text(json.dumps({'score': score, 'n': len(EXP), 'prompts': {'v1': sb.PROMPT, 'v2': V2, 'v3': V3}, 'clips': res}, ensure_ascii=False, indent=1))
