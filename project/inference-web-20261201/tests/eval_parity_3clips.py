"""기존 평가 코드 경로(evaluate.py: r1 학습 프레임 manifest, PROMPT5, c3.encode, ft.generate 64토큰, c3.parse, norm_pred)로 통합 시험 3클립을 추론하고
웹 결과(logs/qwen_integration_result.json)와 비교한다. GPU 사용(승인된 통합 시험 시간에만). 기존 평가 결과 폴더에는 쓰지 않는다.
usage: eval_parity_3clips.py [web_result_json] [out_json]"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; R1 = HERE.parent / 'experiments/tennisvl-qlora-20261128'
sys.path.insert(0, str(R1 / 'scripts')); sys.dont_write_bytecode = True
WEB = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / 'logs/qwen_integration_result.json'); OUT = Path(sys.argv[2] if len(sys.argv) > 2 else HERE / 'logs/qwen_eval_parity.json')
import evaluate as E  # noqa: E402  (main 실행 없음)
T, c3, ft = E.T, E.c3, E.ft
web = {r['clip_id']: r for r in json.loads(WEB.read_text())['results']}
items = [it for it in E.load_data('tvl_train') if it['id'] in web]; assert len(items) == len(web) == 3, (len(items), len(web))
import torch
from peft import PeftModel
T.gpu_free_or_exit(); t0 = time.time()
processor = ft.load_processor(); model = ft.load_base(training=False)
model = PeftModel.from_pretrained(model, R1 / 'runs/r1/adapters/epoch2', adapter_name='r1/epoch2'); model.eval(); load_s = round(time.time() - t0, 1)
torch.cuda.reset_peak_memory_stats(0); out = []
for it in items:
    t1 = time.time(); c3.PROMPT = T.PROMPT5; b, info = c3.encode(processor, it['clip'])
    text, _ = ft.generate(model, processor, {k: v.to(0) for k, v in b.items()}, max_new_tokens=64); strict, p = c3.parse(text)
    pred = E.norm_pred('r1/epoch2', p); w = web[it['id']]
    out.append({'clip_id': it['id'], 'eval_output': text, 'web_output': w.get('raw_output'), 'raw_equal': text == w.get('raw_output'), 'eval_pred': pred, 'web_pred': w['pred'],
                'pred_equal': pred == w['pred'], 'video_tokens': info.get('video_tokens'), 'seconds': round(time.time() - t1, 2), 'gold': it['gold']})
    print(it['id'][-40:], 'raw_equal', out[-1]['raw_equal'], 'pred_equal', out[-1]['pred_equal'], flush=True)
res = {'adapter': 'r1/epoch2', 'load_seconds': load_s, 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 2), 'clips': out,
       'all_pred_equal': all(x['pred_equal'] for x in out), 'all_raw_equal': all(x['raw_equal'] for x in out)}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1)); print('PARITY', 'OK' if res['all_pred_equal'] else 'DIFF', 'saved', OUT)
