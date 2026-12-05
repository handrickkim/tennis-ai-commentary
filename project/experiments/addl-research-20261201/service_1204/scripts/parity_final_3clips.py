"""B_s42_e2 서비스 추론과 기존 평가 코드 경로의 일관성 확인(GPU, 승인된 12-04 통합 검증 시간에만, 8783 서버 종료 뒤 단독 실행).
기존 inference-web tests/eval_parity_3clips.py 와 같은 절차이며 어댑터만 B_s42_e2 로 바꿨다(기존 파일은 수정하지 않음).
- 평가 경로: evaluate.py(r1 학습 프레임 manifest, PROMPT5, c3.encode, ft.generate 64, c3.parse, norm_pred)
- 해설: 서비스와 같은 commentary()(bridge_v2, P0, seed_key = 웹 job id)로 다시 만들어 웹 해설 텍스트와 비교
usage: parity_final_3clips.py <web_result_json> <out_json>"""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import json, sys, time
from pathlib import Path
WEB_DIR = Path((_WS + '/tennis-commentary/inference-web-20261201'))
ADP = Path((_WS + '/tennis-commentary/experiments/addl-research-20261201/B/runs/B_s42/adapters/epoch2'))
sys.path.insert(0, str(WEB_DIR)); sys.dont_write_bytecode = True
import infer_server as IS  # noqa: E402  (main 실행 없음, sys.path 설정 재사용)
import evaluate as E  # noqa: E402
T, c3, ft = E.T, E.c3, E.ft
WEB, OUT = Path(sys.argv[1]), Path(sys.argv[2])
if OUT.exists(): raise SystemExit('출력 있음 — 덮어쓰지 않음')
web = {r['clip_id']: r for r in json.loads(WEB.read_text())['results']}
items = [it for it in E.load_data('tvl_train') if it['id'] in web]; assert len(items) == len(web) == 3, (len(items), len(web))
import torch
from peft import PeftModel
T.gpu_free_or_exit(); t0 = time.time()
processor = ft.load_processor(); model = ft.load_base(training=False)
model = PeftModel.from_pretrained(model, ADP, adapter_name='final'); model.eval(); load_s = round(time.time() - t0, 1)
torch.cuda.reset_peak_memory_stats(0); out = []
for it in items:
    t1 = time.time(); c3.PROMPT = T.PROMPT5; b, info = c3.encode(processor, it['clip'])
    text, _ = ft.generate(model, processor, {k: v.to(0) for k, v in b.items()}, max_new_tokens=64); strict, p = c3.parse(text)
    pred = E.norm_pred('final', p); w = web[it['id']]
    com = IS.commentary(pred, w['job'])['text']
    out.append({'clip_id': it['id'], 'eval_output': text, 'web_output': w.get('raw_output'), 'raw_equal': text == w.get('raw_output'), 'eval_pred': pred, 'web_pred': w['pred'],
                'pred_equal': pred == w['pred'], 'commentary_eval_path': com, 'commentary_web': w.get('commentary'), 'commentary_equal': com == w.get('commentary'),
                'video_tokens': info.get('video_tokens'), 'seconds': round(time.time() - t1, 2), 'gold': it['gold']})
    print(it['id'][-40:], 'raw', out[-1]['raw_equal'], 'pred', out[-1]['pred_equal'], 'commentary', out[-1]['commentary_equal'], flush=True)
res = {'adapter': str(ADP), 'load_seconds': load_s, 'peak_reserved_gib': round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 2), 'clips': out,
       'all_pred_equal': all(x['pred_equal'] for x in out), 'all_raw_equal': all(x['raw_equal'] for x in out), 'all_commentary_equal': all(x['commentary_equal'] for x in out)}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
ok = res['all_pred_equal'] and res['all_raw_equal'] and res['all_commentary_equal']; print('PARITY_OK' if ok else 'PARITY_DIFF', OUT); sys.exit(0 if ok else 1)
