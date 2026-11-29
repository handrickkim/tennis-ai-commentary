"""AF 독립 평가 5포인트(프레임 60장) — OpenAI API 모델 추론.

  python3 -B run_api_eval.py                       # 기본: dry-run (요청 본문만 만들고 검사, API 호출 없음)
  python3 -B run_api_eval.py --run --model gpt-6.2-sol   # 실제 유료 추론 (명시적으로 --run 필요)

원칙
- 입력: gpt6-test-20261126/gpt6_test_5points/ 의 기존 프레임 60장을 그대로(재인코딩 없이 PNG 원본 바이트) 사용
- API 로 보내는 것: 기존 평가와 같은 프롬프트(core3_fold.PROMPT) + 프레임 이미지뿐
  - 정답 라벨(gpt6_test_5points_answers.csv, labels/)·기존 모델 예측(existing_models_*)은 이 스크립트가 열지 않는다
  - 포인트 ID 도 보내지 않는다(이미지 파일명·ID 가 본문에 들어가지 않음을 dry-run 에서 검사)
- reasoning effort = low
- 사용량(입력·출력·추론·캐시 토큰)과 예상 비용을 요청마다 기록. 단가는 pricing.json 에서 읽는다
- 출력: runs/<model>_<시각>.jsonl, runs/<model>_<시각>_meta.json (새 파일만 만들고 덮어쓰지 않음)
- 채점은 별도 스크립트(score_api_eval.py)에서 로컬로만 한다
"""
import argparse, ast, base64, hashlib, json, os, sys, time, urllib.error, urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
AF = HERE.parent
FRAMES = AF / 'gpt6-test-20261126' / 'gpt6_test_5points'
MANIFEST = FRAMES / 'manifest.txt'
PROMPT_SRC = AF.parent / 'multimodal-core3-20261122' / 'core3_fold.py'
PRICING = HERE / 'pricing.json'
RUNS = HERE / 'runs'
API = 'https://api.openai.com/v1/responses'
FORBIDDEN_NAMES = ('answers', 'labels', 'existing_models', 'predictions', 'gold')  # 이 이름이 든 파일은 읽지 않는다

PROMPT = ('테니스 포인트 영상에서 시간 순서대로 뽑은 프레임입니다. 영상만 보고 아래 세 항목을 JSON 한 줄로만 출력하세요.\n'
          '{"server": 서브한 선수, "point_winner": 포인트를 딴 선수, "finish_type": 종료 방식}\n'
          "- 선수는 화면 기준 '위쪽' 또는 '아래쪽'\n"
          '- finish_type: 위너, 네트 실수, 아웃, 더블폴트, 서브 에이스, 서비스 위너 중 하나\n'
          'JSON 외의 설명은 쓰지 마세요.')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check_prompt_matches_source():
    """기존 평가 프롬프트와 글자 단위로 같은지 확인(모듈 import 없이 AST 로 읽음)."""
    tree = ast.parse(PROMPT_SRC.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'PROMPT' for t in node.targets):
            src = ast.literal_eval(node.value)
            assert src == PROMPT, '프롬프트가 기존 평가(core3_fold.PROMPT)와 다름'
            return sha(src.encode())
    raise SystemExit('core3_fold.PROMPT 를 찾지 못함')


def load_points():
    """manifest.txt 순서대로 (point_id, [frame paths]). 프레임 수(16/8/12/12/12 = 60)는 기존 그대로."""
    pts, cur = [], None
    for line in MANIFEST.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        if not line.startswith(' '):
            pid, n = line.split('\t')[0], int(line.split('\t')[1].split()[0])
            cur = (pid, n, []); pts.append(cur)
        else:
            rel = line.split('\t')[-1].strip()
            p = (FRAMES / rel).resolve()
            assert p.parent.parent == FRAMES.resolve() and p.suffix == '.png'
            cur[2].append(p)
    for pid, n, fs in pts:
        assert len(fs) == n, (pid, n, len(fs))
    total = sum(len(fs) for _, _, fs in pts)
    assert len(pts) == 5 and total == 60, (len(pts), total)
    return [(pid, fs) for pid, _, fs in pts]


def guard_path(p):
    assert not any(k in p.name.lower() for k in FORBIDDEN_NAMES), f'정답·예측 파일 접근 금지: {p}'


def build_body(model, frames, effort, detail, max_output_tokens):
    content = [{'type': 'input_text', 'text': PROMPT}]
    hashes = []
    for f in frames:
        guard_path(f)
        b = f.read_bytes(); hashes.append(sha(b))
        content.append({'type': 'input_image', 'detail': detail,
                        'image_url': 'data:image/png;base64,' + base64.b64encode(b).decode()})
    body = {'model': model, 'input': [{'role': 'user', 'content': content}],
            'reasoning': {'effort': effort}, 'max_output_tokens': max_output_tokens, 'store': False}
    return body, hashes


def audit_body(body, pid):
    """본문에 포인트 ID·정답·예측 흔적이 없는지 확인. 텍스트는 프롬프트 1개뿐이어야 한다."""
    texts = [c['text'] for c in body['input'][0]['content'] if c['type'] == 'input_text']
    assert texts == [PROMPT], '프롬프트 외 텍스트가 들어감'
    s = json.dumps({k: v for k, v in body.items() if k != 'input'}, ensure_ascii=False) + texts[0]
    for bad in (pid, 'AF2_', 'gold', 'answer', 'pred', 'Qwen', 'QLoRA'):
        assert bad not in s, f'금지 문자열 포함: {bad}'
    for c in body['input'][0]['content']:
        if c['type'] == 'input_image':
            assert c['image_url'].startswith('data:image/png;base64,') and pid not in c['image_url']


def load_pricing(model):
    if not PRICING.exists():
        return None
    p = json.loads(PRICING.read_text(encoding='utf-8')).get(model)
    if not p or any(p.get(k) is None for k in ('input_per_1m', 'output_per_1m')):
        return None
    return p


def cost_usd(usage, price):
    if not usage or not price:
        return None
    inp = usage.get('input_tokens', 0)
    cached = (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)
    out = usage.get('output_tokens', 0)  # reasoning 토큰은 output_tokens 에 포함되어 과금
    cin = price.get('cached_input_per_1m', price['input_per_1m'])
    return round(((inp - cached) * price['input_per_1m'] + cached * cin + out * price['output_per_1m']) / 1e6, 6)


def call(body, key, timeout=180):
    req = urllib.request.Request(API, data=json.dumps(body).encode(), method='POST',
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r), r.headers.get('x-request-id'), time.time() - t0
    except urllib.error.HTTPError as e:
        txt = e.read().decode('utf-8', 'replace').replace(key, '***')
        return e.code, {'error': txt[:1000]}, e.headers.get('x-request-id'), time.time() - t0


def output_text(resp):
    out = []
    for item in resp.get('output', []):
        if item.get('type') == 'message':
            out += [c.get('text', '') for c in item.get('content', []) if c.get('type') == 'output_text']
    return ''.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='gpt-6.2-sol')
    ap.add_argument('--effort', default='low')
    ap.add_argument('--detail', default='auto', choices=['low', 'high', 'auto'])
    ap.add_argument('--max-output-tokens', type=int, default=2048)  # 추론 토큰 포함 상한
    ap.add_argument('--run', action='store_true', help='실제 유료 추론. 없으면 dry-run')
    a = ap.parse_args()
    assert a.effort == 'low', 'reasoning effort 는 low 로 고정'

    prompt_sha = check_prompt_matches_source()
    points = load_points()
    price = load_pricing(a.model)
    plan = []
    for pid, fs in points:
        body, hashes = build_body(a.model, fs, a.effort, a.detail, a.max_output_tokens)
        audit_body(body, pid)
        plan.append((pid, body, hashes, len(json.dumps(body))))
    print(f'prompt sha256 {prompt_sha[:16]}… (core3_fold.PROMPT 와 일치)')
    for pid, _, h, n in plan:
        print(f'  {pid}: frames={len(h)} body={n/1e6:.2f} MB')
    print(f'points={len(plan)} frames={sum(len(h) for _, _, h, _ in plan)} model={a.model} effort={a.effort} detail={a.detail}')
    print('pricing:', {k: price[k] for k in ('input_per_1m', 'cached_input_per_1m', 'output_per_1m')} if price else '미설정 → 토큰만 기록')
    if price:
        # 추정치. gpt-6.2-sol 이미지 토큰 규칙은 공식 문서에 없음 → gpt-5.6-sol 규칙(32px 패치 수 × 1.2)을 대용으로 씀
        from math import ceil
        from PIL import Image
        img_tok = 0
        for _, fs in points:
            for f in fs:
                w, h = Image.open(f).size
                img_tok += ceil(ceil(w / 32) * ceil(h / 32) * 1.2)
        inp = img_tok + 200 * len(plan)  # 프롬프트(~100)·메시지 오버헤드를 넉넉히 200/포인트
        for label, per in (('출력 500토큰/포인트 가정', 500), ('출력 상한 도달(최악)', a.max_output_tokens)):
            out = per * len(plan)
            usd = (inp * price['input_per_1m'] + out * price['output_per_1m']) / 1e6
            print(f'  예상 비용[{label}]: 입력≈{inp} (이미지 {img_tok}) + 출력 {out} 토큰 → ${usd:.4f}')
    if not a.run:
        print('DRY-RUN: API 호출 안 함'); return

    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise SystemExit('OPENAI_API_KEY 없음')
    RUNS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    out_p, meta_p = RUNS / f'{a.model}_{stamp}.jsonl', RUNS / f'{a.model}_{stamp}_meta.json'
    assert not out_p.exists() and not meta_p.exists()
    tot = {'input_tokens': 0, 'cached_tokens': 0, 'output_tokens': 0, 'reasoning_tokens': 0, 'cost_usd': 0.0 if price else None}
    with out_p.open('x', encoding='utf-8') as fo:
        for pid, body, hashes, _ in plan:
            status, resp, rid, dt = call(body, key)
            usage = resp.get('usage') if status == 200 else None
            c = cost_usd(usage, price)
            if usage and price and usage.get('input_tokens', 0) > price.get('long_context_threshold_tokens', 10**12):
                print('경고: 긴 문맥 단가 구간(>272K) — cost_usd 는 단문맥 단가라 과소 추정', flush=True)
            rec = {'point_id': pid, 'model': a.model, 'resolved_model': resp.get('model'), 'http_status': status,
                   'request_id': rid, 'seconds': round(dt, 2), 'response_status': resp.get('status'), 'incomplete_details': resp.get('incomplete_details'),
                   'raw_output': output_text(resp) if status == 200 else None, 'error': resp.get('error') if status != 200 else None,
                   'usage': usage, 'cost_usd': c, 'frame_sha256': hashes}
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); fo.flush()
            if usage:
                tot['input_tokens'] += usage.get('input_tokens', 0)
                tot['cached_tokens'] += (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)
                tot['output_tokens'] += usage.get('output_tokens', 0)
                tot['reasoning_tokens'] += (usage.get('output_tokens_details') or {}).get('reasoning_tokens', 0)
                if price and c is not None:
                    tot['cost_usd'] = round(tot['cost_usd'] + c, 6)
            print(pid, status, rec['raw_output'] or rec['error'], usage and usage.get('total_tokens'), c, flush=True)
            if status in (401, 403, 404) or (status == 429 and 'insufficient_quota' in str(rec['error'])):
                print('권한/모델/크레딧 오류 — 중단'); break
    meta = {'model': a.model, 'effort': a.effort, 'detail': a.detail, 'max_output_tokens': a.max_output_tokens,
            'prompt_sha256': prompt_sha, 'frames_dir': str(FRAMES), 'manifest_sha256': sha(MANIFEST.read_bytes()),
            'pricing': price, 'totals': tot, 'sent_to_api': 'prompt + frame images only (no labels, no prior predictions, no point ids)',
            'finished_at': datetime.now().isoformat(timespec='seconds')}
    with meta_p.open('x', encoding='utf-8') as fm:
        json.dump(meta, fm, ensure_ascii=False, indent=1)
    print('TOTAL', tot, '→', out_p.name)


if __name__ == '__main__':
    main()
