"""8771 데모 실제 브라우저 확인(Firefox headless + Marionette, 표준 라이브러리만 사용; 새 설치 없음).
사전: demo_tvl_server.py --port 8771 실행 중, Firefox 가 --marionette 로 2828 에서 대기.
출력: browser_check/results.json, browser_check/shots/*.png"""
import base64, json, socket, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; SHOTS = HERE / 'shots'; SHOTS.mkdir(exist_ok=True)
DATA = json.loads((HERE.parent / 'demo_tvl_data.json').read_text()); BY = {x['id']: x for x in DATA['items']}
URL = 'http://127.0.0.1:8771/'


class M:
    def __init__(self, port=2828):
        for _ in range(60):
            try: self.s = socket.create_connection(('127.0.0.1', port), timeout=60); break
            except OSError: time.sleep(1)
        self.buf = b''; self.id = 0; self._read()

    def _read(self):
        while b':' not in self.buf: self.buf += self.s.recv(65536)
        n, rest = self.buf.split(b':', 1); n = int(n)
        while len(rest) < n: rest += self.s.recv(1 << 20)
        self.buf = rest[n:]; return json.loads(rest[:n])

    def cmd(self, name, params=None):
        self.id += 1; m = json.dumps([0, self.id, name, params or {}]).encode()
        self.s.sendall(str(len(m)).encode() + b':' + m)
        while True:
            r = self._read()
            if r[0] == 1 and r[1] == self.id:
                if r[2]: raise RuntimeError(f'{name}: {r[2]}')
                return r[3]

    def js(self, script, args=None):
        return self.cmd('WebDriver:ExecuteScript', {'script': script, 'args': args or []})['value']

    def shot(self, name):
        b = self.cmd('WebDriver:TakeScreenshot', {'full': True})['value']; p = SHOTS / name; p.write_bytes(base64.b64decode(b)); return str(p)


def wait(m, script, timeout=20, args=None):
    t = time.time()
    while time.time() - t < timeout:
        v = m.js(script, args)
        if v: return v
        time.sleep(0.3)
    return None


def open_item(m, iid):
    m.js("document.querySelector(`#list li[data-id='${arguments[0]}']`).click();", [iid])
    return wait(m, "const h=document.querySelector('#detail h2'); return h && h.textContent.startsWith(arguments[0]);", 15, [iid])


def detail(m):
    return m.js("""const d=document.querySelector('#detail'); const b=[...d.querySelectorAll('.box')];
      return {boxes:b.map(x=>x.innerText), cm:(d.querySelector('.cm')||{}).innerText, h2:d.querySelector('h2').innerText,
              saved_tags:d.querySelectorAll('.saved-tag').length, live_tags:d.querySelectorAll('.live-tag').length};""")


def video_check(m):
    m.js("const v=document.querySelector('#vid'); v.muted=true; window.__perr=null; v.play().catch(e=>window.__perr=String(e));")
    time.sleep(3.5)
    return m.js("""const v=document.querySelector('#vid'); return {readyState:v.readyState, currentTime:v.currentTime, paused:v.paused,
      videoWidth:v.videoWidth, videoHeight:v.videoHeight, duration:v.duration, error:v.error?v.error.code:null, play_error:window.__perr,
      canPlayH264:v.canPlayType('video/mp4; codecs="avc1.42E01E"')};""")


def main():
    R = {'checks': {}}; m = M()
    m.cmd('WebDriver:NewSession', {'capabilities': {'alwaysMatch': {'acceptInsecureCerts': True}}})
    m.cmd('WebDriver:SetWindowRect', {'width': 1440, 'height': 1000})
    m.cmd('WebDriver:Navigate', {'url': URL})
    n = wait(m, "return document.querySelectorAll('#list li').length;")
    head = m.js("return {title:document.title, banner:[...document.querySelectorAll('header .banner')].map(x=>x.innerText)};")
    R['checks']['1_page'] = {'list_items': n, 'expected': len(DATA['items']), **head, 'ok': n == len(DATA['items'])}

    val = [x for x in DATA['items'] if x['dataset'].startswith('TennisVL')]
    a = next(x for x in val if x['video'] and x['qwen']['fields'].get('last_shot') in ('포핸드', '백핸드'))
    b = next(x for x in val if x['video'] and x['id'] != a['id'] and x['qwen']['fields'].get('point_winner') != a['qwen']['fields'].get('point_winner'))
    open_item(m, a['id']); da = detail(m); vc = video_check(m)
    R['checks']['2_video'] = {**vc, 'ok': bool(vc['currentTime'] > 0.5 and vc['videoWidth'] > 0 and vc['error'] is None)}
    R['shots'] = [m.shot('01_val_point_playing.png')]

    open_item(m, b['id']); db = detail(m)
    def matches(d, x):
        return (x['commentary'] == d['cm'] and f"득점: {x['qwen']['fields'].get('point_winner')}" in d['boxes'][1]
                and json.dumps(x['qwen']['fields'], ensure_ascii=False, separators=(',', ':')) in d['boxes'][1])
    R['checks']['3_point_switch'] = {'a': a['id'], 'b': b['id'], 'a_ui_matches_saved': matches(da, a), 'b_ui_matches_saved': matches(db, b),
                                     'commentary_a': da['cm'], 'commentary_b': db['cm'], 'ok': matches(da, a) and matches(db, b) and da['cm'] != db['cm']}
    R['shots'].append(m.shot('02_val_point_switched.png'))

    lastword = all(w not in da['cm'] for w in ('포핸드', '백핸드', '마지막 타구'))
    R['checks']['4_last_shot_uncertain'] = {'pred_last_shot': a['qwen']['fields'].get('last_shot'), 'commentary': da['cm'],
                                            'omitted_in_saved_commentary': lastword, 'note_shown': '불확실' in da['boxes'][3]}
    # 실시간 연결기 패널: 미리 채워진 값으로 실행했을 때
    open_item(m, a['id'])
    m.js("document.querySelector('#l_go').click();")
    live = wait(m, "const t=document.querySelector('#l_out').innerText; return t.length>5 && t;")
    lj = json.loads(live) if live else {}
    R['checks']['4_last_shot_uncertain']['live_panel_prefilled_last_shot'] = m.js("return document.querySelector('#l_l').value;")
    R['checks']['4_last_shot_uncertain']['live_panel_text'] = lj.get('text')
    R['checks']['4_last_shot_uncertain']['live_panel_omits'] = bool(lj) and all(w not in (lj.get('text') or '') for w in ('포핸드', '백핸드'))
    R['checks']['4_last_shot_uncertain']['ok'] = lastword and R['checks']['4_last_shot_uncertain']['note_shown']
    R['shots'].append(m.shot('03_live_bridge_panel.png'))

    gs = [x for x in DATA['items'] if x['dataset'].startswith('그랜드슬램')]
    g_unk = next(x for x in gs if x['final_winner'] == 'unknown' and x['video']); g_ok = next(x for x in gs if x['final_winner'] != 'unknown' and x['video'])
    open_item(m, g_unk['id']); du = detail(m); R['shots'].append(m.shot('04_gs_ocr_unknown_hold.png'))
    open_item(m, g_ok['id']); dk = detail(m)
    R['checks']['5_gs_ocr'] = {'unknown_item': g_unk['id'], 'unknown_ui': du['boxes'][0][:200], 'unknown_route_hold': '해설 경로: hold' in du['boxes'][3],
                               'experimental_label': '실험적' in m.js("return document.querySelector(`#list li[data-id='${arguments[0]}']`).innerText;", [g_unk['id']]),
                               'detail_note': m.js("return document.querySelector('#detail .note').innerText;"),
                               'decided_item': g_ok['id'], 'decided_ui_ocr': dk['boxes'][0][:200], 'decided_route': dk['boxes'][3][:60]}
    R['checks']['5_gs_ocr']['ok'] = R['checks']['5_gs_ocr']['unknown_route_hold'] and R['checks']['5_gs_ocr']['experimental_label']
    R['checks']['6_saved_vs_live'] = {'banner': head['banner'], 'saved_tags_in_detail': da['saved_tags'], 'live_tags_in_detail': da['live_tags'],
                                      'ok': da['saved_tags'] >= 3 and da['live_tags'] == 1 and '실시간 모델 추론 아님' in ' '.join(head['banner'])}
    (HERE / 'results.json').write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print(json.dumps(R, ensure_ascii=False, indent=1))
    m.cmd('WebDriver:DeleteSession')


if __name__ == '__main__':
    main()
