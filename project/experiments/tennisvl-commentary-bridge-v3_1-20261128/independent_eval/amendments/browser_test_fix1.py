_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
import sys, time, json
sys.path.insert(0, (_WS + '/tennis-commentary/service-demo-tvl-20261128/browser_check'))
import check_demo_browser as C
SP = '/tmp/scratch'
m = C.M(); m.cmd('WebDriver:NewSession', {'capabilities': {}})


def page(code):   # 페이지 문맥에서 실행(마리오넷 샌드박스가 아닌)
    m.js("const s=document.createElement('script'); s.textContent=arguments[0]; document.body.appendChild(s); s.remove();", [code])


def lines(d): return sum(1 for _ in open(f'{SP}/{d}/R1_log.jsonl'))


def nav(port, rater='R1'):
    m.cmd('WebDriver:Navigate', {'url': f'http://127.0.0.1:{port}/index.html?rater={rater}'})
    C.wait(m, "return document.querySelectorAll('form.f1').length===108", timeout=60)
    page("window.__of=window.fetch; window.__n=0; window.fetch=function(u,o){ if(String(u).includes('/api/save')){ window.__n++; document.body.dataset.posts=window.__n; } return window.__of.apply(window, arguments); };")


def posts(): return int(m.js("return document.body.dataset.posts||0"))
def f1(pos): return f"document.querySelectorAll('form.f1')[{pos-1}]"


def fill1(pos):
    return m.js(f"""const f={f1(pos)}; for (const n of ['A_natural','B_natural','A_broadcast','B_broadcast']) f.querySelector(`input[name=${{n}}][value='3']`).checked=true;
      f.querySelector("input[name=preference][value='동률']").checked=true; return f.dataset.id;""")


def click1(pos, times=1): m.js(f"const b={f1(pos)}.querySelector('button'); for(let i=0;i<{times};i++) b.click();")


def fill2_click(pos):
    m.js(f"""const f=document.querySelectorAll('section.card')[{pos-1}].querySelector('form.f2'); for (const s of ['A','B']) {{ for (const k of ['winner','server','count']) f.querySelector(`input[name=${{s}}_${{k}}][value='맞음']`).checked=true; f.querySelector(`input[name=${{s}}_misleading][value='없음']`).checked=true; }} f.querySelector('button').click();""")


def video_after_save(pos, iid):
    page(f"""document.body.dataset.vt=''; const t=performance.now(); document.querySelectorAll('form.f1')[{pos-1}].querySelector('button').click();
      setTimeout(()=>window.__of('/video/{iid}?rater=R1',{{headers:{{Range:'bytes=0-'}}}}).then(r=>r.arrayBuffer()).then(()=>{{document.body.dataset.vt=Math.round(performance.now()-t);}}), 30);""")
    return C.wait(m, "return document.body.dataset.vt", timeout=180)


R = {}
# ---------- 수정 전(8797, 백업한 원래 app.js) ----------
nav(8797); seq = []; L0 = lines('res_old2')
for pos in (34, 35, 36, 37, 38, 39):
    fill1(pos); b = posts(); click1(pos); time.sleep(3); seq.append(posts() - b)
R['OLD_posts_per_click(34..39)'] = seq
iid = fill1(40); R['OLD_video_ms_after_save'] = video_after_save(40, iid); time.sleep(3)
R['OLD_server_records_added'] = lines('res_old2') - L0
# ---------- 수정 후(8798) ----------
nav(8798); L0 = lines('res_new2')
R['restore_prog'] = m.js("return document.getElementById('prog').textContent")
R['restore_prefilled_pos1_checked'] = m.js(f"return {f1(1)}.querySelectorAll('input:checked').length")
R['restore_stage2_forms'] = m.js("return document.querySelectorAll('form.f2').length")
seq = []
for pos in (34, 35, 36):
    fill1(pos); b = posts(); click1(pos); time.sleep(1.2); seq.append(posts() - b)
for pos in (10, 11):
    b = posts(); fill2_click(pos); time.sleep(1.2); seq.append(posts() - b)
R['NEW_posts_per_click(34,35,36,s2@10,11)'] = seq
fill1(37); b = posts(); click1(37, 5); m.js(f"const f={f1(37)}; f.requestSubmit(); f.requestSubmit();"); time.sleep(2)
R['NEW_rapid(click5+submit2)_posts'] = posts() - b
m.js("document.querySelectorAll('section.card')[33].querySelector('video').dataset.tag='orig'")
b = posts(); click1(34); time.sleep(1.2); s1 = m.js("return document.querySelectorAll('section.card')[33].querySelector('video').dataset.tag||'NEW'")
fill2_click(34); time.sleep(1.2); s2 = m.js("return document.querySelectorAll('section.card')[33].querySelector('video').dataset.tag||'NEW'")
R['NEW_video_element_kept(resave_s1, save_s2, posts)'] = [s1, s2, posts() - b]
fill1(38); page("window.__fail=1; const f0=window.fetch; window.fetch=function(u,o){ if(window.__fail && String(u).includes('/api/save')){ window.__fail=0; return Promise.reject(new TypeError('network down')); } return f0.apply(window, arguments); };")
nl = lines('res_new2'); click1(38); time.sleep(1)
R['fail1(status,btn_disabled,checked_kept)'] = m.js(f"const f={f1(38)}; return [f.querySelector('.status').textContent, f.querySelector('button').disabled, f.querySelectorAll('input:checked').length]")
R['fail1_server_records'] = lines('res_new2') - nl
click1(38); time.sleep(1.5); R['retry1(status, records_added)'] = [m.js(f"return {f1(38)}.querySelector('.status').textContent"), lines('res_new2') - nl]
m.js(f"{f1(39)}.querySelector(\"input[name=A_natural][value='4']\").checked=true;"); click1(39); time.sleep(1)
R['fail2_server400(status,btn_disabled)'] = m.js(f"const f={f1(39)}; return [f.querySelector('.status').textContent, f.querySelector('button').disabled]")
fill1(39); click1(39); time.sleep(1.5); R['retry2'] = m.js(f"return {f1(39)}.querySelector('.status').textContent")
iid = fill1(40); R['NEW_video_ms_after_save'] = video_after_save(40, iid); time.sleep(1)
R['NEW_server_records_added'] = lines('res_new2') - L0; R['NEW_page_posts_total'] = posts()
R['prog_after'] = m.js("return document.getElementById('prog').textContent")
R['blind_leak'] = m.js("return /v3_1|\\bv2\\b|\\bv3\\b|A_is|manifest/.test(document.body.innerText)")
nav(8798); R['after_reload_prog'] = m.js("return document.getElementById('prog').textContent"); R['after_reload_scrollY>0'] = m.js("return window.scrollY>0")
nav(8798, 'R2'); R['R2_prog'] = m.js("return document.getElementById('prog').textContent")
print(json.dumps(R, ensure_ascii=False, indent=1))
