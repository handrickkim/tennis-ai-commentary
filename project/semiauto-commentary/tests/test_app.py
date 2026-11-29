from __future__ import annotations
from pathlib import Path
from copy import deepcopy
from collections import Counter
import csv,hashlib,http.client,json,sys,threading,unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from domain import Repository,generate_template,validate_events
from server import LocalServer,DEFAULT_DATASET,DEFAULT_ORACLE,PROJECT,byte_range,RangeError

class TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.repo=Repository(DEFAULT_DATASET,DEFAULT_ORACLE,PROJECT)
    def test_all18_and_review_flags_unchanged(self):
        self.assertEqual(self.repo.summary()['total'],18);self.assertEqual(self.repo.summary()['reviewed'],11);self.assertEqual(self.repo.summary()['draft'],7)
        before=deepcopy(self.repo.records)
        for cid,r in self.repo.records.items():
            t=generate_template(r);self.assertFalse(t['validation']['errors'],cid);self.assertFalse(t['validation']['warnings'],cid);self.assertEqual(t['commentary_reviewed'],r['commentary_reviewed']);self.assertEqual(t['confirmed_data_eligible'],r['commentary_reviewed']);self.assertFalse(t['template_human_reviewed']);self.assertFalse(t['qwen_auto_adopted'])
        self.assertEqual(self.repo.records,before)
    def test_long_rally_boundary9_10(self):
        for n,want in [(9,False),(10,True)]:
            r=deepcopy(self.repo.records['M02_P03']);r['shot_sequence']=r['shot_sequence'][:n];r['shot_count']=n;r['point_winner']=r['shot_sequence'][-1]['player_position'];t=generate_template(r)
            self.assertFalse(t['validation']['errors']);self.assertEqual(t['long_rally'],want);self.assertEqual('긴 랠리 끝에' in t['text'],want)
    def test_all_long_membership(self):
        actual=[]
        for cid,r in self.repo.records.items():
            t=self.repo.templates[cid];wanted=r['finish_type']!='더블폴트' and isinstance(r.get('shot_count'),int) and r['shot_count']>=10
            self.assertEqual(t['long_rally'],wanted,cid);self.assertEqual('긴 랠리 끝에' in t['text'],wanted,cid)
            if wanted:actual.append(cid)
        self.assertEqual(len(actual),9)
    def test_double_fault_no_rally(self):
        t=self.repo.templates['M04_P03'];self.assertIn('첫 번째 서브',t['text']);self.assertIn('두 번째 서브도 폴트',t['text']);self.assertIn('랠리 없이 더블폴트로 위쪽 선수가 득점',t['text']);self.assertNotIn('긴 랠리',t['text']);self.assertNotIn('2구째',t['text']);self.assertFalse(t['long_rally'])
    def test_all_winners_actor_and_last_technique(self):
        checked=0
        for cid,r in self.repo.records.items():
            if r['finish_type']!='위너':continue
            checked+=1;self.assertEqual(r['point_winner'],r['shot_sequence'][-1]['player_position']);last=self.repo.templates[cid]['statements'][-1]['text'];self.assertIn(r['point_winner']+' 선수가',last);self.assertIn('위너로 득점합니다',last)
        self.assertEqual(checked,13)
    def test_out_loser_and_winner_separate(self):
        r=self.repo.records['M02_P05'];self.assertEqual(r['point_winner'],'아래쪽');self.assertEqual(r['shot_sequence'][-1]['player_position'],'위쪽');self.assertIn('위쪽 선수의 백핸드 스트로크가 아웃되면서 아래쪽 선수가 득점합니다.',self.repo.templates['M02_P05']['text'])
    def test_all_net_errors_loser_and_winner_separate(self):
        count=0
        for cid,r in self.repo.records.items():
            if r['finish_type']!='네트 실수':continue
            count+=1;last=self.repo.templates[cid]['statements'][-1]['text'];self.assertIn(r['shot_sequence'][-1]['player_position']+' 선수의',last);self.assertIn('네트에 걸리면서 '+r['point_winner']+' 선수가 득점',last);self.assertNotEqual(r['point_winner'],r['shot_sequence'][-1]['player_position'])
        self.assertEqual(count,3)
    def test_key_drop_and_both_volleys_order(self):
        t=self.repo.templates['M04_P02'];self.assertIn('아래쪽 선수의 포핸드 드롭샷과 양쪽 선수의 포핸드 발리가 이어집니다.',t['text']);self.assertLess(t['text'].index('드롭샷'),t['text'].index('발리'));self.assertLess(t['text'].index('발리'),t['text'].index('네트'));self.assertEqual(t['statements'][1]['source_orders'],[7,9,10])
    def test_three_shot_down_the_line(self):
        self.assertIn('아래쪽 선수가 3구째 포핸드 다운더라인 위너로 득점합니다.',self.repo.templates['M03_P04']['text'])
    def test_drafts_copy_the_status(self):
        draft=[]
        for cid,r in self.repo.records.items():
            t=self.repo.templates[cid]
            if not r['commentary_reviewed']:draft.append(cid);self.assertTrue(t['copy_text'].startswith('[미검수 초안] '));self.assertFalse(t['confirmed_data_eligible'])
            else:self.assertFalse(t['copy_text'].startswith('[미검수'))
        self.assertEqual(len(draft),7)
    def test_unknowns_not_inferred(self):
        r=deepcopy(self.repo.records['M03_P04']);r['point_winner']=None;r['server_position']=None;t=generate_template(r)
        self.assertTrue(t['validation']['warnings']);self.assertIn('득점 선수는 확인되지 않았습니다',t['text']);self.assertIn('서브 선수의 위치는 확인되지 않았습니다',t['text']);self.assertFalse(t['confirmed_data_eligible'])
        r=deepcopy(self.repo.records['M04_P02']);r['shot_sequence'][-1]['player_position']=None;t=generate_template(r)
        self.assertIn('실수한 선수 또는 타구는 확인되지 않았습니다',t['text']);self.assertNotIn('아래쪽 선수의 백핸드 슬라이스가 네트',t['text'])
    def test_unknown_count_no_assumed_long_rally(self):
        r=deepcopy(self.repo.records['M04_P01']);r['shot_count']=None;t=generate_template(r);self.assertFalse(t['long_rally']);self.assertNotIn('긴 랠리',t['text']);self.assertTrue(t['validation']['warnings'])
    def test_contradictory_outcome_blocked(self):
        r=deepcopy(self.repo.records['M04_P02']);r['point_winner']='아래쪽';t=generate_template(r);self.assertEqual(t['status'],'blocked');self.assertNotIn('득점합니다',t['text']);self.assertTrue(t['validation']['errors'])
        r=deepcopy(self.repo.records['M03_P04']);r['point_winner']='위쪽';self.assertEqual(generate_template(r)['status'],'blocked')
    def test_double_fault_count_cannot_make_long_rally(self):
        r=deepcopy(self.repo.records['M04_P03']);r['shot_count']=20;r['rally_shot_count']=20;t=generate_template(r);self.assertEqual(t['status'],'blocked');self.assertFalse(t['long_rally']);self.assertNotIn('긴 랠리',t['text'])
    def test_double_fault_both_failures_required(self):
        r=deepcopy(self.repo.records['M04_P03']);r['shot_sequence'][1]['result']=None;t=generate_template(r);self.assertEqual(t['status'],'blocked')
    def test_reference_commentary_not_used_to_generate(self):
        r=deepcopy(self.repo.records['M03_P04']);before=generate_template(r)['text'];r['commentary']='제공되지 않은 선수 이름과 잘못된 결과';self.assertEqual(generate_template(r)['text'],before)
    def test_qwen_never_final_source(self):
        entries=0;conflicts=0
        for cid in self.repo.records:
            d=self.repo.detail(cid);self.assertEqual(d['final_source'],'rule_template');self.assertEqual(d['template']['source'],'rule_template')
            for q in d['qwen']:
                entries+=1;conflicts+=q['known_reference_conflict'];self.assertFalse(q['auto_adopted']);self.assertFalse(q['verified_for_final']);self.assertTrue(q['oracle_events_provided'])
        self.assertEqual(entries,6);self.assertGreater(conflicts,0)

class RangeUnitTests(unittest.TestCase):
    def test_ranges(self):
        self.assertEqual(byte_range(None,100),(0,99,False));self.assertEqual(byte_range('bytes=0-9',100),(0,9,True));self.assertEqual(byte_range('bytes=50-',100),(50,99,True));self.assertEqual(byte_range('bytes=-10',100),(90,99,True));self.assertEqual(byte_range('bytes=90-999',100),(90,99,True))
    def test_bad_ranges(self):
        for r in ['bytes=100-','bytes=90-80','bytes=-0','bytes=0-1,4-6','items=0-10','bytes=-','bytes=bad']:
            with self.subTest(r=r),self.assertRaises(RangeError):byte_range(r,100)

class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo=Repository(DEFAULT_DATASET,DEFAULT_ORACLE,PROJECT);cls.server=LocalServer(cls.repo,0);cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start();cls.base='http://127.0.0.1:'+str(cls.server.server_port)
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def get(self,path,headers=None,method='GET'):
        with urlopen(Request(self.base+path,headers=headers or {},method=method),timeout=10) as r:return r.status,dict(r.headers),r.read()
    def test_api_all18(self):
        status,headers,data=self.get('/api/clips');rows=json.loads(data);self.assertEqual(status,200);self.assertEqual(len(rows),18)
        for row in rows:
            detail=json.loads(self.get('/api/clips/'+row['clip_id'])[2]);self.assertEqual(detail['commentary_reviewed'],row['commentary_reviewed']);self.assertEqual(detail['final_source'],'rule_template');self.assertTrue(detail['read_only'])
        self.assertEqual(json.loads(self.get('/api/health')[2])['GPU_inference'],False)
    def test_static_assets_and_csp(self):
        for path in ['/','/assets/app.js','/assets/style.css']:
            s,h,b=self.get(path);self.assertEqual(s,200);self.assertGreater(len(b),200);self.assertIn('Content-Security-Policy',h)
    def test_video_head_all18(self):
        for cid in self.repo.records:
            s,h,b=self.get('/video/'+cid,method='HEAD');self.assertEqual(s,200);self.assertEqual(h['Content-Type'],'video/webm' if self.repo.playback_path(cid).suffix=='.webm' else 'video/mp4');self.assertEqual(h['Accept-Ranges'],'bytes');self.assertEqual(int(h['Content-Length']),self.repo.playback_path(cid).stat().st_size);self.assertEqual(b,b'')
    def test_range_bytes_all18_match_original(self):
        for cid in self.repo.records:
            path=self.repo.playback_path(cid);size=path.stat().st_size
            for value,start,end in [('bytes=0-1023',0,1023),('bytes=-1024',size-1024,size-1)]:
                s,h,b=self.get('/video/'+cid,{'Range':value});self.assertEqual(s,206);self.assertEqual(h['Content-Range'],f'bytes {start}-{end}/{size}')
                with path.open('rb') as f:f.seek(start);expected=f.read(end-start+1)
                self.assertEqual(b,expected)
    def test_original_download_preserved(self):
        cid='M03_P04';s,h,b=self.get('/original/'+cid,{'Range':'bytes=0-1023'});self.assertEqual(s,206);self.assertEqual(h['Content-Type'],'video/mp4');self.assertIn('attachment',h['Content-Disposition']);self.assertEqual(b,self.repo.video_path(cid).read_bytes()[:1024])
    def test_preview_kind_and_counts(self):
        self.assertEqual(len(self.repo.preview_records),18)
        for cid in self.repo.records:
            d=self.repo.detail(cid);self.assertTrue(d['video_is_preview']);self.assertEqual(d['original_video_url'],'/original/'+cid)
            p=self.repo.preview_records[cid];self.assertEqual(p['source_frame_count'],p['preview_frame_count']);self.assertFalse(p['uses_GPU'])
    def test_unsatisfiable_range(self):
        with self.assertRaises(HTTPError) as cm:self.get('/video/M03_P04',{'Range':'bytes=999999999999-'})
        self.assertEqual(cm.exception.code,416)
    def test_unknown_and_traversal(self):
        for path in ['/api/clips/M99_P99','/video/M99_P99','/../domain.py','/assets/../domain.py','/video/../../etc/passwd','/api/clips/..%2F..%2Fetc%2Fpasswd']:
            with self.subTest(path=path),self.assertRaises(HTTPError) as cm:self.get(path)
            self.assertEqual(cm.exception.code,404)
    def test_external_host_and_write_rejected(self):
        with self.assertRaises(HTTPError) as cm:self.get('/api/clips',{'Host':'outside.example'})
        self.assertEqual(cm.exception.code,403)
        with self.assertRaises(HTTPError) as cm:self.get('/api/clips',method='POST')
        self.assertEqual(cm.exception.code,405)
    def test_loopback_binding(self):self.assertEqual(self.server.server_address[0],'127.0.0.1')

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]);result=unittest.TextTestRunner(verbosity=2).run(suite)
    data={'tests_run':result.testsRun,'success':result.wasSuccessful(),'failures':len(result.failures),'errors':len(result.errors),'coverage':['all18 events+review11/draft7','long threshold9/10','all4finish types','uncertainty and contradictions','no Qwen auto adoption','HTTP/HEAD/Range/whitelist/loopback']}
    (ROOT/'artifacts/unit_http_test_results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    raise SystemExit(not result.wasSuccessful())
