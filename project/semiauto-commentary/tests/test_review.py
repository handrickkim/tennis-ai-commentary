"""Tests for commentary edits, human review of the 7 draft points, event-issue blocking and export.
All state and exports go to a temporary directory; the real review_data/ and datasets/ are never touched."""
from __future__ import annotations
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from zipfile import ZipFile
import csv, hashlib, io, json, os, shutil, sys, tempfile, threading, unittest
from unittest import mock
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from domain import Repository
from server import LocalServer, DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT, DEFAULT_STATE
from review_store import ReviewStore, ValidationError, ConflictError, CHECK_KEYS
import review_store

DRAFTS = ['M01_P01', 'M01_P02', 'M01_P03', 'M01_P04', 'M01_P05', 'M02_P01', 'M02_P02']
ALL_TRUE = {k: True for k in CHECK_KEYS}
REPO = Repository(DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT)
SOURCE_SHA = hashlib.sha256(Path(DEFAULT_DATASET).read_bytes()).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='review-test-'))
        self.state = self.tmp / 'state'; self.exports = self.tmp / 'exports'
        self.store = ReviewStore(REPO, self.state, self.exports)
    def tearDown(self):
        for p in self.exports.glob('*/*'):
            os.chmod(p, 0o660)
        shutil.rmtree(self.tmp, ignore_errors=True)
    def reload(self):
        return ReviewStore(REPO, self.state, self.exports)
    def complete(self, store, cid, reviewer='검수자'):
        text = store.detail(cid)['current_commentary']['text']
        return store.update_review(cid, {'action': 'complete', 'checklist': ALL_TRUE, 'reviewer': reviewer,
                                         'comment': '영상 확인', 'commentary_seen': text})


class CommentaryEditTests(Base):
    def test_1_save_and_restore_after_restart(self):
        d = self.store.save_commentary('M03_P04', {'text': '  수정한 해설입니다.  '})
        self.assertEqual(d['current_commentary']['text'], '수정한 해설입니다.')
        self.assertEqual(d['current_commentary']['source'], 'user_edit'); self.assertEqual(d['final_source'], 'user_edit')
        restored = self.reload().detail('M03_P04')
        self.assertEqual(restored['current_commentary']['text'], '수정한 해설입니다.')
        self.assertEqual(restored['template']['text'], REPO.templates['M03_P04']['text'])  # 템플릿과 구분 유지
        doc = json.loads((self.state / 'commentary_edits.json').read_text())
        self.assertEqual(doc['dataset_sha256'], SOURCE_SHA); self.assertIn('M03_P04', doc['items'])

    def test_2_edits_isolated_per_clip(self):
        self.store.save_commentary('M03_P04', {'text': 'A 포인트 해설'})
        self.store.save_commentary('M04_P02', {'text': 'B 포인트 해설'})
        s = self.reload()
        self.assertEqual(s.detail('M03_P04')['current_commentary']['text'], 'A 포인트 해설')
        self.assertEqual(s.detail('M04_P02')['current_commentary']['text'], 'B 포인트 해설')
        for cid in REPO.records:
            if cid not in ('M03_P04', 'M04_P02'):
                self.assertEqual(s.detail(cid)['current_commentary']['source'], 'rule_template', cid)

    def test_3_reset_to_template(self):
        self.store.save_commentary('M01_P01', {'text': '임시 수정'})
        d = self.store.reset_commentary('M01_P01', {})
        self.assertEqual(d['current_commentary']['source'], 'rule_template')
        self.assertEqual(d['current_commentary']['text'], REPO.templates['M01_P01']['text'])
        self.assertNotIn('M01_P01', self.reload().data['edits'])
        # 템플릿과 똑같은 문장을 저장하면 수정본으로 기록하지 않는다
        d = self.store.save_commentary('M01_P01', {'text': REPO.templates['M01_P01']['text']})
        self.assertEqual(d['current_commentary']['source'], 'rule_template')

    def test_4_invalid_inputs_rejected(self):
        for body in [{'text': ''}, {'text': '   \n '}, {'text': 'x' * 1001}, {'text': 123}, {'text': None},
                     {'text': '제어\x00문자'}, {'text': 'ok', 'extra': 1}, [], {'text': '[미검수 초안]  '}]:
            with self.subTest(body=body), self.assertRaises(ValidationError):
                self.store.save_commentary('M03_P04', body)
        self.assertEqual(self.store.save_commentary('M03_P04', {'text': 'x' * 1000})['current_commentary']['text'], 'x' * 1000)
        # 복사용 상태 표시는 저장하지 않는다
        self.assertEqual(self.store.save_commentary('M01_P01', {'text': '[미검수 초안] 본문'})['current_commentary']['text'], '본문')
        for cid in ['M99_P99', '../x', None]:
            with self.subTest(cid=cid), self.assertRaises(KeyError):
                self.store.save_commentary(cid, {'text': 'x'})
        with self.assertRaises(ValidationError):
            self.store.update_review('M01_P01', {'action': 'save', 'checklist': {'server': True}, 'reviewer': '', 'comment': ''})
        with self.assertRaises(ValidationError):
            self.store.update_review('M01_P01', {'action': 'save', 'checklist': {**ALL_TRUE, 'server': 'yes'}, 'reviewer': '', 'comment': ''})
        with self.assertRaises(ValidationError):
            self.store.update_review('M01_P01', {'action': 'delete'})
        with self.assertRaises(ValidationError):
            self.store.add_issue('M01_P01', {'field': 'video_path', 'proposed_value': 'x', 'note': ''})
        with self.assertRaises(ValidationError):
            self.store.add_issue('M01_P01', {'field': 'point_winner', 'proposed_value': ' ', 'note': ''})


class ReviewTests(Base):
    def test_5_exact_seven_drafts_and_original_eleven_kept(self):
        drafts = [c for c, r in REPO.records.items() if r['commentary_reviewed'] is False]
        self.assertEqual(drafts, DRAFTS)
        p = self.store.progress()
        self.assertEqual((p['review_targets'], p['review_completed'], p['original_reviewed'], p['effective_draft']), (7, 0, 11, 7))
        for cid, r in REPO.records.items():
            v = self.store.review_view(cid)
            self.assertEqual(v['reviewable'], not r['commentary_reviewed'], cid)
            self.assertEqual(v['effective_reviewed'], r['commentary_reviewed'], cid)
            if r['commentary_reviewed']:
                with self.assertRaises(ConflictError):
                    self.complete(self.store, cid)
        d = self.complete(self.store, 'M01_P03')
        self.assertEqual(d['review']['state'], 'completed'); self.assertEqual(d['review_label'], '앱 검수 완료')
        self.assertEqual(d['current_commentary']['copy_prefix'], '')  # 검수 완료 후 초안 표시 제거
        p = self.reload().progress()
        self.assertEqual((p['review_completed'], p['effective_reviewed'], p['effective_draft']), (1, 12, 6))
        self.assertEqual(REPO.records['M01_P03']['commentary_reviewed'], False)  # 원본 레코드는 그대로
        d = self.store.update_review('M01_P03', {'action': 'reopen'})
        self.assertEqual(d['review']['state'], 'in_progress')
        with self.assertRaises(ConflictError):
            self.store.update_review('M01_P03', {'action': 'reopen'})

    def test_6_incomplete_checklist_blocks_completion(self):
        text = self.store.detail('M01_P01')['current_commentary']['text']
        for missing in CHECK_KEYS:
            with self.subTest(missing=missing), self.assertRaises(ConflictError):
                self.store.update_review('M01_P01', {'action': 'complete', 'checklist': {**ALL_TRUE, missing: False},
                                                     'reviewer': '검수자', 'comment': '', 'commentary_seen': text})
        with self.assertRaises(ConflictError):  # 검수자 이름 필수
            self.store.update_review('M01_P01', {'action': 'complete', 'checklist': ALL_TRUE, 'reviewer': '  ', 'comment': '', 'commentary_seen': text})
        with self.assertRaises(ConflictError):  # 화면의 해설과 저장된 해설이 다르면 차단
            self.store.update_review('M01_P01', {'action': 'complete', 'checklist': ALL_TRUE, 'reviewer': '검수자', 'comment': '', 'commentary_seen': '다른 문장'})
        self.assertNotEqual(self.reload().review_view('M01_P01')['state'], 'completed')
        d = self.store.update_review('M01_P01', {'action': 'save', 'checklist': {**ALL_TRUE, 'finish': False}, 'reviewer': '검수자', 'comment': '진행 중'})
        self.assertEqual(d['review']['state'], 'in_progress'); self.assertFalse(d['review']['can_complete'])
        self.assertEqual(self.reload().review_view('M01_P01')['comment'], '진행 중')

    def test_7_open_event_issue_blocks_completion(self):
        d = self.store.add_issue('M01_P02', {'field': 'point_winner', 'proposed_value': '아래쪽', 'note': '0:15 확인'})
        issue = d['issues'][0]
        self.assertEqual(issue['original_value'], REPO.records['M01_P02']['point_winner']); self.assertFalse(issue['applied_to_source'])
        self.assertEqual(d['point_winner'], REPO.records['M01_P02']['point_winner'])  # 원본 이벤트 덮어쓰지 않음
        with self.assertRaises(ConflictError):
            self.complete(self.store, 'M01_P02')
        with self.assertRaises(ValidationError):
            self.store.resolve_issue('M01_P02', issue['id'], {'note': ' '})
        self.store.resolve_issue('M01_P02', issue['id'], {'note': '영상 재확인 결과 원본이 맞음'})
        self.assertEqual(self.complete(self.store, 'M01_P02')['review']['state'], 'completed')
        # 완료 후 새 불일치가 기록되면 완료 상태를 유지하지 않는다
        d = self.store.add_issue('M01_P02', {'field': 'shot_sequence', 'proposed_value': '', 'note': '5구 타구 종류 다름'})
        self.assertEqual(d['review']['state'], 'in_progress'); self.assertFalse(d['review']['effective_reviewed'])
        self.assertEqual(d['current_commentary']['copy_prefix'], '[이벤트 확인 필요] ')
        # 원본 검수 11개에도 기록은 가능하지만 상태는 바꾸지 않는다
        d = self.store.add_issue('M03_P04', {'field': 'other', 'proposed_value': '', 'note': '확인 요청'})
        self.assertEqual(d['review']['state'], 'original_reviewed'); self.assertEqual(d['review']['open_issue_count'], 1)

    def test_8_review_and_edit_are_independent(self):
        self.store.save_commentary('M01_P04', {'text': '수정본 A'})
        self.assertEqual(self.store.review_view('M01_P04')['state'], 'not_started')  # 저장만으로 완료되지 않음
        d = self.complete(self.store, 'M01_P04')
        self.assertEqual(d['review']['reviewed_commentary'], '수정본 A')
        d = self.store.save_commentary('M01_P04', {'text': '수정본 B'})
        self.assertEqual(d['review']['state'], 'completed'); self.assertTrue(d['review']['commentary_changed_after_review'])
        d = self.store.reset_commentary('M01_P04', {})
        self.assertEqual(d['review']['state'], 'completed')
        d = self.store.update_review('M01_P04', {'action': 'reopen'})
        self.assertEqual(d['current_commentary']['text'], REPO.templates['M01_P04']['text'])  # 검수 취소가 해설을 바꾸지 않음
        with self.assertRaises(ConflictError):
            self.store.update_review('M01_P05', {'action': 'reopen'})


class StorageAndExportTests(Base):
    def test_atomic_write_keeps_previous_file_on_failure(self):
        self.store.save_commentary('M03_P04', {'text': '첫 저장'})
        before = (self.state / 'commentary_edits.json').read_bytes()
        with mock.patch.object(review_store.os, 'replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.store.save_commentary('M04_P02', {'text': '두 번째'})
        self.assertEqual((self.state / 'commentary_edits.json').read_bytes(), before)
        self.assertEqual([p.name for p in self.state.iterdir() if p.name.endswith('.tmp')], [])

    def test_corrupt_or_foreign_state_refuses_to_start(self):
        self.store.save_commentary('M03_P04', {'text': '저장'})
        path = self.state / 'commentary_edits.json'; good = path.read_text()
        path.write_text(good[:20])
        with self.assertRaises(SystemExit): self.reload()
        path.write_text(good.replace(SOURCE_SHA, '0' * 64))
        with self.assertRaises(SystemExit): self.reload()

    def test_9_export_after_review(self):
        self.store.save_commentary('M01_P01', {'text': '사용자 수정 해설'})
        self.complete(self.store, 'M01_P01', reviewer='홍길동')
        self.store.save_commentary('M03_P04', {'text': '원본 검수 포인트의 수정 해설'})
        self.store.add_issue('M01_P05', {'field': 'finish_type', 'proposed_value': '아웃', 'note': ''})
        result = self.store.export_dataset()
        out = Path(result['export_dir'])
        self.assertEqual(out.parent, self.exports.resolve()); self.assertRegex(out.name, r'^gold-reviewed-\d{8}-\d{6}-[0-9a-f]{8}$')
        rows = [json.loads(l) for l in (out / 'tennis_commentary_reviewed.jsonl').read_text().splitlines()]
        self.assertEqual([r['clip_id'] for r in rows], list(REPO.records))
        by = {r['clip_id']: r for r in rows}
        r = by['M01_P01']
        self.assertTrue(r['commentary_reviewed']); self.assertEqual(r['dataset_status'], 'human_reviewed')
        self.assertEqual(r['commentary'], '사용자 수정 해설'); self.assertEqual(r['final_commentary_source'], 'user_edit')
        self.assertEqual(r['review']['reviewer'], '홍길동'); self.assertEqual(r['provenance']['commentary'], 'semiauto_review_ui_snapshot')
        self.assertEqual(r['provenance']['original_commentary'], REPO.records['M01_P01']['commentary'])
        self.assertFalse(r['provenance']['original_commentary_reviewed']); self.assertFalse(r['final_commentary_is_draft'])
        r = by['M03_P04']
        self.assertEqual(r['commentary'], REPO.records['M03_P04']['commentary'])  # 원본 검수 해설 유지
        self.assertEqual(r['final_commentary'], '원본 검수 포인트의 수정 해설'); self.assertEqual(r['review']['source'], 'original_dataset')
        r = by['M01_P05']
        self.assertFalse(r['commentary_reviewed']); self.assertTrue(r['final_commentary_is_draft'])
        self.assertEqual(r['open_event_issue_count'], 1); self.assertEqual(r['finish_type'], REPO.records['M01_P05']['finish_type'])
        self.assertEqual(sum(r['commentary_reviewed'] for r in rows), 12)
        for cid, src in REPO.records.items():
            for key in ('shot_sequence', 'point_winner', 'finish_type', 'server_position', 'shot_count'):
                self.assertEqual(by[cid][key], src[key])
        table = list(csv.reader(io.StringIO((out / 'review_export.csv').read_bytes().decode('utf-8-sig'))))
        self.assertEqual(len(table), 19); self.assertEqual(table[0][0], 'clip_id')
        self.assertEqual(sum(row[2] == '초안' for row in table[1:]), 6)
        with ZipFile(out / 'review_export.xlsx') as z:
            self.assertIsNone(z.testzip()); wb = z.read('xl/workbook.xml').decode()
            for sheet in ('검수결과', '타구순서', '불일치기록', '요약'): self.assertIn(sheet, wb)
            self.assertIn('홍길동', z.read('xl/worksheets/sheet1.xml').decode())
        manifest = json.loads((out / 'manifest.json').read_text())
        self.assertEqual(manifest['source_dataset_sha256'], SOURCE_SHA); self.assertEqual(manifest['progress']['review_completed'], 1)
        second = self.store.export_dataset()['export_dir']
        self.assertNotEqual(second, result['export_dir']); self.assertTrue((out / 'manifest.json').exists())
        self.assertEqual(hashlib.sha256(Path(DEFAULT_DATASET).read_bytes()).hexdigest(), SOURCE_SHA)


class HTTPReviewTests(Base):
    def setUp(self):
        super().setUp()
        self.server = LocalServer(REPO, 0, self.store)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(); super().tearDown()
    def call(self, path, body=None, method=None, headers=None, raw=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        h = {'Content-Type': 'application/json'} if data is not None else {}
        h.update(headers or {})
        try:
            with urlopen(Request(self.base + path, data=data, headers=h, method=method), timeout=10) as r:
                return r.status, r.read(), dict(r.headers)
        except HTTPError as e:
            return e.code, e.read(), dict(e.headers)

    def test_http_save_restore_and_validation(self):
        s, b, _ = self.call('/api/clips/M03_P04/commentary', {'text': 'HTTP 저장'})
        self.assertEqual(s, 200); self.assertEqual(json.loads(b)['current_commentary']['text'], 'HTTP 저장')
        self.assertEqual(json.loads(self.call('/api/clips/M03_P04')[1])['current_commentary']['text'], 'HTTP 저장')
        cases = [('/api/clips/M03_P04/commentary', {'text': ''}, None, None, 400),
                 ('/api/clips/M03_P04/commentary', {'text': 'a' * 1001}, None, None, 400),
                 ('/api/clips/M99_P99/commentary', {'text': 'x'}, None, None, 404),
                 ('/api/clips/M03_P04/commentary', None, None, None, 400),
                 ('/api/clips/M03_P04/commentary', None, b'{bad json', None, 400),
                 ('/api/clips/M03_P04/commentary', {'text': 'x'}, None, {'Content-Type': 'text/plain'}, 415),
                 ('/api/clips/M03_P04/commentary', {'text': 'x'}, None, {'Origin': 'http://evil.example'}, 403),
                 ('/api/clips/M03_P04/commentary', {'text': 'x'}, None, {'Host': 'evil.example'}, 403),
                 ('/api/clips/M03_P04/commentary', None, b'{"text":"' + b'a' * 40000 + b'"}', None, 413),
                 ('/api/clips/M03_P04/review', {'action': 'complete', 'checklist': ALL_TRUE, 'reviewer': 'x', 'comment': '', 'commentary_seen': ''}, None, None, 409),
                 ('/api/clips/M01_P01/review', {'action': 'complete', 'checklist': {**ALL_TRUE, 'winner': False}, 'reviewer': 'x', 'comment': '', 'commentary_seen': REPO.templates['M01_P01']['text']}, None, None, 409),
                 ('/api/clips', {}, None, None, 405), ('/api/clips/M03_P04', {}, None, None, 405),
                 ('/api/export', {'path': '/etc'}, None, None, 400)]
        for path, body, raw, headers, want in cases:
            if body is None and raw is None:
                raw = b'[]'
            with self.subTest(path=path, want=want):
                self.assertEqual(self.call(path, body, 'POST', headers, raw)[0], want)
        same_origin = {'Origin': self.base}
        self.assertEqual(self.call('/api/clips/M03_P04/commentary/reset', {}, 'POST', same_origin)[0], 200)

    def test_http_review_export_and_download(self):
        text = REPO.templates['M01_P01']['text']
        s, b, _ = self.call('/api/clips/M01_P01/review', {'action': 'complete', 'checklist': ALL_TRUE, 'reviewer': '검수자', 'comment': '', 'commentary_seen': text})
        self.assertEqual(s, 200, b)
        rows = json.loads(self.call('/api/clips')[1]); by = {r['clip_id']: r for r in rows}
        self.assertTrue(by['M01_P01']['effective_reviewed']); self.assertFalse(by['M01_P01']['commentary_reviewed'])
        self.assertEqual(json.loads(self.call('/api/summary')[1])['review_progress']['review_completed'], 1)
        s, b, _ = self.call('/api/export', {}, 'POST'); self.assertEqual(s, 200); res = json.loads(b)
        for name, url in res['files'].items():
            s, body, h = self.call(url); self.assertEqual(s, 200, name); self.assertIn('attachment', h['Content-Disposition'])
            self.assertEqual(body, (Path(res['export_dir']) / name).read_bytes())
        for bad in [f'/api/exports/{res["export_name"]}/..%2F..%2Fstate%2Freview_status.json', '/api/exports/../state/x.json',
                    f'/api/exports/{res["export_name"]}/other.txt', '/api/exports/gold-final-20261121-b49eab7142/tennis_commentary_gold_final.jsonl']:
            with self.subTest(bad=bad):
                self.assertEqual(self.call(bad)[0], 404)

    def test_10_existing_features_kept(self):
        d = json.loads(self.call('/api/clips/M04_P02')[1])
        self.assertEqual(len(d['qwen']), 2); self.assertTrue(all(not q['auto_adopted'] for q in d['qwen']))
        self.assertEqual(d['template']['text'], REPO.templates['M04_P02']['text']); self.assertEqual(d['video_url'], '/video/M04_P02')
        s, body, h = self.call('/video/M04_P02', headers={'Range': 'bytes=0-1023'})
        self.assertEqual(s, 206); self.assertEqual(h['Content-Type'], 'video/webm'); self.assertEqual(len(body), 1024)
        self.assertEqual(self.call('/original/M04_P02', method='HEAD')[0], 200)
        for path in ['/', '/assets/app.js', '/assets/style.css']:
            self.assertEqual(self.call(path)[0], 200)
        health = json.loads(self.call('/api/health')[1])
        self.assertTrue(health['source_dataset_read_only']); self.assertFalse(health['GPU_inference'])
        self.assertEqual(self.server.server_address[0], '127.0.0.1')


class RealStateUntouched(unittest.TestCase):
    def test_tests_do_not_use_real_state_dir(self):
        self.assertFalse(str(DEFAULT_STATE).startswith(tempfile.gettempdir()))
        server = LocalServer(REPO, 0)  # store 미지정 시 임시 폴더 사용
        try:
            self.assertNotEqual(server.store.state_dir, DEFAULT_STATE.resolve())
            self.assertTrue(str(server.store.state_dir).startswith(tempfile.gettempdir()))
        finally:
            server.server_close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
