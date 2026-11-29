"""추가 영상 28개 등록·검수 입력·합본 내보내기 테스트. 실제 review_data/·additional_review_data/는 쓰지 않는다(임시 폴더)."""
from __future__ import annotations
from pathlib import Path
import hashlib, http.client, json, shutil, sys, tempfile, threading, unittest, zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from domain import Repository
from review_store import ReviewStore, CHECK_KEYS, ValidationError, ConflictError
from additional_store import AdditionalStore, COMBINED_FILES, build_record, parse_events
from server import LocalServer, DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT, DEFAULT_ADDITIONAL_VIDEOS

REPO = Repository(DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT)
VIDEOS = DEFAULT_ADDITIONAL_VIDEOS
ALL_CHECKED = {k: True for k in CHECK_KEYS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rally(server='아래쪽', winner='위쪽', finish='네트 실수', shots=None, count=None):
    shots = shots or [('아래쪽', '서브'), ('위쪽', '포핸드 리턴'), ('아래쪽', '백핸드 스트로크')]
    return {'server_position': server, 'point_winner': winner, 'finish_type': finish,
            'shot_count': len(shots) if count is None else count, 'serve_attempts': None,
            'shots': [{'player_position': p, 'shot': s} for p, s in shots]}


def serve_point(finish, server='위쪽', winner=None, attempts=1, count=1):
    return {'server_position': server, 'point_winner': winner or server, 'finish_type': finish,
            'shot_count': count, 'serve_attempts': attempts, 'shots': []}


def double_fault(server='아래쪽', winner='위쪽', count=0):
    return {'server_position': server, 'point_winner': winner, 'finish_type': '더블폴트',
            'shot_count': count, 'serve_attempts': 2, 'shots': []}


# 파일명 후보와 같은 종료 방식의 정상 입력(검수 의견 없이 완료 가능)
VALID_BY_CANDIDATE = {
    '네트 실수': rally(),
    '아웃': rally(finish='아웃'),
    '위너': rally(winner='아래쪽', finish='위너', shots=[('아래쪽', '서브'), ('위쪽', '백핸드 리턴'), ('아래쪽', '포핸드 스트로크 위너')]),
    '서브 에이스': serve_point('서브 에이스'),
    '더블폴트': double_fault(),
}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='additional-test-'))
        self.review = ReviewStore(REPO, self.tmp / 'review_state', self.tmp / 'exports')
        self.store = self.make()

    def make(self):
        return AdditionalStore(VIDEOS, self.tmp / 'add_state', self.tmp / 'exports', self.review)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def body(self, store, cid, events, action='save', commentary='해설 문장입니다.', reviewer='검수자', comment='', checklist=None):
        return {'action': action, 'base_revision': store.detail(cid)['revision'], 'events': events,
                'commentary': commentary, 'reviewer': reviewer, 'comment': comment,
                'checklist': checklist or ALL_CHECKED}

    def complete(self, store, cid, events=None, **kw):
        events = events or VALID_BY_CANDIDATE[store.clips[cid]['filename_finish_candidate']]
        return store.save(cid, self.body(store, cid, events, 'complete', **kw))


class RegistryTests(Base):
    def test_28_registered_separately_with_stable_ids(self):
        clips = self.store.list_clips()
        self.assertEqual(len(clips), 28)
        self.assertEqual([c['clip_id'] for c in clips], [f'ADD_{i:02d}' for i in range(1, 29)])
        self.assertFalse(set(c['clip_id'] for c in clips) & set(REPO.records))   # 기존 18개와 ID 겹침 없음
        counts = self.store.progress()['by_candidate']
        self.assertEqual(counts, {'네트 실수': 7, '아웃': 7, '서브 에이스': 6, '위너': 4, '더블폴트': 4})
        self.assertTrue(all(c['state'] == 'not_started' and not c['confirmed'] and c['finish_type'] is None for c in clips))
        d = self.store.detail('ADD_15')
        self.assertEqual(d['source_filename'], 'Serve_ace1.mp4')
        self.assertTrue(d['candidate_is_unconfirmed'])
        self.assertIsNone(d['events']['finish_type'])   # 파일명 후보를 값으로 미리 채우지 않음
        report = json.loads(next(VIDEOS.glob('upload-verification-*.json')).read_text())
        expected = {f['filename']: f['sha256'] for f in report['files']}
        for cid, meta in self.store.clips.items():
            self.assertEqual(meta['sha256'], expected[meta['source_filename']])
        # 다시 열어도 같은 ID, registry 파일은 처음 한 번만 생성
        self.assertEqual(self.make().clips, self.store.clips)

    def test_tampered_registry_or_annotations_refuse_to_start(self):
        path = self.tmp / 'add_state' / 'registry.json'
        doc = json.loads(path.read_text())
        doc['clips'][0], doc['clips'][1] = doc['clips'][1], doc['clips'][0]
        path.write_text(json.dumps(doc, ensure_ascii=False))
        with self.assertRaises(SystemExit):
            self.make()

    def test_foreign_annotation_refused(self):
        self.store.save('ADD_01', self.body(self.store, 'ADD_01', rally()))
        path = self.tmp / 'add_state' / 'annotations.json'
        doc = json.loads(path.read_text())
        doc['items']['M01_P01'] = doc['items']['ADD_01']
        path.write_text(json.dumps(doc, ensure_ascii=False))
        with self.assertRaises(SystemExit):
            self.make()


class SaveLoadTests(Base):
    def test_draft_save_and_reload(self):
        partial = {'server_position': '위쪽', 'point_winner': None, 'finish_type': None, 'shot_count': None,
                   'serve_attempts': None, 'shots': [{'player_position': '위쪽', 'shot': '서브'}]}
        d = self.store.save('ADD_03', self.body(self.store, 'ADD_03', partial, commentary='', reviewer='', checklist={k: False for k in CHECK_KEYS}))
        self.assertEqual(d['state'], 'in_progress')
        self.assertFalse(d['confirmed'])
        self.assertTrue(d['problems'])            # 미완성 입력도 저장은 되지만 완료는 막힘
        reloaded = self.make().detail('ADD_03')
        self.assertEqual(reloaded['events'], d['events'])
        self.assertEqual(reloaded['revision'], 1)
        self.assertEqual(self.make().detail('ADD_04')['state'], 'not_started')   # 다른 영상에 섞이지 않음

    def test_complete_lock_reopen_and_revision_conflict(self):
        d = self.complete(self.store, 'ADD_01', commentary='아래쪽 선수의 백핸드가 네트에 걸립니다.')
        self.assertEqual(d['state'], 'completed')
        self.assertTrue(d['confirmed'])
        self.assertEqual(self.make().detail('ADD_01')['state'], 'completed')
        with self.assertRaises(ConflictError):    # 완료 후 수정 금지
            self.store.save('ADD_01', self.body(self.store, 'ADD_01', rally()))
        with self.assertRaises(ConflictError):    # 오래된 revision
            self.store.save('ADD_01', {'action': 'reopen', 'base_revision': 0})
        d = self.store.save('ADD_01', {'action': 'reopen', 'base_revision': d['revision']})
        self.assertEqual(d['state'], 'in_progress')
        self.assertIsNone(d['completed_at'])

    def test_completion_requirements(self):
        cid = 'ADD_02'
        for kwargs, needle in ((dict(commentary=''), '해설'), (dict(reviewer=''), '검수자'),
                               (dict(checklist={**ALL_CHECKED, 'shots': False}), '체크리스트')):
            with self.assertRaises(ConflictError) as ctx:
                self.store.save(cid, self.body(self.store, cid, rally(), 'complete', **kwargs))
            self.assertIn(needle, str(ctx.exception))
        self.assertEqual(self.store.detail(cid)['state'], 'not_started')   # 실패한 완료 요청은 저장하지 않음

    def test_filename_candidate_mismatch_needs_comment(self):
        cid = 'ADD_08'   # OUT1.mp4 → 후보 아웃
        with self.assertRaises(ConflictError) as ctx:
            self.complete(self.store, cid, rally(finish='네트 실수'))
        self.assertIn('파일명 후보', str(ctx.exception))
        d = self.complete(self.store, cid, rally(finish='네트 실수'), comment='0:05 장면에서 공이 네트에 걸림 확인')
        self.assertEqual(d['record']['finish_type'], '네트 실수')
        self.assertFalse(d['candidate_matches_input'])


class InvalidInputTests(Base):
    def test_malformed_values_rejected_400(self):
        good = rally()
        bad_events = [
            {**good, 'finish_type': '폴트'}, {**good, 'server_position': '왼쪽'}, {**good, 'shot_count': '3'},
            {**good, 'shot_count': -1}, {**good, 'serve_attempts': 3}, {**good, 'extra': 1},
            {**good, 'shots': [{'player_position': '위쪽', 'shot': '서브<script>'}]},
            {**good, 'shots': [{'player_position': '위쪽', 'shot': '가' * 41}]},
            {**good, 'shots': [{'player_position': '위쪽', 'shot': '서브', 'speed': 1}]},
            {**good, 'shots': 'serve'},
        ]
        for events in bad_events:
            with self.assertRaises(ValidationError, msg=events):
                self.store.save('ADD_01', self.body(self.store, 'ADD_01', events))
        for body in ({'action': 'delete', 'base_revision': 0}, {'action': 'save'},
                     {**self.body(self.store, 'ADD_01', good), 'commentary': 'a\x00b'},
                     {**self.body(self.store, 'ADD_01', good), 'checklist': {'server': True}},
                     {**self.body(self.store, 'ADD_01', good), 'unknown': 1}):
            with self.assertRaises(ValidationError, msg=body):
                self.store.save('ADD_01', body)
        with self.assertRaises(KeyError):
            self.store.save('ADD_99', self.body(self.store, 'ADD_01', good))
        self.assertEqual(self.store.detail('ADD_01')['state'], 'not_started')

    def test_contradictions_block_completion(self):
        cases = {
            '위너 주체': rally(winner='위쪽', finish='위너', shots=[('아래쪽', '서브'), ('위쪽', '리턴'), ('아래쪽', '포핸드 위너')]),
            '위너 표시 없음': rally(winner='아래쪽', finish='위너'),
            '실수=득점': rally(winner='아래쪽', finish='아웃'),
            '타구 수 불일치': rally(count=5),
            '연속 타구': rally(shots=[('아래쪽', '서브'), ('위쪽', '리턴'), ('위쪽', '포핸드 스트로크')], winner='아래쪽'),
            '첫 타구 서브 아님': rally(shots=[('아래쪽', '포핸드 스트로크'), ('위쪽', '리턴'), ('아래쪽', '백핸드 스트로크')]),
            '서브 선수와 첫 타구': rally(server='위쪽', winner='위쪽'),
            '1구 랠리': rally(shots=[('아래쪽', '서브')], winner='위쪽'),
            '중간 위너': rally(shots=[('아래쪽', '서브'), ('위쪽', '포핸드 위너'), ('아래쪽', '백핸드 스트로크')]),
            '빈 타구': rally(shots=[('아래쪽', '서브'), ('위쪽', ''), ('아래쪽', '백핸드 스트로크')]),
        }
        for name, events in cases.items():
            record, problems = build_record(parse_events(events))
            self.assertTrue(problems, name)
            with self.assertRaises(ConflictError, msg=name):
                self.complete(self.store, 'ADD_01', events, comment='의견')
        self.assertEqual(self.store.detail('ADD_01')['state'], 'not_started')


class ServeExceptionTests(Base):
    def check(self, events, ok):
        record, problems = build_record(parse_events(events))
        self.assertEqual(not problems, ok, (events, problems))
        return record, problems

    def test_ace_and_service_winner(self):
        record, _ = self.check(serve_point('서브 에이스'), True)
        self.assertEqual((record['shot_count'], record['rally_shot_count'], record['serve_attempts']), (1, 0, 1))
        self.assertEqual(record['shot_sequence'], [{'attempt': 1, 'player_position': '위쪽', 'shot': '서브', 'result': '서브 에이스'}])
        record, _ = self.check(serve_point('서브 에이스', attempts=2), True)   # 두 번째 서브 에이스
        self.assertEqual([s['result'] for s in record['shot_sequence']], ['폴트', '서브 에이스'])
        record, _ = self.check(serve_point('서비스 위너', server='아래쪽'), True)
        self.assertEqual(record['finish_type'], '서비스 위너')
        self.assertEqual(record['shot_sequence'][-1]['result'], '서비스 위너')
        self.check(serve_point('서브 에이스', winner='아래쪽'), False)        # 리시버 득점 불가
        self.check(serve_point('서브 에이스', attempts=None), False)          # 몇 번째 서브인지 필요
        self.check(serve_point('서비스 위너', count=2), False)                # 타구 수는 1
        self.check(serve_point('서브 에이스', server=None), False)
        # 에이스는 일반 위너와 구분: 같은 1구 입력을 위너로 고르면 거부
        self.check({**serve_point('서브 에이스'), 'finish_type': '위너', 'shots': [{'player_position': '위쪽', 'shot': '서브 위너'}]}, False)

    def test_double_fault(self):
        record, _ = self.check(double_fault(), True)
        self.assertEqual((record['shot_count'], record['rally_shot_count'], record['serve_attempts']), (None, 0, 2))
        self.assertEqual([(s['attempt'], s['result']) for s in record['shot_sequence']], [(1, '폴트'), (2, '폴트')])
        self.check(double_fault(count=None), True)
        self.check(double_fault(winner='아래쪽'), False)    # 서브 선수가 득점 불가
        self.check(double_fault(count=2), False)            # 서브 시도를 랠리 타구로 세면 안 됨
        self.check({**double_fault(), 'serve_attempts': 1}, False)

    def test_completed_serve_points_drop_rally_rows_and_templates(self):
        events = {**serve_point('서브 에이스'), 'shots': [{'player_position': '위쪽', 'shot': '서브'}]}
        d = self.complete(self.store, 'ADD_15', events)
        self.assertEqual(d['events']['shots'], [])
        self.assertIn('에이스', d['template_draft'])
        d = self.complete(self.store, 'ADD_25')
        self.assertIn('더블폴트', d['template_draft'])
        self.assertEqual(d['error_position'], '아래쪽')


class ExportTests(Base):
    def rows(self, path):
        return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]

    def test_partial_export_excludes_unreviewed(self):
        self.complete(self.store, 'ADD_01')
        self.complete(self.store, 'ADD_15')
        self.store.save('ADD_25', self.body(self.store, 'ADD_25', double_fault()))   # 입력만, 검수 미완료
        result = self.store.export_combined()
        out = Path(result['export_dir'])
        main, excluded = self.rows(out / COMBINED_FILES[0]), self.rows(out / COMBINED_FILES[1])
        self.assertEqual(len(main) + len(excluded), 46)
        ids = [r['clip_id'] for r in main]
        self.assertIn('ADD_01', ids)
        self.assertIn('ADD_15', ids)
        self.assertNotIn('ADD_25', ids)
        self.assertTrue(all(r['commentary_reviewed'] and r['evaluation_eligible'] for r in main))
        self.assertTrue(all(not r['evaluation_eligible'] for r in excluded if r['data_source'] == 'additional_28'))
        added = {r['clip_id']: r for r in excluded}
        self.assertEqual(added['ADD_25']['dataset_status'], 'unreviewed_in_progress')
        self.assertEqual(added['ADD_26']['dataset_status'], 'unreviewed_not_started')
        # 기존 18개: 임시 상태에서는 원본 검수 11개만 포함, 미검수 7개는 제외 목록으로
        self.assertEqual(sum(r['data_source'] == 'original_18' for r in main), 11)
        self.assertEqual(result['counts']['eligible_additional'], 2)
        manifest = json.loads((out / 'manifest.json').read_text())
        for f in COMBINED_FILES[:4]:
            self.assertEqual(manifest['files'][f], sha(out / f))
        with zipfile.ZipFile(out / COMBINED_FILES[2]) as z:
            self.assertIsNone(z.testzip())
        ace = next(r for r in main if r['clip_id'] == 'ADD_15')
        self.assertEqual(ace['finish_type'], '서브 에이스')
        self.assertEqual(ace['provenance']['filename_finish_candidate'], '서브 에이스')
        self.assertIsNone(ace['session_id'])

    def test_full_46_export_after_all_reviewed(self):
        for cid in [c for c, r in REPO.records.items() if not r['commentary_reviewed']]:   # 기존 7개도 임시 상태에서 검수
            detail = self.review.detail(cid)
            self.review.update_review(cid, {'action': 'complete', 'checklist': ALL_CHECKED, 'reviewer': '검수자',
                                            'comment': '', 'commentary_seen': detail['current_commentary']['text']})
        for cid in self.store.clips:
            self.complete(self.store, cid)
        first = self.store.export_combined()
        second = self.store.export_combined()            # 같은 내용이어도 기존 폴더를 덮어쓰지 않음
        self.assertNotEqual(first['export_dir'], second['export_dir'])
        out = Path(first['export_dir'])
        main = self.rows(out / COMBINED_FILES[0])
        self.assertEqual(len(main), 46)
        self.assertEqual(self.rows(out / COMBINED_FILES[1]), [])
        self.assertEqual(len({r['clip_id'] for r in main}), 46)
        self.assertEqual(first['counts']['eligible_by_finish_type']['서브 에이스'], 6)
        self.assertEqual(first['counts']['eligible_by_finish_type']['더블폴트'], 1 + 4)
        self.assertEqual(first['counts']['eligible_original_18'], 18)
        self.assertEqual(first['counts']['eligible_additional'], 28)
        csv_text = (out / COMBINED_FILES[3]).read_text(encoding='utf-8-sig')
        self.assertEqual(len(csv_text.strip().splitlines()), 47)
        self.assertEqual(self.store.export_file(first['export_name'], COMBINED_FILES[0]), out / COMBINED_FILES[0])
        for bad in (('../x', COMBINED_FILES[0]), (first['export_name'], '../manifest.json'), ('gold-reviewed-20261121-000000-00000000', COMBINED_FILES[0])):
            with self.assertRaises(KeyError):
                self.store.export_file(*bad)


class HTTPTests(Base):
    def setUp(self):
        super().setUp()
        self.server = LocalServer(REPO, 0, self.review, self.store)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def call(self, path, body=None, method=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=10)
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        h = {'Content-Type': 'application/json'} if data is not None else {}
        h.update(headers or {})
        conn.request(method or ('POST' if data is not None else 'GET'), path, data, h)
        r = conn.getresponse()
        payload = r.read()
        conn.close()
        return r, payload

    def test_video_routes_for_all_28(self):
        for cid, meta in self.store.clips.items():
            path = Path(meta['video_path'])
            size = meta['size']
            r, body = self.call('/video/' + cid, headers={'Range': 'bytes=0-1023'})
            self.assertEqual(r.status, 206, cid)
            self.assertEqual(r.getheader('Content-Type'), 'video/mp4')
            self.assertEqual(r.getheader('Content-Range'), f'bytes 0-1023/{size}')
            with path.open('rb') as f:
                self.assertEqual(body, f.read(1024))
                f.seek(size - 4096)
                tail = f.read()
            r, body = self.call('/video/' + cid, headers={'Range': f'bytes={size - 4096}-'})   # moov가 파일 끝에 있음
            self.assertEqual((r.status, body), (206, tail))
        # 연결을 닫는 응답은 Connection: close를 알려야 FFmpeg/브라우저가 닫힌 연결을 재사용하지 않는다(뒤로 탐색 회귀 방지)
        r, _ = self.call('/video/ADD_01', headers={'Range': 'bytes=100-199', 'Connection': 'close'})
        self.assertEqual((r.status, r.getheader('Connection')), (206, 'close'))
        r, _ = self.call('/video/M01_P01', headers={'Range': 'bytes=0-9', 'Connection': 'close'})
        self.assertEqual((r.status, r.getheader('Connection')), (206, 'close'))
        r, body = self.call('/video/ADD_01', method='HEAD')
        self.assertEqual((r.status, body, r.getheader('Accept-Ranges')), (200, b'', 'bytes'))
        r, _ = self.call('/original/ADD_02', method='HEAD')
        self.assertTrue(r.getheader('Content-Disposition').startswith('attachment'))
        for path in ('/video/ADD_29', '/video/ADD_1', '/api/additional/clips/ADD_99', '/video/../ADD_01'):
            self.assertEqual(self.call(path)[0].status, 404, path)

    def test_pages_and_existing_routes(self):
        r, body = self.call('/additional')
        self.assertEqual(r.status, 200)
        self.assertIn('추가 영상 이벤트 검수', body.decode())
        self.assertEqual(self.call('/assets/additional.js')[0].status, 200)
        summary = json.loads(self.call('/api/summary')[1])
        self.assertEqual((summary['total'], summary['additional_progress']['total']), (18, 28))
        self.assertEqual(len(json.loads(self.call('/api/clips')[1])), 18)      # 기존 목록에 섞이지 않음
        self.assertEqual(len(json.loads(self.call('/api/additional/clips')[1])), 28)
        r, _ = self.call('/video/M03_P04', headers={'Range': 'bytes=0-99'})
        self.assertEqual((r.status, r.getheader('Content-Type')), (206, 'video/webm'))
        self.assertEqual(json.loads(self.call('/api/clips/M03_P04')[1])['clip_id'], 'M03_P04')

    def test_http_save_validation_and_export(self):
        r, body = self.call('/api/additional/clips/ADD_21/preview', {'events': VALID_BY_CANDIDATE['위너']})
        self.assertEqual(r.status, 200)
        self.assertTrue(json.loads(body)['valid'])
        r, body = self.call('/api/additional/clips/ADD_21/save', self.body(self.store, 'ADD_21', {**VALID_BY_CANDIDATE['위너'], 'finish_type': '폴트'}))
        self.assertEqual(r.status, 400)
        r, body = self.call('/api/additional/clips/ADD_21/save', self.body(self.store, 'ADD_21', rally(winner='위쪽', finish='위너'), 'complete'))
        self.assertEqual(r.status, 409)
        r, _ = self.call('/api/additional/clips/ADD_21/save', self.body(self.store, 'ADD_21', VALID_BY_CANDIDATE['위너']), headers={'Origin': 'http://evil.example'})
        self.assertEqual(r.status, 403)
        r, _ = self.call('/api/additional/clips/ADD_21/save', self.body(self.store, 'ADD_21', VALID_BY_CANDIDATE['위너']), headers={'Host': 'example.com'})
        self.assertEqual(r.status, 403)
        r, body = self.call('/api/additional/clips/ADD_21/save', self.body(self.store, 'ADD_21', VALID_BY_CANDIDATE['위너'], 'complete'))
        self.assertEqual(r.status, 200)
        self.assertEqual(json.loads(body)['state'], 'completed')
        self.assertEqual(json.loads(self.call('/api/additional/clips/ADD_21')[1])['state'], 'completed')
        r, body = self.call('/api/additional/export', {})
        result = json.loads(body)
        self.assertEqual((r.status, result['counts']['eligible_additional']), (200, 1))
        r, body = self.call(result['files'][COMBINED_FILES[0]])
        self.assertEqual(r.status, 200)
        self.assertIn('ADD_21', body.decode())
        self.assertEqual(self.call('/api/exports/gold-combined-20261121-000000-00000000/manifest.json')[0].status, 404)

    def test_server_without_additional_store_hides_routes(self):
        server = LocalServer(REPO, 0, self.review)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            for path in ('/additional', '/api/additional/clips', '/video/ADD_01'):
                conn.request('GET', path)
                r = conn.getresponse()
                r.read()
                self.assertEqual(r.status, 404, path)
            conn.request('GET', '/api/summary')
            r = conn.getresponse()
            self.assertNotIn('additional_progress', json.loads(r.read()))
            conn.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
