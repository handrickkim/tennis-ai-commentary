"""마지막 타구 검수(lastshot_store + /lastshot 경로) 테스트.
실제 labels_human.csv·lastshot_review_data/ 는 쓰지 않는다(임시 폴더). 검수 영상·양식은 읽기만 한다."""
from __future__ import annotations
from pathlib import Path
import csv, http.client, io, json, shutil, sys, tempfile, threading, unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from domain import Repository
from review_store import ReviewStore, ValidationError, ConflictError
from lastshot_store import LastshotStore, COLS
from server import LocalServer, DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT, DEFAULT_LASTSHOT_DIR, DEFAULT_LASTSHOT_STATE, DEFAULT_FFMPEG

REPO = Repository(DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT)
sys.path.insert(0, str(DEFAULT_LASTSHOT_DIR))
import check_labels  # noqa: E402  (기존 형식 검사 스크립트)

FORBIDDEN = ('A_time', 'B_time', 'C1', 'C2', 'MAD', 'audio', 'auto_estimates', 'estimate')


def blank(**kw):
    body = {'base_revision': 0, 'last_shot_frame': '', 'hitter_side': '', 'certainty': '', 'candidate_frames': '', 'end_event_frame': '',
            'visible': '', 'reviewer': '검수자', 'note': ''}
    body.update(kw); return body


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='lastshot-test-'))
        self.labels = self.tmp / 'labels_human.csv'
        # 재생용 MP4 는 실제 캐시를 복사해 재사용(변환 자체는 한 테스트에서 따로 확인)
        self.state = self.tmp / 'state'
        if (DEFAULT_LASTSHOT_STATE / 'mp4').is_dir():
            shutil.copytree(DEFAULT_LASTSHOT_STATE / 'mp4', self.state / 'mp4')
        self.store = self.make()
        self.pid = self.store.order[0]; self.p = self.store.points[self.pid]

    def make(self):
        return LastshotStore(DEFAULT_LASTSHOT_DIR, self.state, DEFAULT_FFMPEG, labels_path=self.labels)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def rows(self):
        return list(csv.DictReader(io.StringIO(self.labels.read_text(encoding='utf-8-sig'))))


class StoreTest(Base):
    def test_registry_and_no_auto_values(self):
        self.assertEqual(len(self.store.order), 24); self.assertEqual(self.store.progress()['reviewed'], 0)
        text = json.dumps([self.store.detail(p) for p in self.store.order] + [self.store.list_points(), self.store.progress()], ensure_ascii=False)
        for word in FORBIDDEN:
            self.assertNotIn(word, text)
        self.assertFalse(self.labels.exists())

    def test_validation(self):
        lo, hi = self.p['first_frame'], self.p['last_frame']
        bad = [blank(), blank(certainty='확실'), blank(certainty='확실', last_shot_frame=str(lo)),             # 확성 없음 / 프레임 없음 / 선수 없음
               blank(certainty='확실', last_shot_frame=str(hi + 1), hitter_side='위쪽'),                       # 범위 밖
               blank(certainty='확실', last_shot_frame='12a', hitter_side='위쪽'),
               blank(certainty='불확실', last_shot_frame=str(lo)),                                              # 불확실인데 프레임
               blank(certainty='불확실', candidate_frames=f'{hi}-{lo}'), blank(certainty='불확실', candidate_frames='abc'),
               blank(certainty='판단불가', candidate_frames=f'{lo}-{lo + 3}'),
               blank(certainty='확실', last_shot_frame=str(lo + 10), hitter_side='위쪽', end_event_frame=str(lo + 5)),
               blank(certainty='확실', last_shot_frame=str(lo), hitter_side='위쪽', visible='outside_window'),
               blank(certainty='확실', last_shot_frame=str(lo), hitter_side='왼쪽'), blank(certainty='maybe')]
        for b in bad:
            with self.assertRaises(ValidationError, msg=str(b)):
                self.store.save(self.pid, b)
        with self.assertRaises(ValidationError):
            self.store.save(self.pid, {**blank(certainty='판단불가'), 'A_time_s': 1})
        self.assertFalse(self.labels.exists())                                                                  # 실패한 저장은 파일을 만들지 않음

    def test_save_persist_and_template_columns(self):
        lo = self.p['first_frame']
        d = self.store.save(self.pid, blank(certainty='확실', last_shot_frame=lo + 50, hitter_side='아래쪽', end_event_frame=str(lo + 70), visible='yes', note='메모'))
        self.assertEqual(d['state'], '확실'); self.assertEqual(d['revision'], 1)
        pid2 = self.store.order[1]; lo2 = self.store.points[pid2]['first_frame']
        self.store.save(pid2, blank(certainty='불확실', candidate_frames=f'{lo2 + 3} - {lo2 + 9}', hitter_side=''))
        tmpl = list(csv.DictReader(open(DEFAULT_LASTSHOT_DIR / 'review/labels_template_v2.csv', encoding='utf-8-sig')))
        rows = self.rows(); self.assertEqual(list(rows[0]), COLS); self.assertEqual([r['point_id'] for r in rows], [r['point_id'] for r in tmpl])
        self.assertEqual([[r[c] for c in COLS[:5]] for r in rows], [[r[c] for c in COLS[:5]] for r in tmpl])
        self.assertEqual(rows[0]['last_shot_frame'], str(lo + 50)); self.assertEqual(rows[1]['candidate_frames(불확실 시 후보 범위)'], f'{lo2 + 3}-{lo2 + 9}')
        again = self.make()                                                                                     # 새로고침·서버 재시작
        self.assertEqual(again.detail(self.pid)['labels']['last_shot_frame'], str(lo + 50)); self.assertEqual(again.detail(self.pid)['revision'], 1)
        self.assertEqual(again.progress()['reviewed'], 2)
        with self.assertRaises(ConflictError):
            again.save(self.pid, blank(certainty='판단불가'))                                                  # base_revision 0 → 충돌
        again.save(self.pid, blank(certainty='판단불가', base_revision=1))
        self.assertTrue(any((self.state / 'backups').iterdir()))                                              # 덮어쓰기 전 백업

    def test_existing_file_loaded_not_lost(self):
        lo = self.p['first_frame']
        self.store.save(self.pid, blank(certainty='확실', last_shot_frame=str(lo + 1), hitter_side='위쪽'))
        s2 = self.make(); pid2 = s2.order[5]
        s2.save(pid2, blank(certainty='판단불가'))
        rows = {r['point_id']: r for r in self.rows()}
        self.assertEqual(rows[self.pid]['last_shot_frame'], str(lo + 1)); self.assertEqual(rows[pid2]['certainty(확실/불확실/판단불가)'], '판단불가')

    def test_external_edit_detected_and_bad_file_rejected(self):
        self.store.save(self.pid, blank(certainty='판단불가'))
        text = self.labels.read_text(encoding='utf-8-sig').replace(f'{self.store.order[3]},', f'{self.store.order[3]},', 1)
        rows = self.rows(); rows[3]['note'] = '밖에서 수정'
        buf = io.StringIO(); w = csv.DictWriter(buf, COLS, lineterminator='\n'); w.writeheader(); w.writerows(rows)
        self.labels.write_text('﻿' + buf.getvalue(), encoding='utf-8')
        with self.assertRaises(ConflictError):
            self.store.save(self.store.order[1], blank(certainty='판단불가'))
        self.labels.write_text('a,b\n1,2\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.make()

    def test_all_24_pass_check_labels(self):
        for i, pid in enumerate(self.store.order):
            lo = self.store.points[pid]['first_frame']
            body = [blank(certainty='확실', last_shot_frame=str(lo + 30), hitter_side='위쪽', visible='yes'),
                    blank(certainty='불확실', candidate_frames=f'{lo + 10}-{lo + 20}'), blank(certainty='판단불가', visible='unclear')][i % 3]
            self.store.save(pid, body)
        self.assertEqual(self.store.progress()['reviewed'], 24)
        self.assertTrue(check_labels.main(self.labels))

    def test_conversion_from_avi(self):
        state = self.tmp / 'fresh'; s = LastshotStore(DEFAULT_LASTSHOT_DIR, state, DEFAULT_FFMPEG, labels_path=self.labels)
        mp4 = s.mp4_path(self.pid); self.assertTrue(mp4.is_file())
        from lastshot_store import count_frames
        self.assertEqual(count_frames(mp4), self.p['frame_count'])
        self.assertTrue((DEFAULT_LASTSHOT_DIR / 'review' / self.p['video_file']).is_file())                    # 원본 AVI 유지


class HttpTest(Base):
    def setUp(self):
        super().setUp()
        review = ReviewStore(REPO, self.tmp / 'review_state', self.tmp / 'exports')
        self.server = LocalServer(REPO, 0, review, None, None, self.store)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); super().tearDown()

    def req(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=60)
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        h = {'Content-Type': 'application/json'} if data is not None else {}
        c.request(method, path, body=data, headers={**h, **(headers or {})})
        r = c.getresponse(); out = r.read(); c.close()
        return r, out

    def test_pages_api_video_save(self):
        r, page = self.req('GET', '/lastshot'); self.assertEqual(r.status, 200); self.assertIn('마지막 타구 검수'.encode(), page)
        r, js = self.req('GET', '/assets/lastshot.js'); self.assertEqual(r.status, 200)
        for word in ('auto_estimates', 'audio_estimates', 'A_time', 'C1_time'):
            self.assertNotIn(word.encode(), page + js)
        r, out = self.req('GET', '/api/lastshot/points'); body = json.loads(out)
        self.assertEqual((r.status, len(body['points']), body['progress']['reviewed']), (200, 24, 0))
        r, out = self.req('GET', f'/api/lastshot/points/{self.pid}'); d = json.loads(out); self.assertEqual(d['video_url'], f'/lastshot-video/{self.pid}')
        r, out = self.req('GET', d['video_url'], headers={'Range': 'bytes=0-1023'})
        self.assertEqual((r.status, r.getheader('Content-Type'), len(out)), (206, 'video/mp4', 1024))
        self.assertEqual(self.req('GET', '/api/lastshot/points/ZA_S1_P99')[0].status, 404)
        lo = self.p['first_frame']
        r, out = self.req('POST', f'/api/lastshot/points/{self.pid}/save', blank(certainty='확실', last_shot_frame=lo + 12, hitter_side='위쪽'))
        self.assertEqual(r.status, 200, out); self.assertEqual(json.loads(out)['revision'], 1)
        r, out = self.req('POST', f'/api/lastshot/points/{self.pid}/save', blank(certainty='확실', last_shot_frame=lo + 12, hitter_side='위쪽'))
        self.assertEqual(r.status, 409)
        r, out = self.req('POST', f'/api/lastshot/points/{self.pid}/save', blank(base_revision=1, certainty='확실', last_shot_frame=99999999, hitter_side='위쪽'))
        self.assertEqual(r.status, 400)
        r, _ = self.req('POST', f'/api/lastshot/points/{self.pid}/save', raw=b'x', headers={'Content-Type': 'text/plain'}); self.assertEqual(r.status, 415)
        r, _ = self.req('POST', f'/api/lastshot/points/{self.pid}/save', blank(base_revision=1, certainty='판단불가'), headers={'Origin': 'http://evil.example'})
        self.assertEqual(r.status, 403)
        r, _ = self.req('GET', '/lastshot', headers={'Host': 'evil.example'}); self.assertEqual(r.status, 403)
        r, out = self.req('GET', '/api/health'); self.assertEqual(json.loads(out)['lastshot_progress']['reviewed'], 1)
        r, out = self.req('GET', f'/api/lastshot/points/{self.pid}'); self.assertEqual(json.loads(out)['labels']['last_shot_frame'], str(lo + 12))

    def test_lastshot_absent_is_404(self):
        review = ReviewStore(REPO, self.tmp / 'r2', self.tmp / 'e2'); srv = LocalServer(REPO, 0, review)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            c = http.client.HTTPConnection('127.0.0.1', srv.server_port, timeout=10); c.request('GET', '/lastshot'); self.assertEqual(c.getresponse().status, 404)
        finally:
            srv.shutdown(); srv.server_close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
