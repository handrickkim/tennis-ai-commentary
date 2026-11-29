"""원본 경기 자동 분할 포인트 검수(match_store + /match 경로) 테스트.
실제 match_review_data/·datasets/ 는 쓰지 않는다(임시 폴더). 원본 MP4·분석 결과는 읽기만 한다."""
from __future__ import annotations
from pathlib import Path
import hashlib, http.client, json, shutil, sys, tempfile, threading, unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from domain import Repository
from review_store import ReviewStore, CHECK_KEYS, ValidationError, ConflictError
from match_store import MatchStore, EXPORT_FILES, SESSION_ID
from server import (LocalServer, DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT, DEFAULT_MATCH_ANALYSIS, DEFAULT_MATCH_VIDEOS,
                    DEFAULT_ADDITIONAL_VIDEOS)
from additional_store import AdditionalStore

REPO = Repository(DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT)
ALL = {k: True for k in CHECK_KEYS}
REVIEW_NEEDED = ['ZA_S1_P01', 'ZA_S1_P02', 'ZA_S1_P12', 'ZA_S2_P51']


def rally(server, winner, finish, shots):
    return {'server_position': server, 'point_winner': winner, 'finish_type': finish, 'shot_count': len(shots),
            'serve_attempts': None, 'shots': [{'player_position': p, 'shot': s} for p, s in shots]}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='match-test-'))
        self.store = self.make()

    def make(self):
        return MatchStore(DEFAULT_MATCH_ANALYSIS, DEFAULT_MATCH_VIDEOS, self.tmp / 'state', self.tmp / 'exports', verify_hashes=False)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def agreed_point(self, kind):
        return next(p for p, m in self.store.points.items() if m['scoreboard'] and m['scoreboard']['agreement'] == kind)


class RegistryTest(Base):
    def test_counts_and_separation(self):
        p = self.store.progress()
        self.assertEqual((p['candidates'], p['total'], p['needs_segment_review'], p['not_started']), (84, 80, 4, 80))
        self.assertEqual(sorted(pid for pid, m in self.store.points.items() if m['segmentation_status'] != 'confirmed'), REVIEW_NEEDED)
        self.assertTrue(all(m['session_id'] == SESSION_ID for m in self.store.points.values()))
        self.assertEqual(p['agreement'], {'agree': 28, 'disagree': 12, 'scoreboard_unavailable': 39, 'scoreboard_only': 1})

    def test_ai_values_not_prefilled(self):
        for pid in self.store.points:
            d = self.store.detail(pid)
            self.assertEqual(d['events']['point_winner'], None); self.assertEqual(d['events']['finish_type'], None)
            self.assertFalse(d['confirmed'])
            if d['editable']:
                self.assertEqual(d['ai']['status'], 'AI 예측 · 미검증'); self.assertEqual(d['scoreboard']['status'], '점수판 보조 판정')
            else:
                self.assertIsNone(d['ai'])

    def test_segment_times(self):
        d = self.store.detail('ZA_S2_P01')
        self.assertAlmostEqual(d['start_seconds'], 0.7, places=2)          # 소개 그래픽 0.7초 제외
        self.assertTrue(d['start_seconds'] < d['end_seconds'] < d['post_end_seconds'])
        self.assertEqual(d['video_url'], '/match-video/set_02')

    def test_registry_file_guard(self):
        reg = json.loads((self.tmp / 'state/registry.json').read_text())
        reg['points'][5]['end_frame'] += 1
        (self.tmp / 'state/registry.json').write_text(json.dumps(reg, ensure_ascii=False))
        with self.assertRaises(SystemExit):
            self.make()


class ReviewTest(Base):
    def test_review_needed_is_read_only(self):
        for pid in REVIEW_NEEDED:
            with self.assertRaises(ConflictError):
                self.store.save(pid, {'action': 'save', 'base_revision': 0})
            with self.assertRaises(ConflictError):
                self.store.preview(pid, {'events': {}})

    def test_save_reload_complete_reopen(self):
        pid = self.agreed_point('agree'); sbw = self.store.points[pid]['scoreboard']['winner_side']
        other = '위쪽' if sbw == '아래쪽' else '아래쪽'
        ev = rally(other, sbw, '네트 실수', [(other, '서브'), (sbw, '포핸드 리턴'), (other, '백핸드 스트로크')])
        d = self.store.save(pid, {'action': 'save', 'base_revision': 0, 'events': ev, 'commentary': '', 'reviewer': '', 'comment': '',
                                  'checklist': {k: False for k in CHECK_KEYS}, 'ai_reference_used': True})
        self.assertEqual((d['state'], d['revision'], d['ai_reference_used']), ('in_progress', 1, True))
        again = self.make().detail(pid)                                   # 재시작 후 다시 읽기
        self.assertEqual((again['events']['shots'][2]['shot'], again['state'], again['ai_reference_used']), ('백핸드 스트로크', 'in_progress', True))
        self.assertEqual(again['consistency']['last_shot'], {'player_position': other, 'shot': '백핸드 스트로크', 'result': None})
        self.assertEqual(again['consistency']['winner_vs_scoreboard'], 'match')
        draft = again['template_draft']; self.assertTrue(draft)
        with self.assertRaises(ConflictError):                            # 체크리스트·검수자 없이 완료 불가
            self.store.save(pid, {'action': 'complete', 'base_revision': 1, 'events': ev, 'commentary': draft, 'reviewer': '', 'comment': '',
                                  'checklist': ALL})
        d = self.store.save(pid, {'action': 'complete', 'base_revision': 1, 'events': ev, 'commentary': draft + ' 수정', 'reviewer': '검수자A',
                                  'comment': '', 'checklist': ALL})
        self.assertEqual(d['state'], 'completed'); self.assertTrue(d['ai_reference_used'])
        with self.assertRaises(ConflictError):
            self.store.save(pid, {'action': 'save', 'base_revision': d['revision'], 'events': ev})
        with self.assertRaises(ConflictError):                            # 오래된 revision
            self.store.save(pid, {'action': 'reopen', 'base_revision': 1})
        d = self.store.save(pid, {'action': 'reopen', 'base_revision': d['revision']})
        self.assertEqual(d['state'], 'in_progress')
        hist = [json.loads(l)['action'] for l in (self.tmp / 'state/history.jsonl').read_text().splitlines()]
        self.assertEqual(hist, ['saved', 'completed', 'reopened'])

    def test_scoreboard_disagreement_needs_comment(self):
        pid = self.agreed_point('agree'); sbw = self.store.points[pid]['scoreboard']['winner_side']
        other = '위쪽' if sbw == '아래쪽' else '아래쪽'
        ev = rally(sbw, other, '위너', [(sbw, '서브'), (other, '포핸드 리턴 위너')])
        body = {'action': 'complete', 'base_revision': 0, 'events': ev, 'commentary': '해설', 'reviewer': 'A', 'comment': '', 'checklist': ALL}
        with self.assertRaisesRegex(ConflictError, '점수판'):
            self.store.save(pid, body)
        self.assertEqual(self.store.preview(pid, {'events': ev})['consistency']['winner_vs_scoreboard'], 'differs')
        d = self.store.save(pid, {**body, 'comment': '영상 3.2초 리턴 위너 확인, 점수판 화면 위치 대응 오류로 판단'})
        self.assertEqual(d['state'], 'completed')

    def test_event_consistency_rules(self):
        pid = self.agreed_point('scoreboard_unavailable')
        cases = [
            (rally('아래쪽', '위쪽', '위너', [('아래쪽', '서브'), ('위쪽', '포핸드 리턴'), ('아래쪽', '포핸드 스트로크 위너')]), '위너'),
            (rally('아래쪽', '아래쪽', '아웃', [('아래쪽', '서브'), ('위쪽', '포핸드 리턴'), ('아래쪽', '백핸드 스트로크')]), '실수'),
            (rally('아래쪽', '위쪽', '네트 실수', [('위쪽', '서브'), ('아래쪽', '포핸드 리턴')]), '서브'),
            ({**rally('아래쪽', '위쪽', '아웃', [('아래쪽', '서브'), ('위쪽', '포핸드 리턴'), ('아래쪽', '백핸드 스트로크')]), 'shot_count': 5}, '타구 수'),
            ({'server_position': '아래쪽', 'point_winner': '아래쪽', 'finish_type': '더블폴트', 'shot_count': 0, 'serve_attempts': 2, 'shots': []}, ''),
            ({'server_position': '위쪽', 'point_winner': '아래쪽', 'finish_type': '서브 에이스', 'shot_count': 1, 'serve_attempts': 1, 'shots': []}, '서브한 선수'),
        ]
        for ev, word in cases:
            r = self.store.preview(pid, {'events': ev})
            self.assertFalse(r['valid'], ev); self.assertTrue(any(word in p for p in r['problems']), r['problems'])
        ok = self.store.preview(pid, {'events': rally('아래쪽', '위쪽', '아웃', [('아래쪽', '서브'), ('위쪽', '포핸드 리턴'), ('아래쪽', '백핸드 스트로크')])})
        self.assertTrue(ok['valid']); self.assertEqual(ok['error_position'], '아래쪽')
        with self.assertRaises(ValidationError):
            self.store.preview(pid, {'events': {**ok['events'], 'finish_type': '발리'}})


class ExportTest(Base):
    def test_versioned_export_only_completed(self):
        pid = self.agreed_point('agree'); sbw = self.store.points[pid]['scoreboard']['winner_side']
        other = '위쪽' if sbw == '아래쪽' else '아래쪽'
        ev = rally(other, sbw, '아웃', [(other, '서브'), (sbw, '포핸드 리턴'), (other, '포핸드 스트로크')])
        draft = self.store.preview(pid, {'events': ev})['template_draft']
        self.store.save(pid, {'action': 'complete', 'base_revision': 0, 'events': ev, 'commentary': draft, 'reviewer': 'A', 'comment': '', 'checklist': ALL})
        one = self.store.export(); two = self.store.export()
        self.assertNotEqual(one['export_name'], two['export_name'])                   # 버전마다 새 폴더
        d = Path(one['export_dir'])
        self.assertEqual(sorted(p.name for p in d.iterdir()), sorted(EXPORT_FILES))
        main = [json.loads(l) for l in (d / EXPORT_FILES[0]).read_text().splitlines()]
        rest = [json.loads(l) for l in (d / EXPORT_FILES[1]).read_text().splitlines()]
        self.assertEqual([r['clip_id'] for r in main], [pid]); self.assertEqual(len(rest), 83)
        r = main[0]
        self.assertEqual((r['session_id'], r['split_group'], r['commentary_reviewed'], r['evaluation_eligible']), (SESSION_ID, SESSION_ID, True, True))
        self.assertEqual((r['point_winner'], r['finish_type'], r['error_position']), (sbw, '아웃', other))
        self.assertEqual(r['provenance']['ai_prediction_not_label']['status'], 'AI 예측 · 미검증')
        self.assertTrue({'clip_start_seconds', 'clip_end_seconds', 'shot_sequence', 'video_path'} <= set(r))
        self.assertEqual(sum(x['dataset_status'] == 'segment_needs_review' for x in rest), 4)
        self.assertFalse(any(x['evaluation_eligible'] for x in rest))
        m = json.loads((d / 'manifest.json').read_text())
        self.assertEqual(m['counts']['eligible_for_training_evaluation'], 1); self.assertIn('split_group', m['split_rule'])
        self.assertEqual([e['export_name'] for e in self.store.list_exports()], sorted([one['export_name'], two['export_name']]))
        with self.assertRaises(KeyError):
            self.store.export_file('gold-combined-20260101-000000-abcdef12', EXPORT_FILES[0])


class HttpTest(Base):
    def setUp(self):
        super().setUp()
        self.review = ReviewStore(REPO, self.tmp / 'review_state', self.tmp / 'exports')
        self.add = AdditionalStore(DEFAULT_ADDITIONAL_VIDEOS, self.tmp / 'add_state', self.tmp / 'exports', self.review, verify_hashes=False)
        self.server = LocalServer(REPO, 0, self.review, self.add, self.store)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); super().tearDown()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=20)
        data = json.dumps(body).encode() if body is not None else None
        h = {'Content-Type': 'application/json'} if data is not None else {}
        c.request(method, path, body=data, headers={**h, **(headers or {})})
        r = c.getresponse(); payload = r.read(); c.close()
        return r.status, dict(r.getheaders()), payload

    def test_routes_and_existing_pages(self):
        for path in ('/', '/additional', '/match', '/assets/match.js', '/api/clips', '/api/additional/clips', '/api/match/points', '/api/match/exports'):
            self.assertEqual(self.req('GET', path)[0], 200, path)
        s, _, body = self.req('GET', '/api/summary'); body = json.loads(body)
        self.assertEqual((body['total'], body['additional_progress']['total'], body['match_progress']['total']), (18, 28, 80))
        self.assertEqual(self.req('GET', '/api/match/points/ZA_S9_P01')[0], 404)
        self.assertEqual(self.req('GET', '/match-video/set_03')[0], 404)
        self.assertEqual(self.req('POST', '/api/match/points/ZA_S1_P02/save', {'action': 'save', 'base_revision': 0})[0], 409)
        self.assertEqual(self.req('POST', '/api/match/points/ZA_S1_P03/save', {'action': 'save', 'base_revision': 0}, {'Origin': 'http://evil.example'})[0], 403)

    def test_video_ranges(self):
        for sid in ('set_01', 'set_02'):
            path = DEFAULT_MATCH_VIDEOS / self.store.videos[sid]['filename']; size = path.stat().st_size
            s, h, body = self.req('GET', f'/match-video/{sid}', headers={'Range': 'bytes=0-1023'})
            self.assertEqual((s, h['Content-Type'], len(body)), (206, 'video/mp4', 1024))
            with path.open('rb') as f:
                self.assertEqual(body, f.read(1024))
            s, h, body = self.req('GET', f'/match-video/{sid}', headers={'Range': 'bytes=-300000'})   # 파일 끝 moov(최대 239,280바이트)
            self.assertEqual((s, h['Content-Range']), (206, f'bytes {size - 300000}-{size - 1}/{size}'))
            self.assertTrue(b'moov' in body, 'moov 박스 없음')

    def test_http_save_and_export_download(self):
        pid = self.agreed_point('agree')
        s, _, body = self.req('POST', f'/api/match/points/{pid}/save', {'action': 'save', 'base_revision': 0, 'events': {}, 'commentary': '초안',
                                                                       'reviewer': '', 'comment': '', 'checklist': {k: False for k in CHECK_KEYS}})
        self.assertEqual(s, 200); self.assertEqual(json.loads(body)['revision'], 1)
        s, _, body = self.req('POST', '/api/match/export', {}); self.assertEqual(s, 200)
        name = json.loads(body)['export_name']; self.assertTrue(name.startswith('gold-match-zverev-alcaraz-'))
        s, h, data = self.req('GET', f'/api/exports/{name}/manifest.json'); self.assertEqual(s, 200)
        self.assertEqual(json.loads(data)['counts']['eligible_for_training_evaluation'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
