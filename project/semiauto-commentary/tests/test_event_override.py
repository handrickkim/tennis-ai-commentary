"""Approved event corrections (event_overrides.json). Temporary state/export dirs only."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from zipfile import ZipFile
import csv, hashlib, io, json, os, shutil, sys, tempfile, threading, unittest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from domain import Repository
from server import LocalServer, DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT
from review_store import ReviewStore, ValidationError, ConflictError, CHECK_KEYS, event_problems, build_proposed_record

REPO = Repository(DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT)
SOURCE_SHA = hashlib.sha256(Path(DEFAULT_DATASET).read_bytes()).hexdigest()
CID = 'M01_P05'
NEW_SHOT = '백핸드 크로스 패싱샷 위너'


def proposal(record, **changes):
    p = {'server_position': record['server_position'], 'point_winner': record['point_winner'], 'finish_type': record['finish_type'],
         'shot_sequence': [{'player_position': s['player_position'], 'shot': s['shot']} for s in record['shot_sequence']]}
    p.update(changes)
    return p


def m01_p05_fix():
    p = proposal(REPO.records[CID]); p['shot_sequence'][3]['shot'] = NEW_SHOT
    return p


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='override-test-'))
        self.store = ReviewStore(REPO, self.tmp / 'state', self.tmp / 'exports')
        self.issue = self.store.add_issue(CID, {'field': 'shot_sequence', 'proposed_value': NEW_SHOT, 'note': '0:04 확인'})['issues'][0]['id']
    def tearDown(self):
        for p in (self.tmp / 'exports').glob('*/*'):
            os.chmod(p, 0o660)
        shutil.rmtree(self.tmp, ignore_errors=True)
    def apply(self, store=None, prop=None, issue=None, **extra):
        store = store or self.store
        body = {'proposal': prop or m01_p05_fix(), 'issue_ids': [issue or self.issue], 'approver': '검수자',
                'note': '0:04 영상 재확인', 'approved': True, 'base_revision': store.event_revision(CID)}
        body.update(extra)
        return store.apply_events(CID, body)


class OverrideTests(Base):
    def test_originals_pass_structural_rules(self):
        self.assertEqual({c: event_problems(r) for c, r in REPO.records.items() if event_problems(r)}, {})

    def test_preview_shows_before_after_without_saving(self):
        p = self.store.preview_events(CID, m01_p05_fix())
        self.assertTrue(p['valid']); self.assertEqual(p['problems'], [])
        self.assertEqual(len(p['changes']), 1); c = p['changes'][0]
        self.assertEqual((c['field'], c['index']), ('shot_sequence', 4))
        self.assertIn('앵글샷', c['before']); self.assertIn('패싱샷', c['after'])
        self.assertIn('앵글샷', p['template_before']); self.assertIn('4구째 백핸드 크로스 패싱샷 위너', p['template_after'])
        self.assertEqual(self.store.event_revision(CID), 0)
        self.assertFalse((self.tmp / 'state' / 'event_overrides.json').exists())
        self.assertEqual(self.store.open_issues(CID)[0]['id'], self.issue)  # 미리보기는 해결 처리하지 않음

    def test_apply_creates_override_regenerates_template_and_resolves_issue(self):
        before_other = {c: json.dumps(self.store.detail(c), ensure_ascii=False, sort_keys=True) for c in REPO.records if c != CID}
        d = self.apply()
        self.assertEqual(d['shot_sequence'][3]['shot'], NEW_SHOT); self.assertEqual(d['shot_count'], 4)
        self.assertEqual((d['point_winner'], d['finish_type']), ('아래쪽', '위너'))
        self.assertIn('패싱샷', d['template']['text']); self.assertIn('패싱샷', d['current_commentary']['text'])
        self.assertEqual(d['final_source'], 'rule_template')
        self.assertEqual(d['event_override']['revision'], 1); self.assertEqual(d['event_override']['fields_changed'], ['shot_sequence'])
        issue = d['issues'][0]
        self.assertEqual((issue['status'], issue['override_revision'], issue['resolved_by']), ('resolved_correction_applied', 1, '검수자'))
        self.assertEqual(REPO.records[CID]['shot_sequence'][3]['shot'], '백핸드 크로스 앵글샷 위너')  # 원본 메모리 레코드 불변
        self.assertEqual(hashlib.sha256(Path(DEFAULT_DATASET).read_bytes()).hexdigest(), SOURCE_SHA)  # 원본 JSONL 불변
        after_other = {c: json.dumps(self.store.detail(c), ensure_ascii=False, sort_keys=True) for c in REPO.records if c != CID}
        self.assertEqual(before_other, after_other)  # 다른 17개 포인트 변화 없음
        reloaded = ReviewStore(REPO, self.tmp / 'state', self.tmp / 'exports').detail(CID)  # 재시작 후 유지
        self.assertEqual(reloaded['shot_sequence'][3]['shot'], NEW_SHOT); self.assertIn('패싱샷', reloaded['template']['text'])
        row = {r['clip_id']: r for r in self.store.list_clips()}[CID]
        self.assertEqual(row['event_override_revision'], 1); self.assertEqual(row['open_issue_count'], 0)

    def test_explicit_approval_required(self):
        for extra, err in [({'approved': False}, ValidationError), ({'approved': 'true'}, ValidationError),
                           ({'approver': ' '}, ValidationError), ({'note': ''}, ValidationError),
                           ({'issue_ids': []}, ValidationError), ({'issue_ids': ['nothex']}, ValidationError),
                           ({'issue_ids': ['0' * 12]}, ConflictError), ({'base_revision': 5}, ConflictError),
                           ({'base_revision': '0'}, ValidationError), ({'extra': 1}, ValidationError)]:
            with self.subTest(extra=extra), self.assertRaises(err):
                self.apply(**extra)
        with self.assertRaises(ConflictError):  # 달라진 것이 없으면 적용 불가
            self.apply(prop=proposal(REPO.records[CID]))
        self.assertEqual(self.store.event_revision(CID), 0)
        self.assertEqual(self.store.open_issues(CID)[0]['status'], 'open')  # 적용 실패 시 해결되지 않음

    def test_contradictions_rejected(self):
        r = REPO.records[CID]
        bad = []
        p = m01_p05_fix(); p['point_winner'] = '위쪽'; bad.append(('winner_not_last_actor', p))
        p = m01_p05_fix(); p['shot_sequence'][3]['player_position'] = '위쪽'; p['point_winner'] = '위쪽'; bad.append(('same_player_twice', p))
        p = m01_p05_fix(); p['shot_sequence'][3]['shot'] = '백핸드 크로스 패싱샷'; bad.append(('winner_without_winner_shot', p))
        p = m01_p05_fix(); p['finish_type'] = '아웃'; bad.append(('out_but_last_is_winner', p))
        p = m01_p05_fix(); p['shot_sequence'][2]['shot'] = '서브'; bad.append(('serve_mid_rally', p))
        p = m01_p05_fix(); p['shot_sequence'][2]['shot'] = '포핸드 위너'; bad.append(('winner_mid_rally', p))
        p = m01_p05_fix(); p['server_position'] = '아래쪽'; bad.append(('server_not_first_actor', p))
        p = m01_p05_fix(); p['shot_sequence'].append({'player_position': '위쪽', 'shot': '포핸드'}); bad.append(('rally_continues_after_winner', p))
        for name, p in bad:
            with self.subTest(name=name):
                pre = self.store.preview_events(CID, p)
                self.assertFalse(pre['valid']); self.assertTrue(pre['problems'])
                with self.assertRaises(ConflictError):
                    self.apply(prop=p)
        malformed = [{**m01_p05_fix(), 'shot_count': 9}, {k: v for k, v in m01_p05_fix().items() if k != 'finish_type'},
                     {**m01_p05_fix(), 'point_winner': '왼쪽'}, {**m01_p05_fix(), 'finish_type': '더블폴트'},
                     {**m01_p05_fix(), 'shot_sequence': []}, {**m01_p05_fix(), 'shot_sequence': [{'player_position': '위쪽', 'shot': '서브'}] * 61},
                     {**m01_p05_fix(), 'shot_sequence': [{'player_position': '위쪽', 'shot': '<script>'}]},
                     {**m01_p05_fix(), 'shot_sequence': [{'player_position': '위쪽', 'shot': '서브', 'order': 9}]}, 'x']
        for p in malformed:
            with self.subTest(p=str(p)[:60]), self.assertRaises(ValidationError):
                self.store.preview_events(CID, p)
        # 원본 검수 완료 11개는 이 화면에서 이벤트를 수정하지 않음
        other = self.store.add_issue('M03_P04', {'field': 'other', 'proposed_value': '', 'note': 'x'})['issues'][0]['id']
        with self.assertRaises(ConflictError):
            self.store.preview_events('M03_P04', proposal(REPO.records['M03_P04']))
        with self.assertRaises(ConflictError):
            self.store.apply_events('M03_P04', {'proposal': proposal(REPO.records['M03_P04']), 'issue_ids': [other], 'approver': 'a',
                                                'note': 'b', 'approved': True, 'base_revision': 0})
        # 더블폴트 구조: 두 서브 선수가 서브 선수와 달라지면 모순
        df = REPO.records['M04_P03']
        new = build_proposed_record(df, {'server_position': '위쪽', 'point_winner': '위쪽', 'finish_type': '더블폴트',
                                         'shot_sequence': [{'player_position': '위쪽'}, {'player_position': '위쪽'}]})
        self.assertTrue(event_problems(new))

    def test_shot_count_follows_sequence(self):
        p = m01_p05_fix()
        p['shot_sequence'][3] = {'player_position': '아래쪽', 'shot': '백핸드 크로스'}
        p['shot_sequence'] += [{'player_position': '위쪽', 'shot': '포핸드 스트로크'}, {'player_position': '아래쪽', 'shot': NEW_SHOT}]
        d = self.apply(prop=p)
        self.assertEqual(d['shot_count'], 6); self.assertIn('6구째', d['template']['text'])
        self.assertEqual(sorted(d['event_override']['fields_changed']), ['shot_count', 'shot_sequence'])

    def test_user_edit_not_overwritten_and_needs_reconfirm(self):
        self.store.save_commentary(CID, {'text': '아래쪽 선수가 4구째 백핸드 크로스 앵글샷 위너로 마무리합니다.'})
        pre = self.store.preview_events(CID, m01_p05_fix())
        self.assertEqual(pre['commentary']['conflict_terms'], ['앵글샷']); self.assertTrue(pre['commentary']['has_user_edit'])
        d = self.apply()
        self.assertEqual(d['current_commentary']['source'], 'user_edit')
        self.assertIn('앵글샷', d['current_commentary']['text'])  # 자동으로 덮어쓰지 않음
        self.assertTrue(d['current_commentary']['needs_reconfirm']); self.assertEqual(d['current_commentary']['conflict_terms'], ['앵글샷'])
        self.assertTrue(any('다시 확인' in b for b in d['review']['blockers']))
        all_checked = {'action': 'complete', 'checklist': {k: True for k in CHECK_KEYS}, 'reviewer': '검수자', 'comment': '',
                       'commentary_seen': d['current_commentary']['text']}
        with self.assertRaises(ConflictError):
            self.store.update_review(CID, all_checked)
        d = self.store.save_commentary(CID, {'text': '아래쪽 선수가 4구째 백핸드 크로스 패싱샷 위너로 마무리합니다.'})
        self.assertFalse(d['current_commentary']['needs_reconfirm'])
        d = self.store.update_review(CID, {**all_checked, 'commentary_seen': d['current_commentary']['text']})
        self.assertEqual(d['review']['state'], 'completed')

    def test_review_checklist_reset_after_correction(self):
        self.store.update_review(CID, {'action': 'save', 'checklist': {k: True for k in CHECK_KEYS}, 'reviewer': '검수자', 'comment': '메모'})
        d = self.apply()
        self.assertEqual(d['review']['state'], 'in_progress'); self.assertEqual(set(d['review']['checklist'].values()), {False})
        self.assertEqual(d['review']['comment'], '메모')

    def test_second_correction_and_revert_to_original(self):
        self.apply()
        issue2 = self.store.add_issue(CID, {'field': 'shot_sequence', 'proposed_value': '', 'note': '원래대로'})['issues'][-1]['id']
        d = self.apply(prop=proposal(REPO.records[CID]), issue=issue2)
        self.assertEqual(d['event_override']['revision'], 2); self.assertEqual(d['event_override']['fields_changed'], [])
        self.assertEqual(d['shot_sequence'], REPO.records[CID]['shot_sequence'])
        self.assertEqual(d['template']['text'], REPO.templates[CID]['text'])
        self.assertEqual(len(d['event_override']['history']), 2)

    def test_tampered_override_file_refused(self):
        self.apply()
        path = self.tmp / 'state' / 'event_overrides.json'; doc = json.loads(path.read_text())
        doc['items'][CID]['fields']['point_winner'] = '위쪽'
        path.write_text(json.dumps(doc, ensure_ascii=False))
        with self.assertRaises(SystemExit):
            ReviewStore(REPO, self.tmp / 'state', self.tmp / 'exports')

    def test_export_includes_override_and_history(self):
        self.apply()
        out = Path(self.store.export_dataset()['export_dir'])
        rows = {json.loads(l)['clip_id']: json.loads(l) for l in (out / 'tennis_commentary_reviewed.jsonl').read_text().splitlines()}
        r = rows[CID]
        self.assertEqual(r['shot_sequence'][3]['shot'], NEW_SHOT); self.assertEqual(r['provenance']['events'], 'human_event_override')
        self.assertEqual(r['provenance']['original_events']['shot_sequence'][3]['shot'], '백핸드 크로스 앵글샷 위너')
        self.assertEqual(r['event_override']['history'][0]['approver'], '검수자'); self.assertIn('패싱샷', r['template_commentary'])
        self.assertEqual(r['event_changes_vs_original'][0]['index'], 4)
        self.assertEqual(r['event_issues'][0]['status'], 'resolved_correction_applied')
        for cid, row in rows.items():
            if cid != CID:
                self.assertEqual(row['provenance']['events'], 'original_dataset_unchanged', cid)
                self.assertEqual(row['shot_sequence'], REPO.records[cid]['shot_sequence'], cid)
        table = list(csv.reader(io.StringIO((out / 'review_export.csv').read_bytes().decode('utf-8-sig'))))
        header = table[0]; row = next(t for t in table if t[0] == CID)
        self.assertEqual(row[header.index('이벤트 수정')], '적용 r1'); self.assertIn('패싱샷', row[header.index('원본 대비 이벤트 변경')])
        with ZipFile(out / 'review_export.xlsx') as z:
            wb = z.read('xl/workbook.xml').decode(); self.assertIn('이벤트수정이력', wb)
            sheets = ''.join(z.read(n).decode() for n in z.namelist() if n.startswith('xl/worksheets/sheet'))
            self.assertIn('백핸드 크로스 패싱샷 위너', sheets); self.assertIn('0:04 영상 재확인', sheets)


class HTTPOverrideTests(Base):
    def setUp(self):
        super().setUp()
        self.server = LocalServer(REPO, 0, self.store)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'
    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(); super().tearDown()
    def post(self, path, body, headers=None):
        h = {'Content-Type': 'application/json', **(headers or {})}
        try:
            with urlopen(Request(self.base + path, data=json.dumps(body).encode(), headers=h, method='POST'), timeout=10) as r:
                return r.status, json.loads(r.read())
        except HTTPError as e:
            return e.code, json.loads(e.read())
    def test_http_preview_apply(self):
        s, b = self.post(f'/api/clips/{CID}/events/preview', m01_p05_fix()); self.assertEqual(s, 200); self.assertTrue(b['valid'])
        body = {'proposal': m01_p05_fix(), 'issue_ids': [self.issue], 'approver': '검수자', 'note': '0:04', 'approved': True, 'base_revision': 0}
        self.assertEqual(self.post(f'/api/clips/{CID}/events/apply', body, {'Origin': 'http://evil.example'})[0], 403)
        self.assertEqual(self.post(f'/api/clips/{CID}/events/apply', {**body, 'approved': False})[0], 400)
        self.assertEqual(self.post('/api/clips/M99_P99/events/preview', m01_p05_fix())[0], 404)
        s, b = self.post(f'/api/clips/{CID}/events/apply', body); self.assertEqual(s, 200)
        self.assertEqual(b['shot_sequence'][3]['shot'], NEW_SHOT)
        self.assertEqual(self.post(f'/api/clips/{CID}/events/apply', body)[0], 409)  # 이미 해결·revision 변경


if __name__ == '__main__':
    unittest.main(verbosity=2)
