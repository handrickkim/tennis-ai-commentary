"""원본 경기 영상(즈베레프–알카라스 1·2세트)에서 자동 분할된 포인트의 사람 검수 저장소.

기존 18개(review_data/)·추가 28개(additional_review_data/)와 완전히 분리된 저장소다.
- 원본 세트 MP4는 읽기만 한다(해시 확인·구간 재생). 포인트 구간은 시작·종료 '시각'으로만 다룬다(잘라낸 파일을 만들지 않음).
- 자동 분할 결과·AI 예측·점수판 보조 판정은 분석 폴더(experiments/fullmatch-zverev-alcaraz-20261123/results)를 읽기만 한다.
  stage1_frozen.sha 로 1차 영상 예측 파일이 바뀌지 않았는지 확인한다.
- AI 예측·점수판 판정은 참고 정보이며 입력값·정답으로 자동 반영하지 않는다(사람이 '참고값 넣기'를 누른 경우 그 사실을 기록).
- 자동 분할에서 '검수 필요'로 남은 구간은 재생·확인만 가능하고 입력·검수 완료·학습 데이터 포함이 불가능하다.
- 사람 입력의 형식·정합성 검사, 해설 초안, 원자적 저장은 additional_store / review_store 의 기존 함수를 그대로 쓴다.
- 한 경기(session_id 하나)이므로 1·2세트를 학습/평가에 나눠 배정하지 않도록 split_group 을 session_id 로 고정해 내보낸다.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import csv, hashlib, io, json, os, re, shutil, tempfile, threading, unicodedata

from additional_store import (parse_events, build_record, draft_template, error_position, shots_brief, sha256_path,
                              RALLY_FINISHES, SERVE_FINISHES, FINISHES)
from review_store import (KST, CHECK_ITEMS, CHECK_KEYS, MAX_COMMENTARY, MAX_REVIEWER, MAX_COMMENT, MAX_SHOTS, MAX_SHOT_TEXT,
                          ValidationError, ConflictError, atomic_write_bytes, clean_text, now_iso, only_keys)

SCHEMA = 'tennis-match-review/1'
SESSION_ID = 'zverev_alcaraz_match_01'
POINT_ID_RE = r'ZA_S[12]_P\d{2}'
SET_ID_RE = r'set_0[12]'
SAVE_KEYS = {'action', 'base_revision', 'events', 'commentary', 'reviewer', 'comment', 'checklist', 'ai_reference_used'}
EXPORT_PREFIX = 'gold-match-zverev-alcaraz'
EXPORT_DIR_RE = re.compile(EXPORT_PREFIX + r'-\d{8}-\d{6}-[0-9a-f]{8}(-\d{1,3})?')
EXPORT_FILES = ('match_points_reviewed.jsonl', 'match_points_excluded.jsonl', 'match_review_export.xlsx',
                'match_review_export.csv', 'manifest.json')
STATE_LABELS = {'not_started': '미검수 · 미입력', 'in_progress': '미검수 · 입력 중', 'completed': '검수 완료'}
POS = ('위쪽', '아래쪽')
AGREEMENT_LABELS = {'agree': '일치', 'disagree': '불일치', 'scoreboard_unavailable': '점수판 판정 불가',
                    'scoreboard_only': '영상 미확정 · 점수판만 판정'}
ANALYSIS_FILES = ('points_final.json', 'video_predictions.jsonl', 'scoreboard_crosscheck.jsonl', 'frame_manifest.json')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- registry
def _verify_videos(video_dir: Path):
    """업로드 검증 JSON(세트별 SHA-256)과 실제 파일을 대조한다. {set_id: {path, sha256, size, filename}}"""
    reports = sorted(video_dir.glob('upload-verification-*.json'))
    if len(reports) != 1:
        raise ValueError(f'{video_dir}: 업로드 검증 JSON이 정확히 1개 있어야 합니다(현재 {len(reports)}개).')
    report = json.loads(reports[0].read_text(encoding='utf-8'))
    if report.get('success') is not True or report.get('session_id') != SESSION_ID:
        raise ValueError('업로드 검증 결과가 성공이 아니거나 session_id 가 다릅니다.')
    on_disk = {unicodedata.normalize('NFC', p.name): p for p in video_dir.iterdir() if p.suffix.lower() == '.mp4'}
    out = {}
    for f in report['files']:
        name = unicodedata.normalize('NFC', f['filename'])
        if name not in on_disk or on_disk[name].stat().st_size != f['size']:
            raise ValueError(f'{name}: 파일이 없거나 크기가 업로드 검증값과 다릅니다.')
        out[f['set_id']] = {'path': on_disk[name].resolve(), 'sha256': f['sha256'], 'size': f['size'], 'filename': name}
    return out, reports[0]


def build_registry(analysis_dir: Path, videos):
    """분석 결과(읽기 전용) → 포인트 목록. 정답 라벨은 없다(사람 판독 참조표도 쓰지 않음)."""
    res = analysis_dir / 'results'
    frozen = {line.split()[1].split('/')[-1]: line.split()[0] for line in (res / 'stage1_frozen.sha').read_text().splitlines() if line.strip()}
    for name, digest in frozen.items():
        if _sha(res / name) != digest:
            raise ValueError(f'{name}: 1차 결과 고정 해시(stage1_frozen.sha)와 다릅니다.')
    pts = json.loads((res / 'points_final.json').read_text())['points']
    vp = {}
    for line in (res / 'video_predictions.jsonl').read_text().splitlines():
        r = json.loads(line); vp[(r['point_id'], r['frames_kind'])] = r
    cc = {}
    for line in (res / 'scoreboard_crosscheck.jsonl').read_text().splitlines():
        r = json.loads(line); cc[(r['point_id'], r['frames_kind'])] = r
    registry = []
    for p in pts:
        pid = p['point_id']
        if not re.fullmatch(POINT_ID_RE, pid) or p['set_id'] not in videos:
            raise ValueError(f'{pid}: 포인트 ID 또는 세트 정보 오류')
        fps = p['source_fps']; a, e = p['window']; pe = p['post'][1]
        item = {'point_id': pid, 'session_id': SESSION_ID, 'set_id': p['set_id'], 'video_file': videos[p['set_id']]['filename'],
                'video_sha256': videos[p['set_id']]['sha256'], 'segmentation_status': p['status'],
                'segmentation_reasons': p['reasons'], 'fps': fps,
                'start_seconds': round(a / fps, 3), 'end_seconds': round(e / fps, 3), 'post_end_seconds': round(pe / fps, 3),
                'start_frame': a, 'end_frame': e, 'post_end_frame': pe, 'play_seconds': round((e - a) / fps, 2),
                'trimmed_leading_seconds': p.get('trimmed_leading_seconds', 0), 'ai': None, 'scoreboard': None}
        v = vp.get((pid, 'variable')); u = vp.get((pid, 'uniform8')); x = cc.get((pid, 'variable'))
        if (v is None) != (p['status'] != 'confirmed'):
            raise ValueError(f'{pid}: 자동 확정 여부와 AI 예측 존재 여부가 맞지 않습니다.')
        if v:
            item['ai'] = {
                'status': 'AI 예측 · 미검증', 'model': v['model'], 'adapters': v['adapters'],
                'variable': {'prediction': v['video_prediction'], 'votes': v['vote_counts'], 'frame_count': v['frame_count'],
                             'frame_times': v['frame_times']},
                'uniform8': {'prediction': u['video_prediction'], 'votes': u['vote_counts'], 'frame_count': u['frame_count'],
                             'frame_times': u['frame_times']},
                'last_shot': v['events_v2']['last_shot'], 'shot_count': v['events_v2']['shot_count'],
                'last_shot_reliability': v['events_v2']['reliability'],
                'note': '이 경기를 학습하지 않은 core3 어댑터 4개 다수결(3/4 이상만 채택). 마지막 타구는 이벤트 어댑터 참고값(신뢰도 낮음).'}
            sb = x['scoreboard']
            item['scoreboard'] = {'status': '점수판 보조 판정', 'before': sb['before'], 'after': sb['after'],
                                  'decision': sb['decision']['status'], 'reason': sb['decision'].get('reason'),
                                  'serving_row': sb['serving_row'], 'winner_side': sb['winner_side'],
                                  'agreement': x['winner_agreement'], 'agreement_label': AGREEMENT_LABELS[x['winner_agreement']],
                                  'mapping_note': '점수판 득점 줄 → 화면 위치 변환에 AI 서브 선수 예측(가변 프레임)을 사용'}
        registry.append(item)
    return registry, frozen


# ---------------------------------------------------------------- store
class MatchStore:
    def __init__(self, analysis_dir: Path, video_dir: Path, state_dir: Path, export_root: Path, verify_hashes=True):
        self.analysis_dir = Path(analysis_dir).resolve()
        self.video_dir = Path(video_dir).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.export_root = Path(export_root).resolve()
        self.lock = threading.RLock()
        self.videos, self.report_path = _verify_videos(self.video_dir)
        if verify_hashes:
            for sid, v in self.videos.items():
                if sha256_path(v['path']) != v['sha256']:
                    raise SystemExit(f"{v['filename']}: SHA-256이 업로드 검증값과 다릅니다. 원본을 확인하세요.")
        registry, self.frozen = build_registry(self.analysis_dir, self.videos)
        self.points = {r['point_id']: r for r in registry}
        self._check_registry_file(registry)
        self.items = self._load()

    # ----- persistence
    def _path(self, name):
        return self.state_dir / name

    def _check_registry_file(self, registry):
        path = self._path('registry.json')
        keys = ('point_id', 'set_id', 'video_sha256', 'start_frame', 'end_frame', 'segmentation_status')
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if [{k: r[k] for k in keys} for r in saved['points']] != [{k: r[k] for k in keys} for r in registry]:
                raise SystemExit(f'{path}: 저장된 포인트 등록과 현재 분석 결과가 다릅니다. 분석 폴더를 확인하세요.')
            return
        doc = {'schema': SCHEMA, 'session_id': SESSION_ID, 'created_at': now_iso(), 'analysis_dir': str(self.analysis_dir),
               'video_dir': str(self.video_dir), 'upload_verification': str(self.report_path), 'stage1_frozen': self.frozen,
               'count': len(registry), 'confirmed': sum(r['segmentation_status'] == 'confirmed' for r in registry),
               'note': 'AI 예측과 점수판 보조 판정은 참고값이며, 사람이 검수 완료한 값만 정답 데이터가 됩니다.',
               'points': registry}
        atomic_write_bytes(path, json.dumps(doc, ensure_ascii=False, indent=2).encode('utf-8'))

    def _load(self):
        path = self._path('annotations.json')
        if not path.exists():
            return {}
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise SystemExit(f'{path} 를 읽을 수 없습니다({error}). 파일을 지우지 말고 백업과 비교해 확인하세요.')
        if not isinstance(doc, dict) or doc.get('schema') != SCHEMA or not isinstance(doc.get('items'), dict):
            raise SystemExit(f'{path} 형식이 올바르지 않습니다.')
        for pid, item in doc['items'].items():
            if pid not in self.points or self.points[pid]['segmentation_status'] != 'confirmed':
                raise SystemExit(f'{path}: 입력할 수 없는 포인트 기록이 있습니다: {pid}')
            if item.get('video_sha256') != self.points[pid]['video_sha256']:
                raise SystemExit(f'{path}: {pid} 기록이 다른 영상 파일에 대한 것입니다.')
            if item['status'] == 'completed':
                _, problems = build_record(parse_events(item['events']))
                if problems:
                    raise SystemExit(f'{path}: {pid} 검수 완료 기록이 검증을 통과하지 못합니다: {problems}')
        return doc['items']

    def _save(self):
        doc = {'schema': SCHEMA, 'session_id': SESSION_ID, 'updated_at': now_iso(), 'items': self.items}
        atomic_write_bytes(self._path('annotations.json'), json.dumps(doc, ensure_ascii=False, indent=2).encode('utf-8'))

    def _log(self, action, pid, **fields):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self._path('history.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps({'at': now_iso(), 'action': action, 'point_id': pid, **fields}, ensure_ascii=False) + '\n')
            f.flush(); os.fsync(f.fileno())

    def require(self, pid):
        if not isinstance(pid, str) or pid not in self.points:
            raise KeyError(pid)

    def require_editable(self, pid):
        self.require(pid)
        if self.points[pid]['segmentation_status'] != 'confirmed':
            raise ConflictError('자동 분할에서 검수 필요로 남은 구간입니다. 경계가 확정되지 않아 입력·검수할 수 없습니다.')

    def video_path(self, set_id):
        if set_id not in self.videos:
            raise KeyError(set_id)
        return self.videos[set_id]['path']

    # ----- views
    @staticmethod
    def _empty_events():
        return {'server_position': None, 'point_winner': None, 'finish_type': None, 'shot_count': None,
                'serve_attempts': None, 'shots': []}

    def status(self, pid):
        return (self.items.get(pid) or {}).get('status', 'not_started')

    def consistency(self, pid, record):
        """사람 입력과 보조 정보의 관계(차단은 blockers 에서). 마지막 타구는 입력한 타구 순서에서만 계산한다."""
        sb = self.points[pid]['scoreboard'] or {}
        seq = record.get('shot_sequence') or []
        last = seq[-1] if seq else None
        out = {'last_shot': ({'player_position': last.get('player_position'), 'shot': last.get('shot'),
                              'result': last.get('result')} if last else None),
               'scoreboard_winner': sb.get('winner_side') if sb.get('decision') == 'decided' else None,
               'winner_vs_scoreboard': None}
        if out['scoreboard_winner'] and record.get('point_winner'):
            out['winner_vs_scoreboard'] = 'match' if record['point_winner'] == out['scoreboard_winner'] else 'differs'
        return out

    def blockers(self, pid, item, problems, record):
        out = []
        if problems:
            out.append('이벤트 입력 확인 필요: ' + ' '.join(problems))
        if not item.get('commentary'):
            out.append('한국어 중계 해설을 입력해야 합니다.')
        if not item.get('reviewer'):
            out.append('검수자 이름을 입력해야 합니다.')
        if not all((item.get('checklist') or {}).get(k) for k in CHECK_KEYS):
            out.append('영상 대조 체크리스트 5개 항목을 모두 확인해야 합니다.')
        if self.consistency(pid, record)['winner_vs_scoreboard'] == 'differs' and not item.get('comment'):
            out.append('입력한 득점 선수가 점수판 보조 판정과 다릅니다. 검수 의견에 영상 확인 근거를 적어 주세요.')
        return out

    def detail(self, pid):
        self.require(pid)
        with self.lock:
            meta = self.points[pid]
            editable = meta['segmentation_status'] == 'confirmed'
            item = deepcopy(self.items.get(pid) or {})
            events = item.get('events') or self._empty_events()
            record, problems = build_record(parse_events(events))
            state = item.get('status', 'not_started')
            return {**deepcopy(meta), 'editable': editable,
                    'video_url': f"/match-video/{meta['set_id']}", 'playback_format': 'original MP4 (H.264) · 구간 재생',
                    'video_bytes': self.videos[meta['set_id']]['size'],
                    'state': state, 'state_label': STATE_LABELS[state] if editable else '검수 필요 구간 · 입력 불가',
                    'confirmed': state == 'completed', 'revision': item.get('revision', 0),
                    'events': events, 'record': record, 'problems': problems, 'events_valid': not problems,
                    'error_position': error_position(record) if not problems else None,
                    'template_draft': None if problems else draft_template(record),
                    'consistency': self.consistency(pid, record),
                    'commentary': item.get('commentary', ''), 'reviewer': item.get('reviewer', ''), 'comment': item.get('comment', ''),
                    'ai_reference_used': bool(item.get('ai_reference_used')),
                    'checklist': {k: bool((item.get('checklist') or {}).get(k)) for k in CHECK_KEYS},
                    'check_items': [{'key': k, 'label': v} for k, v in CHECK_ITEMS],
                    'updated_at': item.get('updated_at'), 'completed_at': item.get('completed_at'),
                    'blockers': [] if (state == 'completed' or not editable) else self.blockers(pid, {**item, 'events': events}, problems, record),
                    'finishes': list(FINISHES),
                    'limits': {'commentary': MAX_COMMENTARY, 'reviewer': MAX_REVIEWER, 'comment': MAX_COMMENT,
                               'shots': MAX_SHOTS, 'shot_text': MAX_SHOT_TEXT}}

    def list_points(self):
        with self.lock:
            rows = []
            for pid, m in self.points.items():
                item = self.items.get(pid) or {}; ev = item.get('events') or {}; state = item.get('status', 'not_started')
                ai = (m['ai'] or {}).get('variable', {}).get('prediction') or {}
                rows.append({'point_id': pid, 'set_id': m['set_id'], 'segmentation_status': m['segmentation_status'],
                             'segmentation_reasons': m['segmentation_reasons'],
                             'start_seconds': m['start_seconds'], 'end_seconds': m['end_seconds'], 'play_seconds': m['play_seconds'],
                             'state': state, 'state_label': STATE_LABELS[state], 'confirmed': state == 'completed',
                             'finish_type': ev.get('finish_type'), 'point_winner': ev.get('point_winner'),
                             'ai_finish': ai.get('finish_type'), 'ai_winner': ai.get('point_winner'),
                             'agreement': (m['scoreboard'] or {}).get('agreement'), 'reviewer': item.get('reviewer') or None})
            return rows

    def progress(self):
        with self.lock:
            conf = [p for p, m in self.points.items() if m['segmentation_status'] == 'confirmed']
            states = [self.status(p) for p in conf]
            return {'session_id': SESSION_ID, 'candidates': len(self.points), 'total': len(conf),
                    'needs_segment_review': len(self.points) - len(conf),
                    'completed': states.count('completed'), 'in_progress': states.count('in_progress'),
                    'not_started': states.count('not_started'),
                    'agreement': {k: sum((self.points[p]['scoreboard'] or {}).get('agreement') == k for p in conf) for k in AGREEMENT_LABELS}}

    # ----- mutations
    def preview(self, pid, body):
        self.require_editable(pid)
        only_keys(body, {'events'})
        events = parse_events(body.get('events'))
        record, problems = build_record(events)
        return {'point_id': pid, 'events': events, 'record': record, 'problems': problems, 'valid': not problems,
                'error_position': error_position(record) if not problems else None,
                'template_draft': None if problems else draft_template(record), 'consistency': self.consistency(pid, record)}

    def save(self, pid, body):
        self.require_editable(pid)
        only_keys(body, SAVE_KEYS)
        action = body.get('action')
        if action not in ('save', 'complete', 'reopen'):
            raise ValidationError('action은 save, complete, reopen 중 하나여야 합니다.')
        if type(body.get('base_revision')) is not int:
            raise ValidationError('base_revision(정수)이 필요합니다.')
        with self.lock:
            current = self.items.get(pid) or {'status': 'not_started', 'revision': 0}
            if body['base_revision'] != current.get('revision', 0):
                raise ConflictError('다른 창에서 먼저 저장되었습니다. 새로고침한 뒤 다시 확인하세요.')
            item = deepcopy(current)
            if action == 'reopen':
                only_keys(body, {'action', 'base_revision'})
                if item['status'] != 'completed':
                    raise ConflictError('검수 완료 상태가 아닙니다.')
                item.update(status='in_progress', reopened_at=now_iso()); item.pop('completed_at', None)
            else:
                if item['status'] == 'completed':
                    raise ConflictError('이미 검수 완료된 포인트입니다. 수정하려면 먼저 검수 완료를 취소하세요.')
                events = parse_events(body.get('events', self._empty_events()))
                commentary = clean_text(body.get('commentary'), '해설', MAX_COMMENTARY)
                reviewer = clean_text(body.get('reviewer'), '검수자 이름', MAX_REVIEWER, multiline=False)
                comment = clean_text(body.get('comment'), '검수 의견', MAX_COMMENT)
                used = body.get('ai_reference_used', item.get('ai_reference_used', False))
                if type(used) is not bool:
                    raise ValidationError('ai_reference_used 는 true/false 여야 합니다.')
                checklist = body.get('checklist', {k: False for k in CHECK_KEYS})
                if not isinstance(checklist, dict) or set(checklist) != set(CHECK_KEYS) or not all(type(v) is bool for v in checklist.values()):
                    raise ValidationError('체크리스트는 ' + ', '.join(CHECK_KEYS) + ' 5개 항목의 true/false여야 합니다.')
                record, problems = build_record(events)
                item.update(events=events, commentary=commentary, reviewer=reviewer, comment=comment, checklist=checklist,
                            ai_reference_used=bool(item.get('ai_reference_used')) or used,
                            status='in_progress', updated_at=now_iso(), video_sha256=self.points[pid]['video_sha256'])
                if action == 'complete':
                    blockers = self.blockers(pid, item, problems, record)
                    if blockers:
                        raise ConflictError('검수 완료할 수 없습니다: ' + ' '.join(blockers))
                    if events['finish_type'] not in RALLY_FINISHES:
                        item['events'] = {**events, 'shots': []}
                    item.update(status='completed', completed_at=now_iso(), completed_record=record,
                                commentary_equals_template_draft=commentary == draft_template(record))
            item['revision'] = current.get('revision', 0) + 1
            previous = self.items.get(pid)
            self.items[pid] = item
            try:
                self._save()
            except BaseException:
                if previous is None:
                    self.items.pop(pid, None)
                else:
                    self.items[pid] = previous
                raise
            self._log({'save': 'saved', 'complete': 'completed', 'reopen': 'reopened'}[action], pid,
                      revision=item['revision'], reviewer=item.get('reviewer') or None,
                      finish_type=(item.get('events') or {}).get('finish_type'))
            return self.detail(pid)

    # ----- export (이 경기만, 기존 46개와 분리)
    def rows(self):
        out = []
        for pid, m in self.points.items():
            item = self.items.get(pid) or {}; state = item.get('status', 'not_started')
            done = state == 'completed' and m['segmentation_status'] == 'confirmed'
            record, problems = build_record(parse_events(item.get('events') or self._empty_events()))
            row = {'clip_id': pid, 'session_id': SESSION_ID, 'split_group': SESSION_ID, 'set_id': m['set_id'],
                   'video_path': str(self.videos[m['set_id']]['path']),
                   'clip_start_seconds': m['start_seconds'], 'clip_end_seconds': m['end_seconds'],
                   'post_end_seconds': m['post_end_seconds'], 'clip_start_frame': m['start_frame'], 'clip_end_frame': m['end_frame'],
                   **record, 'error_position': error_position(record) if not problems else None,
                   'commentary': item.get('commentary') or None, 'commentary_reviewed': done, 'evaluation_eligible': done,
                   'dataset_status': 'human_reviewed' if done else (
                       'segment_needs_review' if m['segmentation_status'] != 'confirmed' else
                       ('unreviewed_in_progress' if state == 'in_progress' else 'unreviewed_not_started')),
                   'data_source': SESSION_ID,
                   'review': {'state': state, 'reviewer': item.get('reviewer') or None, 'comment': item.get('comment') or None,
                              'checklist': {k: bool((item.get('checklist') or {}).get(k)) for k in CHECK_KEYS},
                              'completed_at': item.get('completed_at'), 'revision': item.get('revision', 0), 'event_problems': problems},
                   'provenance': {'events': 'human_entered_semiauto_ui' if done else 'unconfirmed',
                                  'commentary': 'human_written_semiauto_ui' if done else 'unconfirmed',
                                  'commentary_equals_template_draft': item.get('commentary_equals_template_draft'),
                                  'ai_reference_used_in_input': bool(item.get('ai_reference_used')),
                                  'segmentation': {'status': m['segmentation_status'], 'reasons': m['segmentation_reasons'],
                                                   'trimmed_leading_seconds': m['trimmed_leading_seconds']},
                                  'video_sha256': m['video_sha256'], 'video_file': m['video_file'],
                                  'ai_prediction_not_label': m['ai'], 'scoreboard_aux_not_label': m['scoreboard'],
                                  'split_note': '한 경기(1·2세트)이므로 학습/평가 분할 시 split_group 단위로 함께 배정'}}
            out.append(row)
        return out

    def export_request(self, body):
        only_keys(body, set())
        return self.export()

    def export(self):
        from xlsx_utils import create_workbook
        with self.lock:
            rows = self.rows(); snapshot = deepcopy(self.items); progress = self.progress()
        eligible = [r for r in rows if r['commentary_reviewed'] is True and r['evaluation_eligible'] is True]
        excluded = [r for r in rows if not r['evaluation_eligible']]
        main = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in eligible).encode('utf-8')
        rest = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in excluded).encode('utf-8')
        digest = hashlib.sha256(main).hexdigest()
        stamp = datetime.now(KST).strftime('%Y%m%d-%H%M%S')
        name, n = f'{EXPORT_PREFIX}-{stamp}-{digest[:8]}', 1
        while (self.export_root / name).exists():
            n += 1; name = f'{EXPORT_PREFIX}-{stamp}-{digest[:8]}-{n}'
        final_dir = self.export_root / name
        self.export_root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix='.export-match-', dir=self.export_root))
        table = export_table(rows)
        counts = {'candidates': len(rows), 'confirmed_segments': progress['total'],
                  'segment_needs_review': progress['needs_segment_review'],
                  'eligible_for_training_evaluation': len(eligible), 'excluded': len(excluded),
                  'by_state': {s: sum(r['review']['state'] == s and r['dataset_status'] != 'segment_needs_review' for r in rows) for s in STATE_LABELS},
                  'eligible_by_finish_type': {f: sum(r['finish_type'] == f for r in eligible) for f in FINISHES},
                  'eligible_by_set': {s: sum(r['set_id'] == s for r in eligible) for s in self.videos}}
        try:
            (tmp / EXPORT_FILES[0]).write_bytes(main)
            (tmp / EXPORT_FILES[1]).write_bytes(rest)
            buffer = io.StringIO(); csv.writer(buffer, lineterminator='\r\n').writerows(table)
            (tmp / EXPORT_FILES[3]).write_bytes(buffer.getvalue().encode('utf-8-sig'))
            create_workbook(tmp / EXPORT_FILES[2], export_sheets(rows, table, counts))
            manifest = {'created_at': now_iso(), 'export_name': name, 'session_id': SESSION_ID, 'counts': counts,
                        'inclusion_rule': '자동 분할 확정 + 사람 검수 완료(commentary_reviewed=true AND evaluation_eligible=true)인 포인트만 학습·평가 JSONL에 포함',
                        'split_rule': f'split_group={SESSION_ID}: 1·2세트를 학습/평가에 나눠 배정하지 말 것(한 경기)',
                        'separation': '기존 18개·추가 28개 데이터셋과 합치지 않은 별도 데이터셋',
                        'videos': {s: {'file': v['filename'], 'sha256': v['sha256']} for s, v in self.videos.items()},
                        'analysis_dir': str(self.analysis_dir), 'stage1_frozen': self.frozen, 'state_dir': str(self.state_dir),
                        'annotations_snapshot': snapshot,
                        'files': {f: hashlib.sha256((tmp / f).read_bytes()).hexdigest() for f in EXPORT_FILES[:4]},
                        'notes': ['원본 세트 MP4·기존 데이터셋·기존 내보내기 폴더는 변경하지 않았습니다.',
                                  '포인트 구간은 원본 세트 영상의 시작·종료 시각(clip_start/end_seconds)으로 표시합니다. 잘라낸 영상 파일은 만들지 않았습니다.',
                                  'AI 예측(provenance.ai_prediction_not_label)과 점수판 보조 판정(provenance.scoreboard_aux_not_label)은 라벨이 아닙니다.',
                                  '자동 분할에서 검수 필요로 남은 4개 구간은 제외 목록에만 있습니다.']}
            (tmp / EXPORT_FILES[4]).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            for f in EXPORT_FILES:
                os.chmod(tmp / f, 0o440)
            os.chmod(tmp, 0o750)
            if final_dir.exists():
                raise ConflictError('같은 이름의 내보내기 폴더가 생겼습니다. 다시 시도하세요.')
            os.rename(tmp, final_dir)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        with self.lock:
            self._log('exported', None, export_dir=str(final_dir), counts=counts)
        return {'export_name': name, 'export_dir': str(final_dir), 'counts': counts,
                'files': {f: f'/api/exports/{name}/{f}' for f in EXPORT_FILES}}

    def list_exports(self):
        out = []
        for d in sorted(self.export_root.glob(EXPORT_PREFIX + '-*')):
            if d.is_dir() and EXPORT_DIR_RE.fullmatch(d.name) and (d / 'manifest.json').is_file():
                m = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
                out.append({'export_name': d.name, 'created_at': m.get('created_at'), 'counts': m.get('counts'),
                            'files': {f: f'/api/exports/{d.name}/{f}' for f in EXPORT_FILES}})
        return out

    def export_file(self, name, filename):
        if not EXPORT_DIR_RE.fullmatch(name) or filename not in EXPORT_FILES:
            raise KeyError(filename)
        path = (self.export_root / name / filename).resolve()
        if path.parent.parent != self.export_root or not path.is_file():
            raise KeyError(filename)
        return path


# ---------------------------------------------------------------- export tables
def export_table(rows):
    header = ['clip_id', '세트', '시작(초)', '종료(초)', '학습·평가 포함', '데이터 상태', '검수자', '검수 완료 시각', '검수 의견',
              '서브 선수', '득점 선수', '종료 방식', '실수 선수', '타구 수', '서브 시도', '타구 순서', '해설(commentary)',
              'AI 서브(미검증)', 'AI 득점(미검증)', 'AI 종료 방식(미검증)', '점수판 득점(보조)', '영상·점수판 일치', 'session_id']
    table = [header]
    for r in rows:
        rv = r['review']; prov = r['provenance']; ai = ((prov['ai_prediction_not_label'] or {}).get('variable') or {}).get('prediction') or {}
        sb = prov['scoreboard_aux_not_label'] or {}
        table.append([r['clip_id'], r['set_id'], r['clip_start_seconds'], r['clip_end_seconds'],
                      'O' if r['evaluation_eligible'] else 'X', r['dataset_status'], rv.get('reviewer') or '', rv.get('completed_at') or '',
                      rv.get('comment') or '', r.get('server_position') or '', r.get('point_winner') or '', r.get('finish_type') or '',
                      r.get('error_position') or '', r.get('shot_count') if r.get('shot_count') is not None else '',
                      r.get('serve_attempts') if r.get('serve_attempts') is not None else '',
                      shots_brief(r.get('shot_sequence') or []), r.get('commentary') or '',
                      ai.get('server') or '', ai.get('point_winner') or '', ai.get('finish_type') or '',
                      sb.get('winner_side') or '', sb.get('agreement_label') or '', r['session_id']])
    return table


def export_sheets(rows, table, counts):
    shots = [['clip_id', '세트', '순서', '서브 시도', '선수', '타구', '결과']]
    for r in rows:
        for i, s in enumerate(r.get('shot_sequence') or [], 1):
            shots.append([r['clip_id'], r['set_id'], s.get('order') or '', s.get('attempt') or '', s.get('player_position') or '',
                          s.get('shot') or '', s.get('result') or ''])
    info = [['항목', '값'], ['포인트 후보', counts['candidates']], ['자동 분할 확정', counts['confirmed_segments']],
            ['분할 검수 필요(제외)', counts['segment_needs_review']], ['학습·평가 포함(검수 완료)', counts['eligible_for_training_evaluation']],
            ['제외', counts['excluded']]]
    info += [[f'상태: {STATE_LABELS[s]}', n] for s, n in counts['by_state'].items()]
    info += [[f'포함 행 종료 방식: {f}', n] for f, n in counts['eligible_by_finish_type'].items()]
    info += [['안내', 'AI 예측·점수판 판정 열은 참고값이며 라벨이 아닙니다.'],
             ['안내', f'session_id={SESSION_ID} 한 경기입니다. 1·2세트를 학습/평가에 나눠 배정하지 마세요.']]
    widths = [12, 8, 9, 9, 10, 22, 10, 22, 30, 9, 9, 10, 9, 7, 7, 60, 60, 10, 10, 12, 10, 14, 24]
    return [{'name': '전체목록', 'rows': table, 'widths': widths, 'freeze_cols': 1},
            {'name': '타구순서', 'rows': shots, 'widths': [12, 8, 6, 8, 8, 24, 10], 'row_height': 18},
            {'name': '요약', 'rows': info, 'widths': [30, 90], 'row_height': 24, 'filter': False}]
