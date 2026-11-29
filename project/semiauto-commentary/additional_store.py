"""추가 영상(미검수) 등록·사람 검수 입력·전체 데이터셋 내보내기.

기존 18개(원본 JSONL + review_data/)와 완전히 분리된 저장소다.
- 원본 MP4는 읽기만 한다(재생·해시 확인). 파일명은 종료 유형 '후보'로만 표시한다.
- 사람이 입력한 이벤트·해설·검수 상태는 state_dir(기본 additional_review_data/)의 JSON에만 저장한다
  (review_store.atomic_write_bytes 재사용: 임시 파일 → fsync → os.replace).
- 검수 완료(completed)된 영상만 학습·평가용 JSONL에 들어간다. 미검수는 별도 파일에 제외 목록으로만 남는다.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import csv, hashlib, io, json, os, re, shutil, tempfile, threading, unicodedata

from domain import generate_template, validate_events, POSITIONS
from review_store import (KST, CHECK_ITEMS, CHECK_KEYS, MAX_COMMENTARY, MAX_REVIEWER, MAX_COMMENT, MAX_SHOTS, MAX_SHOT_TEXT,
                          _SHOT_TEXT, ValidationError, ConflictError, atomic_write_bytes, clean_text, event_problems,
                          now_iso, only_keys, opposite)

SCHEMA = 'tennis-additional-review/1'
BATCH = 'additional-videos-20261121'
ID_PREFIX = 'ADD'
CLIP_ID_RE = re.compile(r'ADD_\d{2}')
FILENAME_RE = re.compile(r'(NET|OUT|Serve_ace|WINNER|더블폴트)(\d+)\.mp4')
# 파일명 → 종료 유형 '후보'(미확정). 실제 값은 사람이 영상을 보고 고른다.
CANDIDATES = {'NET': '네트 실수', 'OUT': '아웃', 'Serve_ace': '서브 에이스', 'WINNER': '위너', '더블폴트': '더블폴트'}
CATEGORY_ORDER = ('NET', 'OUT', 'Serve_ace', 'WINNER', '더블폴트')
RALLY_FINISHES = ('위너', '네트 실수', '아웃')
SERVE_FINISHES = ('서브 에이스', '서비스 위너')   # 서브 한 번으로 끝난 득점(일반 위너와 구분)
FINISHES = RALLY_FINISHES + ('더블폴트',) + SERVE_FINISHES
EVENT_KEYS = {'server_position', 'point_winner', 'finish_type', 'shot_count', 'serve_attempts', 'shots'}
SAVE_KEYS = {'action', 'base_revision', 'events', 'commentary', 'reviewer', 'comment', 'checklist'}
COMBINED_DIR_RE = re.compile(r'gold-combined-\d{8}-\d{6}-[0-9a-f]{8}(-\d{1,3})?')
COMBINED_FILES = ('tennis_commentary_combined_reviewed.jsonl', 'unreviewed_excluded.jsonl',
                  'combined_review_export.xlsx', 'combined_review_export.csv', 'manifest.json')
STATE_LABELS = {'not_started': '미검수 · 미입력', 'in_progress': '미검수 · 입력 중', 'completed': '검수 완료'}


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- registry
def build_registry(video_dir: Path):
    """업로드 검증 JSON과 실제 파일(크기·SHA-256)을 대조해 고정 순서의 clip_id를 만든다."""
    video_dir = Path(video_dir).resolve()
    reports = sorted(video_dir.glob('upload-verification-*.json'))
    if len(reports) != 1:
        raise ValueError(f'{video_dir}: 업로드 검증 JSON이 정확히 1개 있어야 합니다(현재 {len(reports)}개).')
    report = json.loads(reports[0].read_text(encoding='utf-8'))
    if report.get('success') is not True or report.get('failed_count') != 0:
        raise ValueError('업로드 검증 결과가 성공이 아닙니다.')
    expected = {}
    for f in report['files']:
        name = unicodedata.normalize('NFC', f['filename'])
        if f.get('status') not in ('uploaded_and_hash_matched', 'already_present_and_hash_matched'):
            raise ValueError(f'{name}: 업로드 검증 상태 {f.get("status")}')
        expected[name] = f
    on_disk = {unicodedata.normalize('NFC', p.name): p for p in video_dir.iterdir() if p.suffix.lower() == '.mp4'}
    if set(on_disk) != set(expected):
        raise ValueError(f'검증 목록과 실제 MP4 목록이 다릅니다: 없음 {sorted(set(expected) - set(on_disk))}, 추가 {sorted(set(on_disk) - set(expected))}')
    items = []
    for name, path in on_disk.items():
        m = FILENAME_RE.fullmatch(name)
        if not m:
            raise ValueError(f'{name}: 파일명 규칙(NET/OUT/Serve_ace/WINNER/더블폴트 + 번호)과 다릅니다.')
        size = path.stat().st_size
        if size != expected[name]['size']:
            raise ValueError(f'{name}: 크기가 업로드 검증값과 다릅니다.')
        items.append((CATEGORY_ORDER.index(m[1]), int(m[2]), name, path, m[1], size, expected[name]['sha256']))
    items.sort()
    registry = []
    for i, (_, number, name, path, category, size, sha) in enumerate(items, 1):
        registry.append({'clip_id': f'{ID_PREFIX}_{i:02d}', 'source_filename': name, 'video_path': str(path),
                         'size': size, 'sha256': sha, 'filename_category': category, 'filename_number': number,
                         'filename_finish_candidate': CANDIDATES[category]})
    return registry, reports[0]


# ---------------------------------------------------------------- event input
def _position(value, label, required):
    if value is None or value == '':
        if required:
            raise ConflictError(f'{label}을(를) 선택해야 합니다.')
        return None
    if value not in POSITIONS:
        raise ValidationError(f'{label}은(는) 위쪽 또는 아래쪽이어야 합니다.')
    return value


def parse_events(raw):
    """화면 입력을 형식 검사해 정리한다(400: 허용되지 않는 값). 미입력(None)은 그대로 둔다."""
    only_keys(raw, EVENT_KEYS)
    ev = {'server_position': _position(raw.get('server_position'), '서브 선수', False),
          'point_winner': _position(raw.get('point_winner'), '득점 선수', False)}
    finish = raw.get('finish_type')
    if finish in (None, ''):
        finish = None
    elif finish not in FINISHES:
        raise ValidationError('종료 방식은 ' + ', '.join(FINISHES) + ' 중 하나여야 합니다.')
    ev['finish_type'] = finish
    for key, label, hi in (('shot_count', '타구 수', MAX_SHOTS), ('serve_attempts', '서브 시도', 2)):
        value = raw.get(key)
        if value in (None, ''):
            value = None
        elif type(value) is not int or not 0 <= value <= hi:
            raise ValidationError(f'{label}는 0~{hi} 사이의 정수여야 합니다.')
        ev[key] = value
    shots = raw.get('shots', [])
    if not isinstance(shots, list) or len(shots) > MAX_SHOTS:
        raise ValidationError(f'샷 순서는 최대 {MAX_SHOTS}개 항목의 목록이어야 합니다.')
    clean = []
    for i, item in enumerate(shots, 1):
        only_keys(item, {'player_position', 'shot'})
        player = _position(item.get('player_position'), f'{i}번째 타구 선수', False)
        shot = re.sub(r' +', ' ', clean_text(item.get('shot'), f'{i}번째 타구 종류', MAX_SHOT_TEXT, multiline=False))
        if shot and not _SHOT_TEXT.fullmatch(shot):
            raise ValidationError(f'{i}번째 타구 종류에 허용되지 않는 문자가 있습니다.')
        clean.append({'player_position': player, 'shot': shot or None})
    ev['shots'] = clean
    return ev


def build_record(ev):
    """정리된 입력 → 기존 데이터셋과 같은 형식의 이벤트 레코드와 모순 목록. 저장하지 않는다."""
    problems = []
    server, winner, finish = ev['server_position'], ev['point_winner'], ev['finish_type']
    for value, message in ((server, '서브 선수를'), (winner, '득점 선수를'), (finish, '종료 방식을')):
        if value is None:
            problems.append(f'{message} 선택해 주세요.')
    record = {'server_position': server, 'receiver_position': opposite(server), 'point_winner': winner,
              'finish_type': finish, 'shot_count': None, 'serve_attempts': None, 'rally_shot_count': None,
              'shot_sequence': []}
    if finish == '더블폴트':
        # 기존 M04_P03과 같은 형식: 서브 시도 2회(폴트), 정상 랠리 타구 0, shot_count 없음
        if ev['shot_count'] not in (None, 0):
            problems.append('더블폴트는 랠리 타구가 없으므로 타구 수를 0으로 입력해야 합니다.')
        if ev['serve_attempts'] not in (None, 2):
            problems.append('더블폴트의 서브 시도는 2회여야 합니다.')
        record.update(serve_attempts=2, rally_shot_count=0,
                      shot_sequence=[{'attempt': a, 'player_position': server, 'shot': '서브', 'result': '폴트'} for a in (1, 2)])
        if server:   # 서브 선수=득점 선수 모순 등은 기존 validate_events 규칙 사용
            problems += [p for p in validate_events(record)['errors'] if p not in problems]
    elif finish in SERVE_FINISHES:
        attempts = ev['serve_attempts']
        if attempts not in (1, 2):
            problems.append(f'{finish}가 첫 서브(1)인지 두 번째 서브(2)인지 선택해야 합니다.')
            attempts = 1
        if ev['shot_count'] != 1:
            problems.append(f'{finish}는 서브 한 번으로 끝나므로 타구 수를 1로 입력해야 합니다.')
        seq = [{'attempt': a, 'player_position': server, 'shot': '서브', 'result': '폴트'} for a in range(1, attempts)]
        seq.append({'attempt': attempts, 'player_position': server, 'shot': '서브', 'result': finish})
        record.update(shot_count=1, serve_attempts=attempts, rally_shot_count=0, shot_sequence=seq)
        if server and winner and server != winner:
            problems.append(f'{finish}는 서브한 선수가 득점해야 합니다.')
    else:
        shots = ev['shots']
        record['shot_sequence'] = [{'order': i, 'player_position': s['player_position'], 'shot': s['shot'],
                                    'source_text': f"{s['shot']}({s['player_position']})"}
                                   for i, s in enumerate(shots, 1)]
        record['shot_count'] = ev['shot_count']
        incomplete = bool(problems)
        for i, s in enumerate(shots, 1):
            if not s['player_position'] or not s['shot']:
                problems.append(f'{i}번째 타구의 선수와 타구 종류를 모두 입력해야 합니다.')
                incomplete = True
        if finish in RALLY_FINISHES:
            if len(shots) < 2:
                problems.append('랠리 포인트는 서브와 리턴을 포함해 2구 이상이어야 합니다. 서브만으로 끝났다면 서브 에이스·서비스 위너·더블폴트를 고르세요.')
            elif ev['shot_count'] is None:
                problems.append('타구 수를 입력해야 합니다.')
            elif not incomplete:
                # 기존 이벤트 수정 기능과 같은 모순 규칙(서브 선수=첫 타구, 번갈아 타구, 위너 표시, 위너/실수 주체, 타구 수 등)
                problems += event_problems(record)
    return record, list(dict.fromkeys(problems))


def draft_template(record):
    """이벤트 기반 해설 초안(사람이 고쳐 쓰는 출발점). 사실은 입력 이벤트만 사용한다."""
    finish, server = record['finish_type'], record['server_position']
    if finish in SERVE_FINISHES:
        receiver = opposite(server)
        lead = f'{server} 선수가 첫 서브 폴트 뒤 두 번째 서브' if record['serve_attempts'] == 2 else f'{server} 선수가 서브'
        if finish == '서브 에이스':
            return f'{lead}를 에이스로 연결하며 득점합니다.'
        return f'{lead}로 {receiver} 선수의 리턴 실수를 이끌어내며 서비스 위너로 득점합니다.'
    template = generate_template({**record, 'commentary_reviewed': False, 'evaluation_eligible': False})
    return None if template['status'] == 'blocked' else template['text']


def error_position(record):
    finish = record.get('finish_type')
    if finish == '더블폴트':
        return record.get('server_position')
    if finish in ('아웃', '네트 실수') and record.get('shot_sequence'):
        return record['shot_sequence'][-1].get('player_position')
    return None


# ---------------------------------------------------------------- store
class AdditionalStore:
    def __init__(self, video_dir: Path, state_dir: Path, export_root: Path, review_store=None, verify_hashes=True):
        self.video_dir = Path(video_dir).resolve()
        self.state_dir = Path(state_dir).resolve()
        self.export_root = Path(export_root).resolve()
        self.review_store = review_store   # 기존 18개(읽기만). 합본 내보내기에 사용
        self.lock = threading.RLock()
        registry, report = build_registry(self.video_dir)
        self.report_path = report
        if verify_hashes:
            for r in registry:
                if sha256_path(Path(r['video_path'])) != r['sha256']:
                    raise SystemExit(f"{r['source_filename']}: SHA-256이 업로드 검증값과 다릅니다. 원본을 확인하세요.")
        self.clips = {r['clip_id']: r for r in registry}
        self._check_registry_file(registry)
        self.items = self._load()

    # ----- persistence
    def _registry_path(self):
        return self.state_dir / 'registry.json'

    def _annotations_path(self):
        return self.state_dir / 'annotations.json'

    def _check_registry_file(self, registry):
        """clip_id 배정은 처음 한 번 저장하고, 이후에는 같은지 확인만 한다(번호가 바뀌는 일 방지)."""
        path = self._registry_path()
        keys = ('clip_id', 'source_filename', 'size', 'sha256', 'filename_finish_candidate')
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if [{k: r[k] for k in keys} for r in saved['clips']] != [{k: r[k] for k in keys} for r in registry]:
                raise SystemExit(f'{path}: 저장된 clip_id 배정과 현재 영상 목록이 다릅니다. 영상 폴더를 확인하세요.')
            return
        doc = {'schema': SCHEMA, 'batch': BATCH, 'video_dir': str(self.video_dir), 'created_at': now_iso(),
               'upload_verification': str(self.report_path), 'count': len(registry),
               'note': '파일명의 종료 유형은 후보일 뿐이며 사람이 영상을 확인하기 전까지 미확정입니다.',
               'clips': registry}
        atomic_write_bytes(path, json.dumps(doc, ensure_ascii=False, indent=2).encode('utf-8'))

    def _load(self):
        path = self._annotations_path()
        if not path.exists():
            return {}
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise SystemExit(f'{path} 를 읽을 수 없습니다({error}). 파일을 지우지 말고 백업과 비교해 확인하세요.')
        if not isinstance(doc, dict) or doc.get('schema') != SCHEMA or not isinstance(doc.get('items'), dict):
            raise SystemExit(f'{path} 형식이 올바르지 않습니다.')
        unknown = set(doc['items']) - set(self.clips)
        if unknown:
            raise SystemExit(f'{path} 에 등록되지 않은 clip_id가 있습니다: {sorted(unknown)}')
        for cid, item in doc['items'].items():
            if item.get('video_sha256') != self.clips[cid]['sha256']:
                raise SystemExit(f'{path}: {cid} 기록이 다른 영상 파일에 대한 것입니다.')
            if item['status'] == 'completed':   # 저장된 완료 기록도 다시 검증
                _, problems = build_record(parse_events(item['events']))
                if problems:
                    raise SystemExit(f'{path}: {cid} 검수 완료 기록이 검증을 통과하지 못합니다: {problems}')
        return doc['items']

    def _save(self):
        doc = {'schema': SCHEMA, 'batch': BATCH, 'updated_at': now_iso(), 'items': self.items}
        atomic_write_bytes(self._annotations_path(), json.dumps(doc, ensure_ascii=False, indent=2).encode('utf-8'))

    def _log(self, action, cid, **fields):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self.state_dir / 'history.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps({'at': now_iso(), 'action': action, 'clip_id': cid, **fields}, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def require(self, cid):
        if not isinstance(cid, str) or cid not in self.clips:
            raise KeyError(cid)

    def video_path(self, cid):
        self.require(cid)
        return Path(self.clips[cid]['video_path'])

    # ----- views
    def _empty_events(self):
        return {'server_position': None, 'point_winner': None, 'finish_type': None, 'shot_count': None,
                'serve_attempts': None, 'shots': []}

    def status(self, cid):
        return (self.items.get(cid) or {}).get('status', 'not_started')

    def blockers(self, cid, item, problems):
        out = []
        if problems:
            out.append('이벤트 입력 확인 필요: ' + ' '.join(problems))
        if not item.get('commentary'):
            out.append('한국어 중계 해설을 입력해야 합니다.')
        if not item.get('reviewer'):
            out.append('검수자 이름을 입력해야 합니다.')
        if not all((item.get('checklist') or {}).get(k) for k in CHECK_KEYS):
            out.append('영상 대조 체크리스트 5개 항목을 모두 확인해야 합니다.')
        finish = (item.get('events') or {}).get('finish_type')
        candidate = self.clips[cid]['filename_finish_candidate']
        if finish and finish != candidate and not item.get('comment'):
            out.append(f'파일명 후보({candidate})와 다른 종료 방식({finish})입니다. 검수 의견에 확인 근거를 적어 주세요.')
        return out

    def detail(self, cid):
        self.require(cid)
        with self.lock:
            meta = self.clips[cid]
            item = deepcopy(self.items.get(cid) or {})
            events = item.get('events') or self._empty_events()
            record, problems = build_record(parse_events(events))
            state = item.get('status', 'not_started')
            finish = events.get('finish_type')
            return {'clip_id': cid, 'batch': BATCH, 'source_filename': meta['source_filename'],
                    'video_url': '/video/' + cid, 'original_video_url': '/original/' + cid,
                    'video_sha256': meta['sha256'], 'video_bytes': meta['size'], 'playback_format': 'original MP4 (H.264/AAC)',
                    'filename_finish_candidate': meta['filename_finish_candidate'],
                    'candidate_is_unconfirmed': True,
                    'candidate_matches_input': None if finish is None else finish == meta['filename_finish_candidate'],
                    'state': state, 'state_label': STATE_LABELS[state], 'confirmed': state == 'completed',
                    'revision': item.get('revision', 0), 'events': events, 'record': record,
                    'error_position': error_position(record) if not problems else None,
                    'problems': problems, 'events_valid': not problems,
                    'template_draft': None if problems else draft_template(record),
                    'commentary': item.get('commentary', ''), 'reviewer': item.get('reviewer', ''),
                    'comment': item.get('comment', ''),
                    'checklist': {k: bool((item.get('checklist') or {}).get(k)) for k in CHECK_KEYS},
                    'check_items': [{'key': k, 'label': v} for k, v in CHECK_ITEMS],
                    'updated_at': item.get('updated_at'), 'completed_at': item.get('completed_at'),
                    'blockers': [] if state == 'completed' else self.blockers(cid, {**item, 'events': events}, problems),
                    'finishes': list(FINISHES), 'limits': {'commentary': MAX_COMMENTARY, 'reviewer': MAX_REVIEWER,
                                                           'comment': MAX_COMMENT, 'shots': MAX_SHOTS, 'shot_text': MAX_SHOT_TEXT}}

    def list_clips(self):
        with self.lock:
            rows = []
            for cid, meta in self.clips.items():
                item = self.items.get(cid) or {}
                ev = item.get('events') or {}
                state = item.get('status', 'not_started')
                rows.append({'clip_id': cid, 'source_filename': meta['source_filename'],
                             'filename_finish_candidate': meta['filename_finish_candidate'],
                             'state': state, 'state_label': STATE_LABELS[state], 'confirmed': state == 'completed',
                             'finish_type': ev.get('finish_type'), 'point_winner': ev.get('point_winner'),
                             'reviewer': item.get('reviewer') or None})
            return rows

    def progress(self):
        with self.lock:
            states = [self.status(c) for c in self.clips]
            return {'batch': BATCH, 'total': len(states), 'completed': states.count('completed'),
                    'in_progress': states.count('in_progress'), 'not_started': states.count('not_started'),
                    'by_candidate': {c: sum(m['filename_finish_candidate'] == c for m in self.clips.values())
                                     for c in dict.fromkeys(CANDIDATES.values())}}

    # ----- mutations
    def preview(self, cid, body):
        self.require(cid)
        only_keys(body, {'events'})
        events = parse_events(body.get('events'))
        record, problems = build_record(events)
        return {'clip_id': cid, 'events': events, 'record': record, 'problems': problems, 'valid': not problems,
                'error_position': error_position(record) if not problems else None,
                'template_draft': None if problems else draft_template(record)}

    def save(self, cid, body):
        self.require(cid)
        only_keys(body, SAVE_KEYS)
        action = body.get('action')
        if action not in ('save', 'complete', 'reopen'):
            raise ValidationError('action은 save, complete, reopen 중 하나여야 합니다.')
        if type(body.get('base_revision')) is not int:
            raise ValidationError('base_revision(정수)이 필요합니다.')
        with self.lock:
            current = self.items.get(cid) or {'status': 'not_started', 'revision': 0}
            if body['base_revision'] != current.get('revision', 0):
                raise ConflictError('다른 창에서 먼저 저장되었습니다. 새로고침한 뒤 다시 확인하세요.')
            item = deepcopy(current)
            if action == 'reopen':
                only_keys(body, {'action', 'base_revision'})
                if item['status'] != 'completed':
                    raise ConflictError('검수 완료 상태가 아닙니다.')
                item.update(status='in_progress', reopened_at=now_iso())
                item.pop('completed_at', None)
            else:
                if item['status'] == 'completed':
                    raise ConflictError('이미 검수 완료된 영상입니다. 수정하려면 먼저 검수 완료를 취소하세요.')
                events = parse_events(body.get('events', self._empty_events()))
                commentary = clean_text(body.get('commentary'), '해설', MAX_COMMENTARY)
                reviewer = clean_text(body.get('reviewer'), '검수자 이름', MAX_REVIEWER, multiline=False)
                comment = clean_text(body.get('comment'), '검수 의견', MAX_COMMENT)
                checklist = body.get('checklist', {k: False for k in CHECK_KEYS})
                if not isinstance(checklist, dict) or set(checklist) != set(CHECK_KEYS) or not all(type(v) is bool for v in checklist.values()):
                    raise ValidationError('체크리스트는 ' + ', '.join(CHECK_KEYS) + ' 5개 항목의 true/false여야 합니다.')
                record, problems = build_record(events)
                item.update(events=events, commentary=commentary, reviewer=reviewer, comment=comment,
                            checklist=checklist, status='in_progress', updated_at=now_iso(),
                            video_sha256=self.clips[cid]['sha256'])
                if action == 'complete':
                    blockers = self.blockers(cid, item, problems)
                    if blockers:
                        raise ConflictError('검수 완료할 수 없습니다: ' + ' '.join(blockers))
                    if events['finish_type'] not in RALLY_FINISHES:   # 서브로 끝난 포인트는 랠리 타구 입력을 남기지 않는다
                        item['events'] = {**events, 'shots': []}
                    template = draft_template(record)
                    item.update(status='completed', completed_at=now_iso(), completed_record=record,
                                commentary_equals_template_draft=commentary == template)
            item['revision'] = current.get('revision', 0) + 1
            previous = self.items.get(cid)
            self.items[cid] = item
            try:
                self._save()
            except BaseException:
                if previous is None:
                    self.items.pop(cid, None)
                else:
                    self.items[cid] = previous
                raise
            self._log({'save': 'saved', 'complete': 'completed', 'reopen': 'reopened'}[action], cid,
                      revision=item['revision'], reviewer=item.get('reviewer') or None,
                      finish_type=(item.get('events') or {}).get('finish_type'))
            return self.detail(cid)

    # ----- export (기존 18개 + 추가 영상)
    def additional_rows(self):
        rows = []
        for cid, meta in self.clips.items():
            item = self.items.get(cid) or {}
            state = item.get('status', 'not_started')
            done = state == 'completed'
            record, problems = build_record(parse_events(item.get('events') or self._empty_events()))
            row = {'clip_id': cid, 'video_path': meta['video_path'], **record,
                   'error_position': error_position(record) if not problems else None,
                   'session_id': None,
                   'commentary': item.get('commentary') or None,
                   'commentary_reviewed': done, 'evaluation_eligible': done,
                   'dataset_status': 'human_reviewed' if done else ('unreviewed_in_progress' if state == 'in_progress' else 'unreviewed_not_started'),
                   'data_source': 'additional_28',
                   'review': {'state': state, 'reviewer': item.get('reviewer') or None, 'comment': item.get('comment') or None,
                              'checklist': {k: bool((item.get('checklist') or {}).get(k)) for k in CHECK_KEYS},
                              'completed_at': item.get('completed_at'), 'revision': item.get('revision', 0),
                              'event_problems': problems},
                   'provenance': {'batch': BATCH, 'source_filename': meta['source_filename'], 'video_sha256': meta['sha256'],
                                  'filename_finish_candidate': meta['filename_finish_candidate'],
                                  'filename_candidate_is_label': False,
                                  'finish_matches_filename_candidate': None if not record['finish_type'] else record['finish_type'] == meta['filename_finish_candidate'],
                                  'events': 'human_entered_semiauto_ui' if done else 'unconfirmed_draft_input',
                                  'commentary': 'human_written_semiauto_ui' if done else 'unconfirmed_draft_input',
                                  'commentary_equals_template_draft': item.get('commentary_equals_template_draft'),
                                  'session_note': '경기(세션) 정보가 없어 session_id=null. 세션 단위 학습 분할 전에 확인 필요.'}}
            rows.append(row)
        return rows

    def base_rows(self):
        if self.review_store is None:
            raise ConflictError('기존 18개 데이터 저장소가 연결되지 않아 합본을 만들 수 없습니다.')
        with self.review_store.lock:
            rows = self.review_store.export_records()
        for r in rows:
            r['data_source'] = 'original_18'
        return rows

    def export_request(self, body):
        only_keys(body, set())
        return self.export_combined()

    def export_combined(self):
        from xlsx_utils import create_workbook
        with self.lock:
            base = self.base_rows()
            added = self.additional_rows()
            snapshot = deepcopy(self.items)
            base_progress = self.review_store.progress()
        everyone = base + added
        eligible = [r for r in everyone if r['commentary_reviewed'] is True and r['evaluation_eligible'] is True
                    and not r.get('final_commentary_is_draft', False)]
        eligible_ids = {id(r) for r in eligible}
        excluded = [r for r in everyone if id(r) not in eligible_ids]
        main = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in eligible).encode('utf-8')
        rest = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in excluded).encode('utf-8')
        digest = hashlib.sha256(main).hexdigest()
        stamp = datetime.now(KST).strftime('%Y%m%d-%H%M%S')
        name, n = f'gold-combined-{stamp}-{digest[:8]}', 1
        while (self.export_root / name).exists():
            n += 1
            name = f'gold-combined-{stamp}-{digest[:8]}-{n}'
        final_dir = self.export_root / name
        self.export_root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix='.export-combined-', dir=self.export_root))
        table = combined_table(everyone, eligible_ids)
        counts = {'total_records': len(everyone), 'original_18': len(base), 'additional': len(added),
                  'eligible_for_training_evaluation': len(eligible),
                  'eligible_original_18': sum(r['data_source'] == 'original_18' for r in eligible),
                  'eligible_additional': sum(r['data_source'] == 'additional_28' for r in eligible),
                  'excluded_unreviewed': len(excluded),
                  'additional_by_state': {s: sum(r['review']['state'] == s for r in added) for s in STATE_LABELS},
                  'eligible_by_finish_type': {f: sum(r['finish_type'] == f for r in eligible) for f in FINISHES}}
        try:
            (tmp / COMBINED_FILES[0]).write_bytes(main)
            (tmp / COMBINED_FILES[1]).write_bytes(rest)
            buffer = io.StringIO()
            csv.writer(buffer, lineterminator='\r\n').writerows(table)
            (tmp / COMBINED_FILES[3]).write_bytes(buffer.getvalue().encode('utf-8-sig'))
            create_workbook(tmp / COMBINED_FILES[2], combined_sheets(everyone, table, counts))
            manifest = {'created_at': now_iso(), 'export_name': name, 'counts': counts,
                        'inclusion_rule': 'commentary_reviewed=true AND evaluation_eligible=true AND (기존 18개) final_commentary_is_draft=false 인 행만 학습·평가 JSONL에 포함',
                        'original_18': {'source_dataset': str(self.review_store.repo.dataset),
                                        'source_dataset_sha256': self.review_store.repo.dataset_sha256,
                                        'state_dir': str(self.review_store.state_dir), 'progress': base_progress},
                        'additional': {'batch': BATCH, 'video_dir': str(self.video_dir), 'state_dir': str(self.state_dir),
                                       'upload_verification': str(self.report_path),
                                       'videos': {c: {'file': m['source_filename'], 'sha256': m['sha256']} for c, m in self.clips.items()},
                                       'annotations_snapshot': snapshot},
                        'files': {f: hashlib.sha256((tmp / f).read_bytes()).hexdigest() for f in COMBINED_FILES[:4]},
                        'notes': ['원본 JSONL·원본 MP4·기존 내보내기 폴더는 변경하지 않았습니다.',
                                  f'{COMBINED_FILES[0]} 에는 사람 검수가 완료된 행만 있습니다. 미검수 행은 {COMBINED_FILES[1]} 에 따로 있으며 학습·평가에 쓰지 않습니다.',
                                  '추가 영상의 파일명 종료 유형은 후보일 뿐 라벨로 쓰지 않았습니다(provenance.filename_finish_candidate).',
                                  '추가 영상은 경기(세션) 정보가 없어 session_id=null입니다. 세션 단위 교차검증에 넣기 전에 확인이 필요합니다.',
                                  "새 종료 방식 '서브 에이스'·'서비스 위너'는 shot_count=1, rally_shot_count=0, shot_sequence에 서브 시도(attempt)만 기록합니다."]}
            (tmp / COMBINED_FILES[4]).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            for f in COMBINED_FILES:
                os.chmod(tmp / f, 0o440)
            os.chmod(tmp, 0o750)
            if final_dir.exists():
                raise ConflictError('같은 이름의 내보내기 폴더가 생겼습니다. 다시 시도하세요.')
            os.rename(tmp, final_dir)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        with self.lock:
            self._log('exported_combined', None, export_dir=str(final_dir), counts=counts)
        return {'export_name': name, 'export_dir': str(final_dir), 'counts': counts,
                'files': {f: f'/api/exports/{name}/{f}' for f in COMBINED_FILES}}

    def export_file(self, name, filename):
        if not COMBINED_DIR_RE.fullmatch(name) or filename not in COMBINED_FILES:
            raise KeyError(filename)
        path = (self.export_root / name / filename).resolve()
        if path.parent.parent != self.export_root or not path.is_file():
            raise KeyError(filename)
        return path


# ---------------------------------------------------------------- export tables
def shots_brief(seq):
    out = []
    for i, s in enumerate(seq, 1):
        label = f"{s['attempt']}차 서브" if s.get('attempt') else f"{s.get('order', i)}구"
        out.append(f"{label} {s.get('player_position') or '미상'} {s.get('shot') or '미상'}" + (f" · {s['result']}" if s.get('result') else ''))
    return ' / '.join(out)


def combined_table(rows, eligible_ids):
    header = ['clip_id', '출처', '학습·평가 포함', '데이터 상태', '검수자', '검수 완료 시각', '검수 의견', '원본 파일',
              '파일명 후보(미확정)', '서브 선수', '득점 선수', '종료 방식', '실수 선수', '타구 수', '서브 시도',
              '타구 순서', '해설(commentary)', '세션']
    table = [header]
    for r in rows:
        rv = r.get('review') or {}
        prov = r.get('provenance') or {}
        commentary = r.get('commentary') or ''
        table.append([r['clip_id'], '기존 18개' if r['data_source'] == 'original_18' else '추가 영상',
                      'O' if id(r) in eligible_ids else 'X (미검수 제외)', r.get('dataset_status') or '',
                      rv.get('reviewer') or '', rv.get('completed_at') or '', rv.get('comment') or '',
                      prov.get('source_filename') or Path(r.get('video_path') or '').name,
                      prov.get('filename_finish_candidate') or '',
                      r.get('server_position') or '', r.get('point_winner') or '', r.get('finish_type') or '',
                      error_position(r) or '',
                      r.get('shot_count') if r.get('shot_count') is not None else '',
                      r.get('serve_attempts') if r.get('serve_attempts') is not None else '',
                      shots_brief(r.get('shot_sequence') or []), commentary, r.get('session_id') or ''])
    return table


def combined_sheets(rows, table, counts):
    shots = [['clip_id', '출처', '순서', '서브 시도', '선수', '타구', '결과']]
    for r in rows:
        for i, s in enumerate(r.get('shot_sequence') or [], 1):
            shots.append([r['clip_id'], '기존 18개' if r['data_source'] == 'original_18' else '추가 영상',
                          s.get('order') or '', s.get('attempt') or '', s.get('player_position') or '',
                          s.get('shot') or '', s.get('result') or ''])
    info = [['항목', '값'], ['전체 행', counts['total_records']], ['기존 18개', counts['original_18']],
            ['추가 영상', counts['additional']], ['학습·평가 포함(검수 완료)', counts['eligible_for_training_evaluation']],
            ['  └ 기존 18개 중', counts['eligible_original_18']], ['  └ 추가 영상 중', counts['eligible_additional']],
            ['미검수 제외', counts['excluded_unreviewed']]]
    info += [[f'추가 영상 상태: {STATE_LABELS[s]}', n] for s, n in counts['additional_by_state'].items()]
    info += [[f'포함 행 종료 방식: {f}', n] for f, n in counts['eligible_by_finish_type'].items()]
    info += [['안내', '"학습·평가 포함"이 X인 행은 사람 검수가 끝나지 않아 학습·평가 JSONL에서 제외되었습니다.'],
             ['안내', '파일명 후보는 라벨이 아닙니다. 종료 방식은 사람이 영상을 보고 입력한 값입니다.']]
    widths = [10, 10, 14, 22, 10, 22, 30, 18, 12, 9, 9, 10, 9, 7, 7, 60, 60, 18]
    return [{'name': '전체목록', 'rows': table, 'widths': widths, 'freeze_cols': 1},
            {'name': '타구순서', 'rows': shots, 'widths': [10, 10, 6, 8, 8, 24, 10], 'row_height': 18},
            {'name': '요약', 'rows': info, 'widths': [30, 90], 'row_height': 24, 'filter': False}]
