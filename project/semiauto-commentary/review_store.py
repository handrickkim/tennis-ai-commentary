"""Overlay storage for user commentary edits, human review of draft points and event-mismatch reports.

The source JSONL is never written. Everything a user saves goes to separate JSON files in a state
directory (default: semiauto-commentary/review_data/), each replaced atomically
(temp file in the same directory -> fsync -> os.replace -> fsync dir). Exports create a NEW dataset
folder and never overwrite an existing one.
"""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from pathlib import Path
import csv, hashlib, io, json, os, re, secrets, shutil, tempfile, threading
from domain import generate_template, validate_events, POSITIONS, FINISH_TYPES

KST = timezone(timedelta(hours=9))
SCHEMA = 'tennis-semiauto-review/1'
MAX_COMMENTARY = 1000
MAX_REVIEWER = 40
MAX_COMMENT = 2000
MAX_ISSUE_TEXT = 1000
MAX_ISSUES_PER_CLIP = 50
CHECK_ITEMS = (
    ('server', '서브 선수 정확성'),
    ('shots', '샷 종류 및 순서 정확성'),
    ('winner', '득점 선수 정확성'),
    ('finish', '종료 방식 정확성'),
    ('commentary', '해설 문장 정확성'),
)
CHECK_KEYS = tuple(k for k, _ in CHECK_ITEMS)
ISSUE_FIELDS = {
    'server_position': '서브 선수', 'shot_sequence': '샷 종류·순서', 'shot_count': '타구 수',
    'point_winner': '득점 선수', 'finish_type': '종료 방식', 'other': '기타',
}
COPY_PREFIXES = ('[미검수 초안]', '[이벤트 확인 필요]', '[확인 필요]')
FILES = {'edits': 'commentary_edits.json', 'reviews': 'review_status.json', 'issues': 'event_issues.json',
         'overrides': 'event_overrides.json'}
# 사람이 승인한 이벤트 수정(오버라이드)이 바꿀 수 있는 필드. 원본 JSONL은 그대로 둔다.
EVENT_FIELDS = ('server_position', 'receiver_position', 'point_winner', 'finish_type', 'shot_count', 'shot_sequence')
EVENT_LABELS = {'server_position': '서브 선수', 'receiver_position': '리시브 선수', 'point_winner': '득점 선수',
                'finish_type': '종료 방식', 'shot_count': '타구 수', 'shot_sequence': '샷 순서'}
MAX_SHOTS = 60
MAX_SHOT_TEXT = 40
_SHOT_TEXT = re.compile(r'[0-9A-Za-z가-힣 ·\-/()]+')
EXPORT_FILES = ('tennis_commentary_reviewed.jsonl', 'review_export.xlsx', 'review_export.csv', 'manifest.json')
EXPORT_DIR_RE = re.compile(r'gold-reviewed-\d{8}-\d{6}-[0-9a-f]{8}(-\d{1,3})?')
_CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f\x7f]')


class ValidationError(ValueError):
    """400: the request body is malformed or a value is out of range."""


class ConflictError(ValueError):
    """409: the request is valid but not allowed in the current state."""


def now_iso():
    return datetime.now(KST).isoformat(timespec='seconds')


def clean_text(value, name, max_len, required=False, multiline=True):
    if value is None:
        value = ''
    if not isinstance(value, str):
        raise ValidationError(f'{name}은(는) 문자열이어야 합니다.')
    value = value.replace('\r\n', '\n').replace('\r', '\n')
    if not multiline:
        value = value.replace('\n', ' ')
    value = value.replace('\t', ' ').strip()
    if _CONTROL.search(value):
        raise ValidationError(f'{name}에 허용되지 않는 제어 문자가 있습니다.')
    if required and not value:
        raise ValidationError(f'{name}을(를) 입력해 주세요. 공백만 입력할 수 없습니다.')
    if len(value) > max_len:
        raise ValidationError(f'{name}이(가) 너무 깁니다. 최대 {max_len}자, 현재 {len(value)}자입니다.')
    return value


def only_keys(body, allowed):
    if not isinstance(body, dict):
        raise ValidationError('요청 본문은 JSON 객체여야 합니다.')
    extra = set(body) - set(allowed)
    if extra:
        raise ValidationError('허용되지 않는 항목: ' + ', '.join(sorted(map(str, extra))))
    return body


def atomic_write_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o660)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    dir_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


class ReviewStore:
    def __init__(self, repo, state_dir: Path, export_root: Path):
        self.repo = repo
        self.state_dir = Path(state_dir).resolve()
        self.export_root = Path(export_root).resolve()
        self.lock = threading.RLock()
        self.data = {kind: self._load(kind) for kind in FILES}
        self._template_cache = {}
        for cid in self.data['overrides']:  # 저장된 오버라이드도 시작할 때 다시 검증한다
            problems = event_problems(self.effective_record(cid))
            if problems:
                raise SystemExit(f'{self._path("overrides")} 의 {cid} 이벤트 수정이 검증을 통과하지 못합니다: {problems}')

    # ---------- persistence ----------
    def _path(self, kind):
        return self.state_dir / FILES[kind]

    def _load(self, kind):
        path = self._path(kind)
        if not path.exists():
            return {}
        try:
            doc = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise SystemExit(f'{path} 를 읽을 수 없습니다({error}). 파일을 지우지 말고 백업과 비교해 확인하세요.')
        if not isinstance(doc, dict) or doc.get('schema') != SCHEMA or not isinstance(doc.get('items'), dict):
            raise SystemExit(f'{path} 형식이 올바르지 않습니다.')
        if doc.get('dataset_sha256') != self.repo.dataset_sha256:
            raise SystemExit(f'{path} 는 다른 원본 데이터셋(sha256={doc.get("dataset_sha256")})에 대한 기록입니다.')
        unknown = set(doc['items']) - set(self.repo.records)
        if unknown:
            raise SystemExit(f'{path} 에 등록되지 않은 clip_id가 있습니다: {sorted(unknown)}')
        return doc['items']

    def _save(self, kind):
        doc = {'schema': SCHEMA, 'kind': kind, 'dataset': str(self.repo.dataset),
               'dataset_sha256': self.repo.dataset_sha256, 'updated_at': now_iso(),
               'items': self.data[kind]}
        atomic_write_bytes(self._path(kind), json.dumps(doc, ensure_ascii=False, indent=2).encode('utf-8'))

    def _log(self, action, cid, **fields):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps({'at': now_iso(), 'action': action, 'clip_id': cid, **fields}, ensure_ascii=False)
        with open(self.state_dir / 'history.jsonl', 'a', encoding='utf-8') as f:
            f.write(line + '\n')
            f.flush()
            os.fsync(f.fileno())

    def _require_clip(self, cid):
        if not isinstance(cid, str) or cid not in self.repo.records:
            raise KeyError(cid)

    # ---------- effective events (original + approved override) ----------
    def event_revision(self, cid):
        ov = self.data['overrides'].get(cid)
        return ov['revision'] if ov else 0

    def effective_record(self, cid):
        record = deepcopy(self.repo.records[cid])
        ov = self.data['overrides'].get(cid)
        if ov:
            record.update(deepcopy(ov['fields']))
        return record

    def template(self, cid):
        key = (cid, self.event_revision(cid))
        if key not in self._template_cache:
            if not self.data['overrides'].get(cid, {}).get('fields'):
                self._template_cache[key] = self.repo.templates[cid]
            else:
                self._template_cache[key] = generate_template(self.effective_record(cid))
        return self._template_cache[key]

    def override_view(self, cid):
        ov = self.data['overrides'].get(cid)
        if not ov:
            return None
        original = self.repo.records[cid]
        return {'revision': ov['revision'], 'fields_changed': sorted(ov['fields']),
                'changes_vs_original': event_changes(original, self.effective_record(cid)),
                'history': deepcopy(ov['history'])}

    # ---------- derived views ----------
    def current_commentary(self, cid):
        edit = self.data['edits'].get(cid)
        template = self.template(cid)
        if edit:
            stale = edit.get('event_revision', 0) != self.event_revision(cid)
            return {'text': edit['text'], 'source': 'user_edit', 'saved_at': edit['saved_at'],
                    'template_changed_since_edit': edit.get('template_text_at_save') != template['text'],
                    'needs_reconfirm': stale,
                    'conflict_terms': self.conflict_terms(cid, edit['text'], edit.get('event_revision', 0)) if stale else []}
        return {'text': template['text'], 'source': 'rule_template', 'saved_at': None,
                'template_changed_since_edit': False, 'needs_reconfirm': False, 'conflict_terms': []}

    def conflict_terms(self, cid, text, since_revision, extra_changes=()):
        """사용자 수정 해설에 남아 있는, 이벤트 수정으로 사라진 표현(예: 앵글샷)을 찾는다."""
        changes = list(extra_changes)
        for entry in self.data['overrides'].get(cid, {}).get('history', []):
            if entry['revision'] > since_revision:
                changes.extend(entry['changes'])
        return removed_terms_in(text, changes)

    def open_issues(self, cid):
        return [i for i in self.data['issues'].get(cid, []) if i['status'] == 'open']

    def review_view(self, cid):
        record = self.repo.records[cid]
        current = self.current_commentary(cid)
        issues = self.open_issues(cid)
        if record['commentary_reviewed']:
            return {'state': 'original_reviewed', 'effective_reviewed': True, 'reviewable': False,
                    'label': '검수 완료 데이터', 'source': 'original_dataset',
                    'checklist': {k: None for k in CHECK_KEYS}, 'reviewer': '', 'comment': '',
                    'completed_at': None, 'reviewed_commentary': None,
                    'commentary_changed_after_review': False, 'can_complete': False,
                    'blockers': [], 'open_issue_count': len(issues)}
        saved = self.data['reviews'].get(cid) or {}
        state = saved.get('status', 'not_started')
        checklist = {k: bool(saved.get('checklist', {}).get(k)) for k in CHECK_KEYS}
        blockers = []
        if not all(checklist.values()):
            blockers.append('체크리스트 5개 항목을 모두 확인해야 합니다.')
        if not saved.get('reviewer'):
            blockers.append('검수자 이름을 입력해야 합니다.')
        if issues:
            blockers.append(f'미해결 경기 정보 불일치 {len(issues)}건이 있습니다.')
        if self.template(cid)['validation']['errors']:
            blockers.append('입력 이벤트 검증 오류가 있습니다.')
        if current['needs_reconfirm']:
            blockers.append('이벤트가 수정되었습니다. 사용자 수정 해설을 다시 확인하고 저장(또는 템플릿으로 되돌리기)해야 합니다.')
        completed = state == 'completed'
        return {'state': state, 'effective_reviewed': completed, 'reviewable': True,
                'label': '앱 검수 완료' if completed else ('미검수 · 검수 중' if state == 'in_progress' else '미검수 · 초안'),
                'source': 'semiauto_review_ui' if completed else 'draft',
                'checklist': checklist, 'reviewer': saved.get('reviewer', ''), 'comment': saved.get('comment', ''),
                'completed_at': saved.get('completed_at'), 'reviewed_commentary': saved.get('reviewed_commentary'),
                'commentary_changed_after_review': completed and saved.get('reviewed_commentary') != current['text'],
                'can_complete': not completed and not blockers, 'blockers': [] if completed else blockers,
                'open_issue_count': len(issues)}

    def copy_prefix(self, cid, review):
        template = self.template(cid)
        if template['status'] == 'blocked' or review['open_issue_count']:
            return '[이벤트 확인 필요] '
        if not review['effective_reviewed']:
            return '[미검수 초안] '
        if template['validation']['warnings']:
            return '[확인 필요] '
        return ''

    def overlay(self, cid):
        review = self.review_view(cid)
        current = self.current_commentary(cid)
        current['copy_prefix'] = self.copy_prefix(cid, review)
        current['copy_text'] = current['copy_prefix'] + current['text']
        return {'review': review, 'current_commentary': current,
                'issues': deepcopy(self.data['issues'].get(cid, [])),
                'original_commentary': self.repo.records[cid].get('commentary'),
                'check_items': [{'key': k, 'label': v} for k, v in CHECK_ITEMS],
                'issue_fields': ISSUE_FIELDS, 'limits': {'commentary': MAX_COMMENTARY, 'reviewer': MAX_REVIEWER,
                                                         'comment': MAX_COMMENT, 'issue_text': MAX_ISSUE_TEXT}}

    def detail(self, cid):
        with self.lock:
            d = self.repo.detail_for(cid, self.effective_record(cid), self.template(cid))
            d.update(self.overlay(cid))
            d['event_override'] = self.override_view(cid)
            d['event_revision'] = self.event_revision(cid)
            d['events_editable'] = not self.repo.records[cid]['commentary_reviewed']
            d['review_label'] = d['review']['label']
            d['effective_reviewed'] = d['review']['effective_reviewed']
            d['final_source'] = d['current_commentary']['source']
            return d

    def list_clips(self):
        with self.lock:
            rows = self.repo.list_clips()
            for row in rows:
                record = self.effective_record(row['clip_id'])
                for key in ('server_position', 'point_winner', 'finish_type', 'shot_count'):
                    row[key] = record.get(key)
                row['template_status'] = self.template(row['clip_id'])['status']
                row['event_override_revision'] = self.event_revision(row['clip_id'])
                review = self.review_view(row['clip_id'])
                row.update({'review_label': review['label'], 'review_state': review['state'],
                            'effective_reviewed': review['effective_reviewed'],
                            'has_edit': row['clip_id'] in self.data['edits'],
                            'open_issue_count': review['open_issue_count']})
            return rows

    def progress(self):
        with self.lock:
            targets = [c for c, r in self.repo.records.items() if not r['commentary_reviewed']]
            done = [c for c in targets if self.review_view(c)['effective_reviewed']]
            original = len(self.repo.records) - len(targets)
            return {'review_targets': len(targets), 'review_completed': len(done),
                    'review_remaining': len(targets) - len(done), 'original_reviewed': original,
                    'effective_reviewed': original + len(done),
                    'effective_draft': len(self.repo.records) - original - len(done),
                    'edited_commentaries': len(self.data['edits']),
                    'event_overrides': sum(bool(o['fields']) for o in self.data['overrides'].values()),
                    'open_issues': sum(len(self.open_issues(c)) for c in self.repo.records)}

    # ---------- mutations ----------
    def save_commentary(self, cid, body):
        self._require_clip(cid)
        only_keys(body, {'text'})
        text = clean_text(body.get('text'), '해설', MAX_COMMENTARY, required=True)
        for prefix in COPY_PREFIXES:  # 복사용 상태 표시는 저장하지 않고 화면에서 자동으로 붙인다
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        if not text:
            raise ValidationError('해설을 입력해 주세요. 공백만 입력할 수 없습니다.')
        with self.lock:
            template = self.template(cid)['text']
            if text == template:
                removed = self.data['edits'].pop(cid, None)
                if removed is not None:
                    self._save('edits')
                    self._log('commentary_reset', cid, reason='same_as_template')
                return self.detail(cid)
            # event_revision: 어떤 이벤트 기준으로 확인·저장한 문장인지 기록(이벤트 수정 후 재확인 판단용)
            self.data['edits'][cid] = {'text': text, 'saved_at': now_iso(), 'template_text_at_save': template,
                                       'template_version': self.repo.summary()['template_version'],
                                       'event_revision': self.event_revision(cid)}
            self._save('edits')
            self._log('commentary_saved', cid, chars=len(text))
            return self.detail(cid)

    def reset_commentary(self, cid, body):
        self._require_clip(cid)
        only_keys(body, set())
        with self.lock:
            if self.data['edits'].pop(cid, None) is not None:
                self._save('edits')
                self._log('commentary_reset', cid, reason='user')
            return self.detail(cid)

    def update_review(self, cid, body):
        self._require_clip(cid)
        only_keys(body, {'action', 'checklist', 'reviewer', 'comment', 'commentary_seen'})
        action = body.get('action')
        if action not in ('save', 'complete', 'reopen'):
            raise ValidationError('action은 save, complete, reopen 중 하나여야 합니다.')
        if self.repo.records[cid]['commentary_reviewed']:
            raise ConflictError('원본 데이터셋에서 이미 검수 완료된 포인트입니다. 검수 상태를 변경하지 않습니다.')
        with self.lock:
            saved = deepcopy(self.data['reviews'].get(cid) or {'status': 'not_started'})
            if action == 'reopen':
                if saved['status'] != 'completed':
                    raise ConflictError('검수 완료 상태가 아닙니다.')
                saved.update(status='in_progress', reopened_at=now_iso(), reopened_reason='user')
                saved.pop('completed_at', None)
                self.data['reviews'][cid] = saved
                self._save('reviews')
                self._log('review_reopened', cid)
                return self.detail(cid)
            if saved['status'] == 'completed':
                raise ConflictError('이미 검수 완료된 포인트입니다. 수정하려면 먼저 검수 완료를 취소하세요.')
            checklist = body.get('checklist')
            if not isinstance(checklist, dict) or set(checklist) != set(CHECK_KEYS) \
                    or not all(type(v) is bool for v in checklist.values()):
                raise ValidationError('체크리스트는 ' + ', '.join(CHECK_KEYS) + ' 5개 항목의 true/false여야 합니다.')
            reviewer = clean_text(body.get('reviewer'), '검수자 이름', MAX_REVIEWER, multiline=False)
            comment = clean_text(body.get('comment'), '검수 의견', MAX_COMMENT)
            saved.update(status='in_progress', checklist=checklist, reviewer=reviewer, comment=comment,
                         updated_at=now_iso(), dataset_sha256=self.repo.dataset_sha256)
            if action == 'complete':
                current = self.current_commentary(cid)
                if body.get('commentary_seen') != current['text']:
                    raise ConflictError('화면의 해설과 저장된 해설이 다릅니다. 해설을 먼저 저장하거나 되돌린 뒤 검수를 완료하세요.')
                previous = self.data['reviews'].get(cid)
                self.data['reviews'][cid] = saved  # blockers는 저장될 값 기준으로 계산
                view = self.review_view(cid)
                if view['blockers']:
                    if previous is None:
                        self.data['reviews'].pop(cid)
                    else:
                        self.data['reviews'][cid] = previous
                    raise ConflictError('검수 완료할 수 없습니다: ' + ' '.join(view['blockers']))
                saved.update(status='completed', completed_at=now_iso(), reviewed_commentary=current['text'],
                             reviewed_commentary_source=current['source'],
                             template_version=self.repo.summary()['template_version'])
            self.data['reviews'][cid] = saved
            self._save('reviews')
            self._log('review_completed' if action == 'complete' else 'review_saved', cid,
                      reviewer=reviewer, checklist=checklist)
            return self.detail(cid)

    def add_issue(self, cid, body):
        self._require_clip(cid)
        only_keys(body, {'field', 'proposed_value', 'note'})
        field = body.get('field')
        if field not in ISSUE_FIELDS:
            raise ValidationError('불일치 항목은 ' + ', '.join(ISSUE_FIELDS) + ' 중 하나여야 합니다.')
        proposed = clean_text(body.get('proposed_value'), '수정 제안', MAX_ISSUE_TEXT)
        note = clean_text(body.get('note'), '불일치 설명', MAX_ISSUE_TEXT)
        if not proposed and not note:
            raise ValidationError('수정 제안 또는 불일치 설명 중 하나는 입력해야 합니다.')
        with self.lock:
            record = self.effective_record(cid)  # 기록 시점에 화면에 보이던(현재 적용된) 값
            issues = self.data['issues'].setdefault(cid, [])
            if len(issues) >= MAX_ISSUES_PER_CLIP:
                raise ConflictError('이 포인트에 기록할 수 있는 불일치 수를 넘었습니다.')
            issue = {'id': secrets.token_hex(6), 'field': field, 'field_label': ISSUE_FIELDS[field],
                     'original_value': deepcopy(record.get(field)) if field != 'other' else None,
                     'proposed_value': proposed, 'note': note, 'status': 'open', 'created_at': now_iso(),
                     'applied_to_source': False}
            issues.append(issue)
            self._save('issues')
            self._log('issue_added', cid, issue_id=issue['id'], field=field)
            saved = self.data['reviews'].get(cid)
            if saved and saved.get('status') == 'completed':  # 미해결 불일치가 생기면 완료 상태를 유지하지 않는다
                saved.update(status='in_progress', reopened_at=now_iso(), reopened_reason='event_issue:' + issue['id'])
                saved.pop('completed_at', None)
                self._save('reviews')
                self._log('review_reopened', cid, reason='event_issue', issue_id=issue['id'])
            return self.detail(cid)

    def resolve_issue(self, cid, issue_id, body):
        self._require_clip(cid)
        only_keys(body, {'note'})
        note = clean_text(body.get('note'), '해결 메모', MAX_ISSUE_TEXT, required=True)
        with self.lock:
            for issue in self.data['issues'].get(cid, []):
                if issue['id'] == issue_id:
                    if issue['status'] != 'open':
                        raise ConflictError('이미 해결 처리된 기록입니다.')
                    issue.update(status='resolved_original_confirmed', resolved_at=now_iso(), resolution_note=note)
                    self._save('issues')
                    self._log('issue_resolved', cid, issue_id=issue_id)
                    return self.detail(cid)
        raise KeyError(issue_id)

    # ---------- approved event corrections ----------
    def _proposal(self, cid, body):
        """제안 본문을 검증해 (새 레코드, 현재 대비 변경, 모순 목록)을 만든다. 저장하지 않는다."""
        if self.repo.records[cid]['commentary_reviewed']:
            raise ConflictError('원본 데이터셋에서 검수 완료된 포인트의 이벤트는 이 화면에서 수정하지 않습니다. 별도 데이터 개정으로 처리하세요.')
        current = self.effective_record(cid)
        new = build_proposed_record(current, body)
        return new, event_changes(current, new), event_problems(new)

    def preview_events(self, cid, body):
        self._require_clip(cid)
        with self.lock:
            new, changes, problems = self._proposal(cid, body)
            current_template = self.template(cid)
            after = generate_template(new)
            edit = self.data['edits'].get(cid)
            review = self.review_view(cid)
            return {'clip_id': cid, 'base_revision': self.event_revision(cid), 'changed': bool(changes),
                    'valid': bool(changes) and not problems, 'problems': problems, 'changes': changes,
                    'changes_vs_original': event_changes(self.repo.records[cid], new),
                    'template_before': current_template['text'],
                    'template_after': None if after['validation']['errors'] else after['text'],
                    'commentary': {'has_user_edit': edit is not None, 'user_edit': edit['text'] if edit else None,
                                   'conflict_terms': self.conflict_terms(cid, edit['text'], edit.get('event_revision', 0), changes) if edit else [],
                                   'note': '저장된 사용자 수정 해설은 자동으로 바꾸지 않습니다. 적용 후 다시 확인·저장해야 검수를 완료할 수 있습니다.' if edit else
                                           '사용자 수정 해설이 없으므로 적용 즉시 새 이벤트 기준 템플릿 해설을 사용합니다.'},
                    'review_reset': review['state'] in ('completed', 'in_progress'),
                    'open_issues': [i['id'] for i in self.open_issues(cid)]}

    def apply_events(self, cid, body):
        self._require_clip(cid)
        only_keys(body, {'proposal', 'issue_ids', 'approver', 'note', 'approved', 'base_revision'})
        if body.get('approved') is not True:
            raise ValidationError('영상을 직접 재확인했다는 승인 체크가 필요합니다.')
        approver = clean_text(body.get('approver'), '승인자 이름', MAX_REVIEWER, required=True, multiline=False)
        note = clean_text(body.get('note'), '확인 근거(영상 시점 등)', MAX_ISSUE_TEXT, required=True)
        issue_ids = body.get('issue_ids')
        if not isinstance(issue_ids, list) or not issue_ids or len(issue_ids) > MAX_ISSUES_PER_CLIP \
                or not all(isinstance(i, str) and re.fullmatch(r'[0-9a-f]{12}', i) for i in issue_ids) or len(set(issue_ids)) != len(issue_ids):
            raise ValidationError('해결할 불일치 기록 ID 목록이 필요합니다.')
        if type(body.get('base_revision')) is not int:
            raise ValidationError('base_revision(정수)이 필요합니다.')
        with self.lock:
            if body['base_revision'] != self.event_revision(cid):
                raise ConflictError('다른 곳에서 이벤트가 먼저 수정되었습니다. 화면을 새로고침한 뒤 다시 확인하세요.')
            open_ids = {i['id'] for i in self.open_issues(cid)}
            if not set(issue_ids) <= open_ids:
                raise ConflictError('이 포인트의 미해결 불일치 기록만 수정 적용으로 해결할 수 있습니다.')
            new, changes, problems = self._proposal(cid, body.get('proposal'))
            if not changes:
                raise ConflictError('현재 이벤트와 달라진 내용이 없습니다. 원본이 맞다면 ‘원본이 맞음 · 해결’을 사용하세요.')
            if problems:
                raise ConflictError('수정된 이벤트에 모순이 있어 적용할 수 없습니다: ' + ' '.join(problems))
            template_before = self.template(cid)['text']
            original = self.repo.records[cid]
            ov = deepcopy(self.data['overrides'].get(cid) or {'revision': 0, 'fields': {}, 'history': []})
            ov['revision'] += 1
            ov['fields'] = {f: deepcopy(new.get(f)) for f in EVENT_FIELDS if new.get(f) != original.get(f)}
            ov['history'].append({'revision': ov['revision'], 'applied_at': now_iso(), 'approver': approver,
                                  'note': note, 'issue_ids': issue_ids, 'video_rechecked_and_approved': True,
                                  'changes': changes, 'template_before': template_before,
                                  'template_after': generate_template(new)['text']})
            ov['dataset_sha256'] = self.repo.dataset_sha256
            # 1) 오버라이드 저장 → 2) 불일치 해결 → 3) 검수 재확인 요청 (중간 실패 시 '해결'이 먼저 기록되지 않도록)
            previous = self.data['overrides'].get(cid)
            self.data['overrides'][cid] = ov
            try:
                self._save('overrides')
            except BaseException:  # 파일은 원자적 교체라 그대로이므로 메모리 상태만 되돌린다
                if previous is None:
                    self.data['overrides'].pop(cid, None)
                else:
                    self.data['overrides'][cid] = previous
                raise
            for issue in self.data['issues'][cid]:
                if issue['id'] in issue_ids:
                    issue.update(status='resolved_correction_applied', resolved_at=now_iso(), resolution_note=note,
                                 resolved_by=approver, override_revision=ov['revision'])
            self._save('issues')
            saved = self.data['reviews'].get(cid)
            if saved and saved.get('status') in ('completed', 'in_progress'):
                # 이벤트가 바뀌었으므로 체크리스트를 다시 확인해야 한다
                saved.update(status='in_progress', checklist={k: False for k in CHECK_KEYS},
                             reopened_at=now_iso(), reopened_reason=f'event_override:r{ov["revision"]}')
                saved.pop('completed_at', None)
                self._save('reviews')
            self._log('event_override_applied', cid, revision=ov['revision'], approver=approver,
                      issue_ids=issue_ids, fields=[c['field'] for c in changes])
            return self.detail(cid)

    # ---------- export ----------
    def export_records(self):
        rows = []
        for cid, record in self.repo.records.items():
            review = self.review_view(cid)
            current = self.current_commentary(cid)
            saved = self.data['reviews'].get(cid) or {}
            out = self.effective_record(cid)  # 승인된 이벤트 수정이 있으면 반영된 값
            override = self.override_view(cid)
            overridden = bool(override and override['fields_changed'])
            ui_done = review['state'] == 'completed'
            if ui_done:
                out.update(commentary=saved['reviewed_commentary'], commentary_reviewed=True,
                           evaluation_eligible=True, dataset_status='human_reviewed')
            out.update({
                'final_commentary': current['text'],
                'final_commentary_source': current['source'],
                'final_commentary_is_draft': not review['effective_reviewed'],
                'copy_prefix': self.copy_prefix(cid, review).strip(),
                'template_commentary': self.template(cid)['text'],
                'event_override': override,
                'event_changes_vs_original': event_changes(record, out),
                'review': {'state': review['state'], 'source': review['source'],
                           'reviewer': review['reviewer'] or None, 'comment': review['comment'] or None,
                           'checklist': review['checklist'], 'completed_at': review['completed_at'],
                           'commentary_changed_after_review': review['commentary_changed_after_review']},
                'event_issues': deepcopy(self.data['issues'].get(cid, [])),
                'open_event_issue_count': review['open_issue_count'],
                'provenance': {
                    'source_dataset': str(self.repo.dataset), 'source_dataset_sha256': self.repo.dataset_sha256,
                    'events': 'human_event_override' if overridden else 'original_dataset_unchanged',
                    'original_events': {f: deepcopy(record.get(f)) for f in override['fields_changed']} if overridden else {},
                    'commentary': 'semiauto_review_ui_snapshot' if ui_done else 'original_dataset',
                    'original_commentary': record.get('commentary'),
                    'original_commentary_reviewed': record['commentary_reviewed'],
                    'original_evaluation_eligible': record['evaluation_eligible'],
                    'original_dataset_status': record.get('dataset_status'),
                }})
            rows.append(out)
        return rows

    def export_request(self, body):
        only_keys(body, set())
        return self.export_dataset()

    def export_dataset(self):
        from xlsx_utils import create_workbook  # 기존 실험의 표준 라이브러리 OOXML 작성기 사본
        with self.lock:
            rows = self.export_records()
            progress = self.progress()
            state_snapshot = {kind: deepcopy(self.data[kind]) for kind in FILES}
        jsonl = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode('utf-8')
        digest = hashlib.sha256(jsonl).hexdigest()
        stamp = datetime.now(KST).strftime('%Y%m%d-%H%M%S')
        base = f'gold-reviewed-{stamp}-{digest[:8]}'
        name, n = base, 1
        while (self.export_root / name).exists():  # 기존 폴더는 절대 덮어쓰지 않고 새 이름 사용
            n += 1
            name = f'{base}-{n}'
        final_dir = self.export_root / name
        self.export_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix='.export-', dir=self.export_root))
        try:
            (tmp_dir / EXPORT_FILES[0]).write_bytes(jsonl)
            table = export_table(rows)
            buffer = io.StringIO()
            csv.writer(buffer, lineterminator='\r\n').writerows(table)
            (tmp_dir / EXPORT_FILES[2]).write_bytes(buffer.getvalue().encode('utf-8-sig'))
            create_workbook(tmp_dir / EXPORT_FILES[1], workbook_sheets(rows, table, progress))
            manifest = {'created_at': now_iso(), 'export_name': name, 'records': len(rows), 'progress': progress,
                        'source_dataset': str(self.repo.dataset), 'source_dataset_sha256': self.repo.dataset_sha256,
                        'source_dataset_unchanged': True, 'state_dir': str(self.state_dir),
                        'state_snapshot': state_snapshot,
                        'files': {f: hashlib.sha256((tmp_dir / f).read_bytes()).hexdigest() for f in EXPORT_FILES[:3]},
                        'notes': ['원본 JSONL은 변경하지 않았습니다. 사람이 승인한 이벤트 수정은 event_override와 provenance.original_events에 기록되고 상위 필드에 반영되었습니다.',
                                  'event_issues 중 resolved_correction_applied는 이벤트 수정으로 반영, 나머지는 수정 제안 또는 원본 확인 기록입니다.',
                                  'final_commentary_is_draft=true 인 항목은 사람 검수가 끝나지 않은 초안입니다.']}
            (tmp_dir / EXPORT_FILES[3]).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
            for f in EXPORT_FILES:
                os.chmod(tmp_dir / f, 0o440)
            os.chmod(tmp_dir, 0o750)
            if final_dir.exists():
                raise ConflictError('같은 이름의 내보내기 폴더가 생겼습니다. 다시 시도하세요.')
            os.rename(tmp_dir, final_dir)  # 같은 파일시스템 내 원자적 이름 변경, 기존 폴더 덮어쓰기 없음
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        with self.lock:
            self._log('exported', None, export_dir=str(final_dir))
        return {'export_name': name, 'export_dir': str(final_dir), 'records': len(rows), 'progress': progress,
                'files': {f: f'/api/exports/{name}/{f}' for f in EXPORT_FILES}}

    def export_file(self, name, filename):
        if not EXPORT_DIR_RE.fullmatch(name) or filename not in EXPORT_FILES:
            raise KeyError(filename)
        path = (self.export_root / name / filename).resolve()
        if path.parent.parent != self.export_root or not path.is_file():
            raise KeyError(filename)
        return path


STATE_LABEL = {'original_reviewed': '검수 완료(원본)', 'completed': '검수 완료(앱 검수)',
               'in_progress': '초안 · 검수 중', 'not_started': '초안 · 미검수'}
SOURCE_LABEL = {'user_edit': '사용자 수정', 'rule_template': '규칙 템플릿'}


def shots_text(seq):
    parts = []
    for i, s in enumerate(seq, 1):
        label = f"{s['attempt']}차 서브" if s.get('attempt') else f"{s.get('order', i)}구"
        parts.append(f"{label} {s.get('player_position') or '미상'} {s.get('shot') or '미상'}"
                     + (f" · {s['result']}" if s.get('result') else ''))
    return ' / '.join(parts)


def export_table(rows):
    header = ['clip_id', '데이터 상태', '초안 여부', '검수 출처', '검수자', '검수 완료 시각', '검수 의견',
              '체크: 서브', '체크: 샷 순서', '체크: 득점', '체크: 종료', '체크: 해설',
              '서브 선수', '득점 선수', '종료 방식', '타구 수', '타구 순서',
              '최종 해설', '최종 해설 출처', '검수 후 해설 변경', '데이터셋 해설(commentary)', '규칙 템플릿 해설',
              '원본 해설', '원본 검수 여부', '미해결 불일치 수', '불일치 기록', '영상 파일',
              '이벤트 수정', '원본 대비 이벤트 변경']
    table = [header]
    mark = {True: 'O', False: 'X', None: '-'}
    for r in rows:
        rv = r['review']
        issues = '; '.join(f"[{i['status']}] {i['field_label']}: {i['proposed_value'] or ''} {i['note'] or ''}".strip()
                           for i in r['event_issues'])
        count = r.get('shot_count')
        if r.get('finish_type') == '더블폴트':
            count = f"서브 {r.get('serve_attempts')}회 · 랠리 {r.get('rally_shot_count')}구"
        table.append([r['clip_id'], STATE_LABEL[rv['state']], '초안' if r['final_commentary_is_draft'] else '확정',
                      rv['source'], rv['reviewer'] or '', rv['completed_at'] or '', rv['comment'] or '',
                      *[mark[rv['checklist'][k]] for k in CHECK_KEYS],
                      r.get('server_position') or '', r.get('point_winner') or '', r.get('finish_type') or '',
                      count if count is not None else '', shots_text(r['shot_sequence']),
                      r['final_commentary'], SOURCE_LABEL[r['final_commentary_source']],
                      'O' if rv['commentary_changed_after_review'] else '', r.get('commentary') or '',
                      r['template_commentary'], r['provenance']['original_commentary'] or '',
                      'O' if r['provenance']['original_commentary_reviewed'] else 'X',
                      r['open_event_issue_count'], issues, Path(r.get('video_path', '')).name,
                      f"적용 r{r['event_override']['revision']}" if r['provenance']['events'] == 'human_event_override' else '',
                      '; '.join(f"{c['label']}: {fmt_value(c['before'])} → {fmt_value(c['after'])}" for c in r['event_changes_vs_original'])])
    return table


def workbook_sheets(rows, table, progress):
    widths = [10, 16, 8, 18, 10, 20, 30, 7, 7, 7, 7, 7, 9, 9, 10, 10, 60, 60, 12, 10, 50, 50, 50, 8, 8, 40, 40, 10, 50]
    shots = [['clip_id', '데이터 상태', '순서', '서브 시도', '선수', '타구', '결과', '원본 대비']]
    for r in rows:
        original_seq = r['provenance']['original_events'].get('shot_sequence')
        for i, s in enumerate(r['shot_sequence'], 1):
            changed = original_seq is not None and (i > len(original_seq) or shot_key(original_seq[i - 1]) != shot_key(s))
            shots.append([r['clip_id'], STATE_LABEL[r['review']['state']], s.get('order') or '', s.get('attempt') or '',
                          s.get('player_position') or '', s.get('shot') or '', s.get('result') or '', '수정' if changed else ''])
    changes = [['clip_id', '수정 차수', '적용 시각', '승인자', '확인 근거', '해결한 불일치 ID', '항목', '변경 전', '변경 후']]
    for r in rows:
        for entry in (r['event_override'] or {}).get('history', []):
            for c in entry['changes']:
                changes.append([r['clip_id'], entry['revision'], entry['applied_at'], entry['approver'], entry['note'],
                                ', '.join(entry['issue_ids']), c['label'], fmt_value(c['before']), fmt_value(c['after'])])
    issues = [['clip_id', '기록 ID', '항목', '원본 값', '수정 제안', '설명', '상태', '기록 시각', '해결 메모', '이벤트 수정 반영']]
    for r in rows:
        for i in r['event_issues']:
            original = i['original_value']
            issues.append([r['clip_id'], i['id'], i['field_label'],
                           json.dumps(original, ensure_ascii=False) if isinstance(original, (list, dict)) else (original if original is not None else ''),
                           i['proposed_value'], i['note'], i['status'], i['created_at'], i.get('resolution_note', ''),
                           f"이벤트 수정 r{i['override_revision']}" if i.get('override_revision') else '아니오'])
    info = [['항목', '값'],
            ['전체 포인트', len(rows)], ['원본 검수 완료', progress['original_reviewed']],
            ['앱 검수 완료', progress['review_completed']], ['초안(미검수)', progress['effective_draft']],
            ['사용자 수정 해설', progress['edited_commentaries']], ['미해결 불일치', progress['open_issues']],
            ['이벤트 수정 적용', progress['event_overrides']],
            ['안내', '원본 JSONL은 변경하지 않았습니다. 사람이 영상을 재확인해 승인한 이벤트 수정만 반영했고, 변경 전·후는 이벤트수정이력 시트에 있습니다.'],
            ['안내', '초안 여부가 "초안"인 행은 사람 검수가 끝나지 않은 데이터입니다.']]
    return [{'name': '검수결과', 'rows': table, 'widths': widths, 'freeze_cols': 1},
            {'name': '타구순서', 'rows': shots, 'widths': [10, 16, 6, 8, 8, 22, 8, 8], 'row_height': 18},
            {'name': '이벤트수정이력', 'rows': changes, 'widths': [10, 8, 22, 10, 40, 16, 14, 40, 40], 'row_height': 30},
            {'name': '불일치기록', 'rows': issues, 'widths': [10, 14, 12, 40, 40, 40, 24, 22, 30, 8]},
            {'name': '요약', 'rows': info, 'widths': [16, 90], 'row_height': 30, 'filter': False}]


# ---------- event correction helpers ----------
def opposite(position):
    return {'위쪽': '아래쪽', '아래쪽': '위쪽'}.get(position)


def shot_key(s):
    return (s.get('player_position'), s.get('shot'), s.get('result')) if s else None


def shot_brief(s):
    if not s:
        return None
    label = f"{s['attempt']}차 서브" if s.get('attempt') else f"{s.get('order')}구"
    return f"{label} {s.get('player_position') or '미상'} {s.get('shot') or '미상'}" + (f" · {s['result']}" if s.get('result') else '')


def fmt_value(value):
    if value is None:
        return '(없음)'
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)


def build_proposed_record(current, body):
    """화면에서 보낸 전체 이벤트 수정안을 검증해 새 레코드를 만든다(저장하지 않음)."""
    only_keys(body, {'server_position', 'point_winner', 'finish_type', 'shot_sequence'})
    missing = {'server_position', 'point_winner', 'finish_type', 'shot_sequence'} - set(body)
    if missing:
        raise ValidationError('수정안에 빠진 항목: ' + ', '.join(sorted(missing)))
    server, winner, finish = body['server_position'], body['point_winner'], body['finish_type']
    if server not in POSITIONS or winner not in POSITIONS:
        raise ValidationError('서브 선수와 득점 선수는 위쪽 또는 아래쪽이어야 합니다.')
    if finish not in FINISH_TYPES:
        raise ValidationError('종료 방식은 ' + ', '.join(sorted(FINISH_TYPES)) + ' 중 하나여야 합니다.')
    double = current.get('finish_type') == '더블폴트'
    if (finish == '더블폴트') != double:
        raise ValidationError('더블폴트와 일반 랠리 사이의 전환은 지원하지 않습니다. 별도 데이터 개정으로 처리하세요.')
    seq = body['shot_sequence']
    if not isinstance(seq, list) or not 1 <= len(seq) <= MAX_SHOTS:
        raise ValidationError(f'샷 순서는 1~{MAX_SHOTS}개 항목의 목록이어야 합니다.')
    old = current.get('shot_sequence') or []
    new_seq = []
    for i, item in enumerate(seq):
        only_keys(item, {'player_position'} if double else {'player_position', 'shot'})
        player = item.get('player_position')
        if player not in POSITIONS:
            raise ValidationError(f'{i + 1}번째 타구의 선수는 위쪽 또는 아래쪽이어야 합니다.')
        if double:
            new_seq.append({'attempt': i + 1, 'player_position': player, 'shot': '서브', 'result': '폴트'})
            continue
        shot = re.sub(r' +', ' ', clean_text(item.get('shot'), f'{i + 1}번째 타구 종류', MAX_SHOT_TEXT, required=True, multiline=False))
        if not _SHOT_TEXT.fullmatch(shot):
            raise ValidationError(f'{i + 1}번째 타구 종류에 허용되지 않는 문자가 있습니다.')
        entry = {'order': i + 1, 'player_position': player, 'shot': shot}
        base = old[i] if i < len(old) else None
        same = base is not None and base.get('player_position') == player and base.get('shot') == shot
        entry['source_text'] = base['source_text'] if same and 'source_text' in base else f'{shot}({player})'
        new_seq.append(entry)
    new = deepcopy(current)
    new.update(server_position=server, receiver_position=opposite(server), point_winner=winner,
               finish_type=finish, shot_sequence=new_seq)
    if not double:
        new['shot_count'] = len(new_seq)
    return new


def event_problems(record):
    """기존 validate_events(오류+경고)에 원본 18개가 모두 지키는 구조 규칙을 더해 모순을 찾는다."""
    v = validate_events(record)
    problems = list(v['errors']) + list(v['warnings'])
    seq = record.get('shot_sequence') or []
    finish = record.get('finish_type')
    if record.get('receiver_position') != opposite(record.get('server_position')):
        problems.append('리시브 선수가 서브 선수의 반대편이 아닙니다.')
    if seq and finish != '더블폴트':
        if seq[0].get('shot') != '서브':
            problems.append('첫 타구는 서브여야 합니다.')
        for i in range(1, len(seq)):
            if seq[i].get('shot') == '서브':
                problems.append(f'{i + 1}번째 타구가 서브로 기록되어 있습니다.')
            if seq[i].get('player_position') == seq[i - 1].get('player_position'):
                problems.append(f'{i}·{i + 1}번째 타구를 같은 선수가 연속으로 쳤습니다.')
        for i, s in enumerate(seq[:-1], 1):
            if '위너' in (s.get('shot') or ''):
                problems.append(f'{i}번째 타구가 위너인데 랠리가 계속됩니다.')
        last = seq[-1].get('shot') or ''
        if finish == '위너' and '위너' not in last:
            problems.append('종료 방식이 위너이면 마지막 타구에 위너가 표시되어야 합니다.')
        if finish in ('아웃', '네트 실수') and '위너' in last:
            problems.append(f'종료 방식이 {finish}인데 마지막 타구가 위너로 기록되어 있습니다.')
        if record.get('shot_count') != len(seq):
            problems.append('타구 수와 샷 순서의 길이가 다릅니다.')
    return list(dict.fromkeys(problems))


def event_changes(before, after):
    """필드별 변경과 타구별 변경(위치 기준) 목록."""
    changes = []
    for field in EVENT_FIELDS:
        if field != 'shot_sequence' and before.get(field) != after.get(field):
            changes.append({'field': field, 'label': EVENT_LABELS[field], 'before': before.get(field), 'after': after.get(field)})
    b, a = before.get('shot_sequence') or [], after.get('shot_sequence') or []
    for i in range(max(len(b), len(a))):
        bs, as_ = (b[i] if i < len(b) else None), (a[i] if i < len(a) else None)
        if shot_key(bs) != shot_key(as_):
            changes.append({'field': 'shot_sequence', 'label': f'{i + 1}번째 타구', 'index': i + 1,
                            'before': shot_brief(bs), 'after': shot_brief(as_)})
    return changes


def removed_terms_in(text, changes):
    """이벤트 수정으로 사라진 표현이 해설에 남아 있으면 그 표현을 돌려준다."""
    terms = set()
    for c in changes:
        if c['field'] == 'shot_sequence':
            removed = set((c['before'] or '').split()) - set((c['after'] or '').split())
            terms |= {w for w in removed if len(w) >= 2 and w not in POSITIONS and not w.endswith('구') and w not in ('위너', '서브')}
        elif c['field'] == 'finish_type' and isinstance(c['before'], str):
            terms.add(c['before'])
        elif c['field'] == 'shot_count' and isinstance(c['before'], int):
            terms.add(f"{c['before']}구째")
    return sorted(t for t in terms if t in (text or ''))
