"""마지막 타구 사람 검수 저장소 (/lastshot).

- 검수 대상·영상: experiments/lastshot-feasibility-20261124/review/ 의 labels_template_v2.csv(24행)와 <point>.avi 만 읽는다.
  자동 추정 결과(results/, audio-20261124/results/)는 읽지 않는다 — 검수 화면에 자동 탐지값이 나갈 경로 자체가 없다.
- 브라우저 재생용 MP4(H.264)는 처음 요청될 때 실험 폴더의 ffmpeg(imageio-ffmpeg 번들)로 AVI 에서 변환해 상태 폴더에 캐시한다.
  원본 AVI 는 읽기만 한다. 변환 결과는 프레임 수가 AVI 와 같아야 사용한다(영상 프레임 k = 원본 프레임 video_first_frame + k).
- 저장: labels_human.csv(템플릿과 같은 컬럼·행 순서)를 원자적으로 다시 쓴다. 기존 파일은 시작할 때 읽어 검증하고,
  덮어쓰기 전에 직전 내용을 backups/ 에 보관한다. 포인트별 revision 은 별도 meta.json(검수 데이터 아님)에 둔다.
"""
from __future__ import annotations
from pathlib import Path
import csv, io, json, os, re, shutil, subprocess, threading

from review_store import ValidationError, ConflictError, atomic_write_bytes, clean_text, now_iso, only_keys

POINT_ID_RE = r'ZA_S[12]_P\d{2}'
FPS = 30.0
COLS = ['point_id', 'set_id', 'video_file', 'video_first_frame', 'video_last_frame', 'last_shot_frame', 'hitter_side(위쪽/아래쪽)',
        'certainty(확실/불확실/판단불가)', 'candidate_frames(불확실 시 후보 범위)', 'end_event_frame(착지·네트·위너 통과)',
        'visible(yes/unclear/outside_window)', 'reviewer', 'note']
FIXED = COLS[:5]
FIELDS = {'last_shot_frame': COLS[5], 'hitter_side': COLS[6], 'certainty': COLS[7], 'candidate_frames': COLS[8],
          'end_event_frame': COLS[9], 'visible': COLS[10], 'reviewer': COLS[11], 'note': COLS[12]}
CERTAINTY = ('확실', '불확실', '판단불가')
SIDES = ('위쪽', '아래쪽')
VISIBLE = ('', 'yes', 'unclear', 'outside_window')
SAVE_KEYS = {'base_revision', *FIELDS}
MAX_NOTE = 500
FORBIDDEN_INPUTS = ('results', 'auto_estimates', 'audio_estimates')   # 검수 화면이 읽지 않는 자동 추정 경로


def _frame(value, name, lo, hi):
    if value in (None, ''):
        return ''
    if type(value) is int:
        n = value
    elif isinstance(value, str) and value.strip().isdigit():
        n = int(value.strip())
    else:
        raise ValidationError(f'{name}은(는) 프레임 번호(정수)여야 합니다.')
    if not lo <= n <= hi:
        raise ValidationError(f'{name} {n} 이(가) 이 영상의 프레임 범위 {lo}–{hi} 밖입니다.')
    return str(n)


class LastshotStore:
    def __init__(self, experiment_dir: Path, state_dir: Path, ffmpeg: Path, labels_path: Path | None = None):
        self.exp = Path(experiment_dir).resolve()
        self.review_dir = self.exp / 'review'
        self.template_path = self.review_dir / 'labels_template_v2.csv'
        self.labels_path = Path(labels_path).resolve() if labels_path else self.exp / 'labels_human.csv'
        self.state_dir = Path(state_dir).resolve()
        self.ffmpeg = Path(ffmpeg)
        self.lock = threading.RLock(); self.convert_locks = {}
        if not self.template_path.is_file():
            raise ValueError(f'검수 양식이 없습니다: {self.template_path}')
        rows = list(csv.DictReader(io.StringIO(self.template_path.read_text(encoding='utf-8-sig'))))
        if not rows or list(rows[0]) != COLS:
            raise ValueError('labels_template_v2.csv 컬럼 구조가 예상과 다릅니다.')
        self.points = {}
        for r in rows:
            pid = r['point_id']
            if not re.fullmatch(POINT_ID_RE, pid) or pid in self.points:
                raise ValueError(f'양식의 포인트 ID 오류: {pid}')
            avi = self.review_dir / r['video_file']
            if avi.parent != self.review_dir or avi.suffix != '.avi' or not avi.is_file():
                raise ValueError(f'{pid}: 검수 영상이 없습니다 ({avi})')
            lo, hi = int(r['video_first_frame']), int(r['video_last_frame'])
            self.points[pid] = {'point_id': pid, 'set_id': r['set_id'], 'video_file': r['video_file'], 'avi': avi,
                                'first_frame': lo, 'last_frame': hi, 'frame_count': hi - lo + 1}
        self.order = [r['point_id'] for r in rows]
        self.rows = self._load_labels()
        self.meta = self._load_meta()

    # ----- persistence
    def _load_labels(self):
        blank = {pid: {c: '' for c in COLS[5:]} for pid in self.order}
        if not self.labels_path.exists():
            return blank
        text = self.labels_path.read_text(encoding='utf-8-sig')
        rows = list(csv.DictReader(io.StringIO(text)))
        if text.strip() and (not rows or list(rows[0]) != COLS):
            raise ValueError(f'{self.labels_path}: 기존 검수 파일의 컬럼이 양식과 다릅니다. 파일을 지우지 말고 확인하세요.')
        for r in rows:
            pid = r['point_id']; p = self.points.get(pid)
            if p is None:
                raise ValueError(f'{self.labels_path}: 검수 대상이 아닌 행이 있습니다: {pid}')
            if [r[c] for c in FIXED] != [pid, p['set_id'], p['video_file'], str(p['first_frame']), str(p['last_frame'])]:
                raise ValueError(f'{self.labels_path}: {pid} 행의 영상 정보가 양식과 다릅니다.')
            blank[pid] = {c: (r.get(c) or '') for c in COLS[5:]}
        return blank

    def _load_meta(self):
        path = self.state_dir / 'meta.json'
        if not path.exists():
            return {pid: {'revision': 0} for pid in self.order}
        doc = json.loads(path.read_text(encoding='utf-8'))
        return {pid: doc.get('points', {}).get(pid, {'revision': 0}) for pid in self.order}

    def _csv_bytes(self, rows):
        buf = io.StringIO(); w = csv.writer(buf, lineterminator='\n'); w.writerow(COLS)
        for pid in self.order:
            p = self.points[pid]
            w.writerow([pid, p['set_id'], p['video_file'], p['first_frame'], p['last_frame'], *[rows[pid][c] for c in COLS[5:]]])
        return ('﻿' + buf.getvalue()).encode('utf-8')

    def _backup(self):
        if self.labels_path.exists():
            d = self.state_dir / 'backups'; d.mkdir(parents=True, exist_ok=True)
            stamp = now_iso().replace(':', '').replace('+', '_')
            shutil.copy2(self.labels_path, d / f'labels_human-{stamp}-{os.getpid()}-{len(list(d.iterdir()))}.csv')

    # ----- views
    def status(self, pid):
        c = self.rows[pid][FIELDS['certainty']]
        return c if c in CERTAINTY else 'not_started'

    def progress(self):
        done = sum(self.status(p) != 'not_started' for p in self.order)
        by = {k: sum(self.status(p) == k for p in self.order) for k in CERTAINTY}
        return {'total': len(self.order), 'reviewed': done, 'not_started': len(self.order) - done, **by,
                'labels_file': str(self.labels_path), 'labels_file_exists': self.labels_path.exists()}

    def list_points(self):
        return [{'point_id': pid, 'set_id': self.points[pid]['set_id'], 'index': i + 1, 'state': self.status(pid),
                 'frame_count': self.points[pid]['frame_count']} for i, pid in enumerate(self.order)]

    def require(self, pid):
        if not isinstance(pid, str) or pid not in self.points:
            raise KeyError(pid)

    def detail(self, pid):
        self.require(pid); p = self.points[pid]; r = self.rows[pid]
        return {'point_id': pid, 'set_id': p['set_id'], 'index': self.order.index(pid) + 1, 'total': len(self.order),
                'fps': FPS, 'first_frame': p['first_frame'], 'last_frame': p['last_frame'], 'frame_count': p['frame_count'],
                'video_url': f'/lastshot-video/{pid}', 'state': self.status(pid), 'revision': self.meta[pid].get('revision', 0),
                'saved_at': self.meta[pid].get('saved_at'), 'labels': {k: r[c] for k, c in FIELDS.items()},
                'prev': self.order[self.order.index(pid) - 1] if self.order.index(pid) > 0 else None,
                'next': self.order[self.order.index(pid) + 1] if self.order.index(pid) + 1 < len(self.order) else None}

    # ----- save
    def validate(self, pid, body):
        p = self.points[pid]; lo, hi = p['first_frame'], p['last_frame']
        certainty = body.get('certainty') or ''
        if certainty not in CERTAINTY:
            raise ValidationError('확실성(확실 / 불확실 / 판단불가)을 선택하세요.')
        frame = _frame(body.get('last_shot_frame'), '마지막 타구 프레임', lo, hi)
        hitter = body.get('hitter_side') or ''
        if hitter not in ('', *SIDES):
            raise ValidationError('타구 선수는 위쪽 또는 아래쪽이어야 합니다.')
        visible = body.get('visible') or ''
        if visible not in VISIBLE:
            raise ValidationError('visible 값이 올바르지 않습니다.')
        cand = (body.get('candidate_frames') or '')
        if not isinstance(cand, str):
            raise ValidationError('후보 프레임 범위는 문자열이어야 합니다.')
        cand = cand.replace(' ', '')
        if cand:
            m = re.fullmatch(r'(\d+)-(\d+)', cand)
            if not m:
                raise ValidationError('후보 프레임 범위는 시작-끝 형식이어야 합니다 (예: 1830-1840).')
            a, b = int(m[1]), int(m[2])
            if a > b or not (lo <= a <= hi and lo <= b <= hi):
                raise ValidationError(f'후보 프레임 범위 {a}-{b} 가 올바르지 않습니다(시작 ≤ 끝, 범위 {lo}–{hi}).')
        end = _frame(body.get('end_event_frame'), '착지·네트 프레임', lo, hi)
        if certainty == '확실':
            if not frame:
                raise ValidationError('확실로 저장하려면 마지막 타구 프레임을 지정하세요.')
            if not hitter:
                raise ValidationError('확실로 저장하려면 타구 선수(위쪽/아래쪽)를 선택하세요.')
            if visible == 'outside_window':
                raise ValidationError('마지막 타구가 영상 밖(outside_window)이면 확실로 저장할 수 없습니다.')
            if cand:
                raise ValidationError('확실인 경우 후보 프레임 범위는 비워 두세요.')
        elif frame:
            raise ValidationError(f'{certainty}인 경우 마지막 타구 프레임은 비워 두고, 필요하면 후보 프레임 범위에 적으세요.')
        if certainty == '판단불가' and cand:
            raise ValidationError('판단불가인 경우 후보 프레임 범위는 비워 두세요(후보가 있으면 불확실로 저장).')
        if end and frame and int(end) < int(frame):
            raise ValidationError('착지·네트 프레임은 마지막 타구 프레임보다 앞설 수 없습니다.')
        reviewer = clean_text(body.get('reviewer'), '검수자 이름', 40, multiline=False)
        note = clean_text(body.get('note'), '메모', MAX_NOTE, multiline=False)
        return {FIELDS['last_shot_frame']: frame, FIELDS['hitter_side']: hitter, FIELDS['certainty']: certainty,
                FIELDS['candidate_frames']: cand, FIELDS['end_event_frame']: end, FIELDS['visible']: visible,
                FIELDS['reviewer']: reviewer, FIELDS['note']: note}

    def save(self, pid, body):
        self.require(pid); only_keys(body, SAVE_KEYS)
        if type(body.get('base_revision')) is not int:
            raise ValidationError('base_revision(정수)이 필요합니다.')
        row = self.validate(pid, body)
        with self.lock:
            if body['base_revision'] != self.meta[pid].get('revision', 0):
                raise ConflictError('다른 창에서 먼저 저장되었습니다. 새로고침한 뒤 다시 확인하세요.')
            # 디스크의 최신 파일을 다시 읽어(다른 경로로 수정되었을 가능성) 다른 포인트 값이 사라지지 않게 한다
            current = self._load_labels()
            for other in self.order:
                if other != pid and current[other] != self.rows[other]:
                    raise ConflictError('labels_human.csv 가 이 화면 밖에서 수정되었습니다. 서버를 다시 시작해 최신 내용을 불러오세요.')
            new_rows = {**current, pid: row}
            self._backup()
            atomic_write_bytes(self.labels_path, self._csv_bytes(new_rows))
            self.rows = new_rows
            self.meta[pid] = {'revision': self.meta[pid].get('revision', 0) + 1, 'saved_at': now_iso()}
            atomic_write_bytes(self.state_dir / 'meta.json', json.dumps({'labels_file': str(self.labels_path), 'points': self.meta},
                                                                        ensure_ascii=False, indent=2).encode('utf-8'))
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with open(self.state_dir / 'history.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'at': now_iso(), 'point_id': pid, 'revision': self.meta[pid]['revision'], **row}, ensure_ascii=False) + '\n')
                f.flush(); os.fsync(f.fileno())
        return self.detail(pid)

    # ----- video
    def mp4_path(self, pid):
        """브라우저용 H.264 MP4. 없으면 AVI 에서 변환(30fps 고정, 프레임 수 보존 확인)."""
        self.require(pid); p = self.points[pid]
        out = self.state_dir / 'mp4' / f'{pid}.mp4'
        with self.lock:
            lk = self.convert_locks.setdefault(pid, threading.Lock())
        with lk:
            if out.exists() and out.stat().st_mtime >= p['avi'].stat().st_mtime:
                return out
            if not self.ffmpeg.is_file():
                raise FileNotFoundError(f'ffmpeg 실행 파일이 없습니다: {self.ffmpeg}')
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f'.{pid}.{os.getpid()}.tmp.mp4')
            cmd = [str(self.ffmpeg), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(p['avi']), '-an',
                   '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', '-profile:v', 'high',
                   '-bf', '0', '-g', '15', '-r', '30', '-fps_mode', 'cfr', '-movflags', '+faststart', str(tmp)]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if res.returncode != 0:
                tmp.unlink(missing_ok=True)
                raise OSError(f'MP4 변환 실패: {res.stderr.strip()[:300]}')
            n = count_frames(tmp)
            if n != p['frame_count']:
                tmp.unlink(missing_ok=True)
                raise OSError(f'MP4 변환 프레임 수 불일치({n} ≠ {p["frame_count"]})')
            os.replace(tmp, out)
            return out


def count_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path)); n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n
