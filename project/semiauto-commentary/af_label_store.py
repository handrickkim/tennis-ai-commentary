"""알카라스–프리츠(AF) 독립 평가용 정답 라벨 저장소 (/label-af).

- 독립 평가 데이터: 학습 데이터·어댑터·ZA 라벨과 완전히 분리. 모델 예측·자동 추정값은 읽지도 보내지도 않는다.
- 포인트 목록: experiments/af-independent-eval-20261125/results/points_af.json (자동 분할 결과, 읽기 전용)
  results/points_af.sha256 와 해시가 다르면 시작하지 않는다(라벨링 도중 분할 결과가 바뀌는 것 방지).
- 원본 세트 영상(match-videos/alcaraz-fritz/*.mp4)은 읽기만 한다. 포인트는 시작·종료 '재생 시각(초)'으로만 다룬다
  (1세트가 가변 프레임률이라 프레임 번호 대신 영상 재생 시각을 기록).
- 저장: labels/labels_af.csv 를 원자적으로 다시 쓰고, 덮어쓰기 전 직전 파일을 label_state/backups/ 에 보관.
  포인트별 revision·저장 시각은 label_state/meta.json, 모든 저장 이력은 label_state/history.jsonl.
- 저장 요청 본문의 point_id 가 URL 의 point_id 와 같아야 하며, 쓴 뒤 파일을 다시 읽어 그 행이 요청 값과 같은지 확인한다.
- 정합성 검사(consistency_warnings)는 경고만 낸다 — 사람이 고른 값을 자동으로 바꾸거나 채우지 않는다.
"""
from __future__ import annotations
from pathlib import Path
import csv, hashlib, io, json, os, re, shutil, threading

from review_store import ValidationError, ConflictError, atomic_write_bytes, clean_text, now_iso, only_keys

POINT_ID_RE = r'AF2?_S[1-3]_P\d{3}(?:[A-Z]{1,2})?'   # 분리·병합으로 만든 새 ID: AF_S1_P012A 등
SET_KEY_RE = r'S[1-3]'
SIDES3 = ('위쪽', '아래쪽', '판단불가')
SERVE_END = ('서브 에이스', '서비스 위너', '더블폴트')
RALLY_END = ('위너', '아웃', '네트 실수')
FINISHES = SERVE_END + RALLY_END + ('판단불가',)
CERTAINTY = ('확실', '불확실', '판단불가')
OUT_DISPLAY = ('', 'yes', 'no', 'unclear')
RETURN_TYPES = ('', '아웃', '네트', '리턴 위너', '기타', '해당 없음', '판단불가')
LAST_HITTER = ('', '위쪽', '아래쪽', '판단불가')
SEGMENT_ISSUES = ('', '정상', '시작 누락', '종료 누락', '리플레이', '기타')
FIXED = ['point_id', 'set_id', 'video_file', 'start_seconds', 'end_seconds', 'segment_confidence']
LABELS = ['server', 'point_winner', 'finish_type', 'end_phase', 'certainty', 'out_display', 'return_type', 'last_hitter',
          'segment_issue', 'reviewer', 'note', 'saved_at']
COLS = FIXED + LABELS
INPUT_KEYS = ('server', 'point_winner', 'finish_type', 'certainty', 'out_display', 'return_type', 'last_hitter', 'segment_issue', 'reviewer', 'note')
SAVE_KEYS = {'point_id', 'base_revision', *INPUT_KEYS}
MAX_NOTE = 1000


def end_phase(finish):
    """기존 프로젝트 정의: 서브 종료 = 서브 에이스·서비스 위너·더블폴트, 랠리 종료 = 위너·아웃·네트 실수."""
    return '서브 종료' if finish in SERVE_END else ('랠리 종료' if finish in RALLY_END else '')


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 정합성 경고 (저장을 막지 않음)
_CLS = '|'.join(map(re.escape, sorted(SERVE_END + RALLY_END + ('일반 위너',), key=len, reverse=True)))
# 메모의 '명시적 지정' 표현만 본다(예: "종료 방식: 아웃", "네트 실수로 수정"). 부정·추측 문장은 경고하지 않는다.
_NOTE_FINISH = [re.compile(r'(?:종료\s*방식|종료|finish)\s*[:=]\s*(' + _CLS + r')'),
                re.compile(r'(' + _CLS + r')\s*(?:으로|로)\s*(?:수정|정정|변경)')]
_NOTE_SIDE = {'server': re.compile(r'(?:서버|서브\s*선수)\s*[:=]\s*(위쪽|아래쪽)'),
              'point_winner': re.compile(r'(?:득점\s*선수|득점자|승자)\s*[:=]\s*(위쪽|아래쪽)')}
_NEGATION = re.compile(r'(아님|아니|않|없|\?|추정|같음|듯|애매|불확실|모르)')


def _note_conflicts(row):
    out = []
    note = row.get('note') or ''
    for sentence in re.split(r'[.\n;/]|(?<=[다요])\s', note):
        if not sentence.strip() or _NEGATION.search(sentence):
            continue
        for rx in _NOTE_FINISH:
            for m in rx.finditer(sentence):
                v = '위너' if m.group(1) == '일반 위너' else m.group(1)
                if row.get('finish_type') not in ('', '판단불가') and v != row['finish_type']:
                    out.append(f'메모에 종료 방식 "{m.group(1)}" 지정이 있으나 선택값은 "{row["finish_type"]}"입니다.')
        for key, rx in _NOTE_SIDE.items():
            for m in rx.finditer(sentence):
                if row.get(key) in ('위쪽', '아래쪽') and m.group(1) != row[key]:
                    name = '서브 선수' if key == 'server' else '득점 선수'
                    out.append(f'메모에 {name} "{m.group(1)}" 지정이 있으나 선택값은 "{row[key]}"입니다.')
    return out


def consistency_warnings(row):
    """한 행(dict, LABELS 키)의 모순 경고 목록. 값이 '판단불가'·빈칸이면 그 항목은 검사하지 않는다(임의 정답 처리 금지)."""
    w = []
    f = row.get('finish_type', ''); s = row.get('server', ''); p = row.get('point_winner', ''); h = row.get('last_hitter', '')
    rt = row.get('return_type', ''); od = row.get('out_display', ''); seg = row.get('segment_issue', '')
    known = lambda x: x in ('위쪽', '아래쪽')
    other = lambda x: {'위쪽': '아래쪽', '아래쪽': '위쪽'}[x]
    if row.get('end_phase', end_phase(f)) != end_phase(f):
        w.append(f'상위 그룹 "{row.get("end_phase")}" 가 종료 방식 "{f}" 와 맞지 않습니다.')
    if f in ('서브 에이스', '서비스 위너') and known(s) and known(p) and p != s:
        w.append(f'{f}인데 득점 선수({p})가 서브 선수({s})가 아닙니다.')
    if f == '더블폴트' and known(s) and known(p) and p == s:
        w.append(f'더블폴트인데 득점 선수({p})가 서브 선수입니다(리시버 득점이어야 함).')
    if known(h):
        if f in RALLY_END and known(p):
            if f == '위너' and p != h:
                w.append(f'위너인데 득점 선수({p})가 마지막 타구 선수({h})가 아닙니다.')
            if f in ('아웃', '네트 실수') and p == h:
                w.append(f'{f}인데 마지막 타구 선수({h})가 득점했습니다(마지막 타구 선수가 실점해야 함).')
        if f in ('서브 에이스', '더블폴트') and known(s) and h != s:
            w.append(f'{f}인데 마지막 타구 선수({h})가 서브 선수({s})가 아닙니다.')
        if f == '서비스 위너' and known(s) and h != other(s):
            w.append(f'서비스 위너(리턴 후 종료)인데 마지막 타구 선수({h})가 리시버({other(s)})가 아닙니다.')
    if rt not in ('', '판단불가'):
        if f in ('서브 에이스', '더블폴트') and rt != '해당 없음':
            w.append(f'{f}는 리턴이 없는데 서브 리턴 유형이 "{rt}"입니다.')
        if f == '서비스 위너' and rt in ('리턴 위너', '해당 없음'):
            w.append(f'서비스 위너인데 서브 리턴 유형이 "{rt}"입니다(리턴 위너는 랠리 종료의 위너).')
        if rt == '리턴 위너' and f not in ('위너', '판단불가'):
            w.append(f'리턴 위너인데 종료 방식이 "{f}"입니다(정의상 랠리 종료의 위너).')
    if od == 'yes' and f in ('서브 에이스', '위너', '네트 실수'):
        w.append(f'OUT 표시 yes 인데 종료 방식이 "{f}"입니다(챌린지·다른 장면 표시인지 확인 권장).')
    if row.get('certainty') == '확실' and seg in ('시작 누락', '종료 누락', '리플레이', '기타'):
        w.append(f'영상 구간 문제 "{seg}" 인데 확실로 저장되었습니다.')
    w += _note_conflicts(row)
    return w


# ---------------------------------------------------------------- 구간(포인트 경계) 메타데이터
# 자동 분할 결과(points_af.json)는 고정본으로 두고, 사람이 고친 구간은 segments/segments_af.json 에만 기록한다.
#  - 시간 조정(adjust): 같은 ID 유지. 이미 라벨이 있으면 라벨은 그대로 두고 '재검수 필요(stale)'로 표시
#    (CSV 행의 start/end 는 라벨을 저장했던 구간 그대로 남고, 다시 저장할 때 새 구간으로 바뀐다)
#  - 분리(split)·병합(merge): 원래 ID는 'retired'(대체됨)로 남기고 새 ID를 만든다(AF_S1_P012 → AF_S1_P012A·P012B).
#    한 번 쓴 ID는 다시 쓰지 않는다. 원래 ID의 라벨은 CSV에 그대로 보존되고, 새 포인트는 '재라벨 필요'로 표시
#  - 확인(confirm)·제외(exclude)·포함(include): 구간 신뢰도만 바꾼다(manual = 사람이 확인한 구간)
#  - 모든 변경은 segment_revision 으로 충돌을 막고, 쓰기 전 백업, 쓴 뒤 다시 읽어 확인, history 에 전후 기록
# 분리·병합 의심은 표시만 하고 자동으로 나누거나 합치지 않는다.
MIN_SEG, POST_MAX = 1.0, 5.0
SPLIT_LEAD, SPLIT_TAIL, MERGE_GAP = 1.5, 2.5, 1.5
CONFIDENCES = ('high', 'review', 'excluded', 'manual', 'manual_excluded')
NOT_TARGET = ('excluded', 'manual_excluded')
SEG_OPS = ('adjust', 'split', 'merge', 'status')
SEG_ACTIONS = ('confirm', 'exclude', 'include')
BASE_ID_RE = r'AF2?_S[1-3]_P\d{3}'
_ID_PARTS = re.compile(r'(AF2?_(S[1-3])_P\d{3})([A-Z]{0,2})')


def id_set(pid):
    m = _ID_PARTS.fullmatch(pid)
    return m.group(2) if m else None


def id_base(pid):
    return _ID_PARTS.fullmatch(pid).group(1)
REC_KEYS = ('point_id', 'set_key', 'start_seconds', 'end_seconds', 'post_end_seconds', 'confidence', 'reasons', 'origin',
            'parents', 'children', 'status', 'auto_start_seconds', 'auto_end_seconds')


def _suffixes():
    letters = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
    yield from letters
    for a in letters:
        for b in letters:
            yield a + b


def _clock(t):
    m = int(t // 60)
    return f'{m}:{t - 60 * m:04.1f}'


def _finite(v):
    return type(v) in (int, float) and v == v and abs(v) != float('inf')


# ---------------------------------------------------------------- 저장소
class AFLabelStore:
    def __init__(self, experiment_dir: Path, labels_path: Path | None = None, state_dir: Path | None = None, verify_video_hash=False,
                 segments_path: Path | None = None, points_file: Path | None = None):
        self.exp = Path(experiment_dir).resolve()
        # 기준 구간: results/base_points.json(적용 기록)이 가리키는 파일. 없으면 v1(points_af.json). points_file 로 직접 지정 가능(시험용)
        pointer = self.exp / 'results/base_points.json'
        if points_file:
            self.points_path = Path(points_file).resolve(); expect = None
        elif pointer.is_file():
            ptr = json.loads(pointer.read_text(encoding='utf-8'))
            self.points_path = self.exp / ptr['points_file']; expect = ptr['sha256']
        else:
            self.points_path = self.exp / 'results/points_af.json'; expect = None
        self.labels_path = Path(labels_path).resolve() if labels_path else self.exp / 'labels/labels_af.csv'
        self.state_dir = Path(state_dir).resolve() if state_dir else self.exp / 'label_state'
        self.segments_path = Path(segments_path).resolve() if segments_path else self.exp / 'segments/segments_af.json'
        self.lock = threading.RLock()
        sha_file = self.points_path.with_suffix('.sha256')
        if not self.points_path.is_file() or not sha_file.is_file():
            raise ValueError(f'자동 분할 결과 또는 고정 해시가 없습니다: {self.points_path}')
        self.base_sha = sha256_file(self.points_path)
        if self.base_sha != sha_file.read_text().split()[0] or (expect and self.base_sha != expect):
            raise ValueError(f'{self.points_path.name} 이 고정 해시와 다릅니다. 분할 결과가 바뀌었는지 확인하세요.')
        doc = json.loads(self.points_path.read_text(encoding='utf-8'))
        videos = doc.get('videos') or json.loads((self.exp / 'results/videos_manifest.json').read_text(encoding='utf-8'))
        self.videos = {}
        for key, v in videos.items():
            path = Path(v['path'])
            if not re.fullmatch(SET_KEY_RE, key) or not path.is_file() or path.stat().st_size != v['size']:
                raise ValueError(f'{key}: 원본 영상이 없거나 크기가 기록과 다릅니다 ({path}).')
            if verify_video_hash and sha256_file(path) != v['sha256']:
                raise ValueError(f'{key}: 원본 영상 해시가 기록과 다릅니다.')
            self.videos[key] = {**v, 'path': path}
        self.base = {}
        for p in doc['points']:
            pid = p['point_id']
            if not re.fullmatch(BASE_ID_RE, pid) or pid in self.base or p['set_key'] not in self.videos or id_set(pid) != p['set_key']:
                raise ValueError(f'분할 결과의 포인트 ID 오류: {pid}')
            self.base[pid] = {'point_id': pid, 'set_key': p['set_key'], 'start_seconds': p['start_seconds'], 'end_seconds': p['end_seconds'],
                              'post_end_seconds': max(p['end_seconds'], p['post_end_seconds']), 'confidence': p['confidence'],
                              'reasons': list(p['reasons']), 'origin': 'auto', 'parents': [], 'children': [], 'status': 'active',
                              'auto_start_seconds': p['start_seconds'], 'auto_end_seconds': p['end_seconds']}
        sig_path = self.exp / 'results/segment_signals_af.json'
        self.signals = json.loads(sig_path.read_text(encoding='utf-8'))['sets'] if sig_path.is_file() else {}
        self.durations = {k: v['duration'] for k, v in self.signals.items()}
        self.overlay = self._load_overlay()
        self.points, self.order = self._effective(self.overlay)
        self.rows = self._load_labels()
        self.meta = self._load_meta()

    # ----- 구간 메타데이터
    def _load_overlay(self):
        if not self.segments_path.exists():
            return {'version': 1, 'base_points_sha256': self.base_sha, 'revision': 0, 'updated_at': None, 'points': {}}
        ov = json.loads(self.segments_path.read_text(encoding='utf-8'))
        if ov.get('base_points_sha256') != self.base_sha:
            raise ValueError(f'{self.segments_path}: 기준 분할 결과 해시가 다릅니다. 구간 메타데이터를 확인하세요.')
        if type(ov.get('revision')) is not int or not isinstance(ov.get('points'), dict):
            raise ValueError(f'{self.segments_path}: 구간 메타데이터 형식이 올바르지 않습니다.')
        for pid, r in ov['points'].items():
            ok = (re.fullmatch(POINT_ID_RE, pid) and r.get('point_id') == pid and r.get('set_key') in self.videos and id_set(pid) == r['set_key']
                  and _finite(r.get('start_seconds')) and _finite(r.get('end_seconds')) and r['end_seconds'] > r['start_seconds']
                  and r.get('status') in ('active', 'retired') and r.get('confidence') in CONFIDENCES and set(REC_KEYS) <= set(r))
            if not ok:
                raise ValueError(f'{self.segments_path}: 구간 기록 오류 {pid}')
        self._effective(ov)   # 겹침 검사
        return ov

    def _effective(self, ov):
        pts = {pid: json.loads(json.dumps(r)) for pid, r in self.base.items()}
        for pid, r in ov['points'].items():
            pts[pid] = json.loads(json.dumps(r))
        for r in pts.values():
            r['play_seconds'] = round(r['end_seconds'] - r['start_seconds'], 2)
        order = sorted((p for p in pts if pts[p]['status'] == 'active'), key=lambda p: (pts[p]['set_key'], pts[p]['start_seconds'], p))
        for a, b in zip(order, order[1:]):
            if pts[a]['set_key'] == pts[b]['set_key'] and pts[b]['start_seconds'] < pts[a]['end_seconds'] - 1e-6:
                raise ValueError(f'구간이 겹칩니다: {a} ({pts[a]["start_seconds"]}–{pts[a]["end_seconds"]}) · {b} ({pts[b]["start_seconds"]}–{pts[b]["end_seconds"]})')
        return pts, order

    def segment_revision(self):
        return self.overlay['revision']

    def neighbors(self, pid):
        p = self.points[pid]
        same = [q for q in self.order if self.points[q]['set_key'] == p['set_key'] and q != pid]
        prev = [q for q in same if self.points[q]['start_seconds'] < p['start_seconds']]
        nxt = [q for q in same if self.points[q]['start_seconds'] >= p['start_seconds']]
        return (prev[-1] if prev else None), (nxt[0] if nxt else None)

    def ancestors(self, pid):
        out, todo = [], list(self.points[pid]['parents'])
        while todo:
            a = todo.pop()
            if a in self.points and a not in out:
                out.append(a); todo += self.points[a]['parents']
        return out

    def _run_near(self, sig, t, direction):
        """t 부근(direction 쪽으로 최대 2초)에서 점수판 숫자 구간 id. 점수판이 없으면 None"""
        for k in range(9):
            x = t + direction * 0.25 * k
            for a, b, rid in sig['score_runs']:
                if a - 0.01 <= x <= b + 0.01:
                    return rid
        return None

    def seg_flags(self, pid):
        """구간 검사 표시(자동 변경 없음). level: strong(분리·병합 의심) / review(확인 권장) / info(정상 신호)"""
        p = self.points[pid]; s, e = p['start_seconds'], p['end_seconds']; out = []
        if p['origin'] == 'auto' and p['start_seconds'] == p['auto_start_seconds'] and p['end_seconds'] == p['auto_end_seconds']:
            out += [{'code': r[:2], 'level': 'review', 'text': '자동 분할 ' + r, 'at': None} for r in p['reasons']]
        sig = self.signals.get(p['set_key'])
        if not sig:
            return out
        for c in sig['score_changes']:
            if s + 0.3 < c['t'] < e:
                lead, tail = c['t'] - s, e - c['t']
                if lead >= SPLIT_LEAD and tail >= SPLIT_TAIL:
                    out.append({'code': 'SPLIT', 'level': 'strong', 'at': c['t'],
                                'text': f'점수판 숫자가 {_clock(c["t"])}에 바뀐 뒤에도 {tail:.1f}초 더 이어집니다 — 서로 다른 두 포인트가 합쳐졌을 수 있음. '
                                        '영상으로 확인 후 경계에서 분리하세요(첫 서브 폴트 → 두 번째 서브는 점수가 바뀌지 않아 이 표시가 나오지 않음).'})
                else:
                    where = '시작 직후' if lead < SPLIT_LEAD else '끝 무렵'
                    out.append({'code': 'SCORE', 'level': 'info', 'at': c['t'], 'text': f'{where} 점수판 변경 {_clock(c["t"])} (득점 반영 — 보통 정상)'})
        for a, b in sig['absent_spans']:   # 점수판이 새로 나타난 뒤에도 계속(경기 시작 직후 점수판 없던 첫 포인트 + 다음 포인트, v2 M5 와 같은 기준)
            if a < b and s + SPLIT_LEAD <= b <= e - SPLIT_TAIL:
                out.append({'code': 'SPLIT', 'level': 'strong', 'at': b,
                            'text': f'점수판이 {_clock(b)}에 새로 나타난 뒤에도 {e - b:.1f}초 더 이어집니다 — 서로 다른 두 포인트가 합쳐졌을 수 있음. '
                                    '영상으로 확인 후 경계에서 분리하세요.'})
        for j in sig['jumps']:
            if s + 0.5 < j < e - 0.5:
                out.append({'code': 'JUMP', 'level': 'review', 'at': j, 'text': f'구간 안 점프 컷 의심 {_clock(j)} (같은 화면끼리 편집으로 붙었을 수 있음)'})
        for c in sig['cuts']:
            if s + 0.3 < c < e - 0.3:
                out.append({'code': 'CUT', 'level': 'review', 'at': c, 'text': f'구간 안 장면 전환 {_clock(c)}'})
        absent = sum(max(0.0, min(e, b) - max(s, a)) for a, b in sig['absent_spans'])
        if p['confidence'] != 'excluded' and absent > 0.3 * (e - s):
            out.append({'code': 'NOSB', 'level': 'review', 'at': None, 'text': f'점수판 없는 장면 {absent / (e - s):.0%} (리플레이·확대 화면 섞임 의심)'})
        # 병합 의심은 제외(클로즈업·리플레이) 구간을 건너뛴 이웃끼리만 본다(v2 M4 와 같은 기준). 제외 구간 자체는 표시 안 함
        same = [q for q in self.order if self.points[q]['set_key'] == p['set_key'] and q != pid and self.points[q]['confidence'] not in NOT_TARGET]
        prev = ([q for q in same if self.points[q]['start_seconds'] < s] or [None])[-1]
        nxt = ([q for q in same if self.points[q]['start_seconds'] >= s] or [None])[0]
        for side, q in (('prev', prev), ('next', nxt)):
            if not q or p['confidence'] in NOT_TARGET:
                continue
            Q = self.points[q]
            t0, t1 = (Q['end_seconds'], s) if side == 'prev' else (e, Q['start_seconds'])
            if t1 - t0 >= MERGE_GAP:
                continue
            ra, rb = self._run_near(sig, t0 - 0.5, -1), self._run_near(sig, t1 + 0.5, +1)
            between = any(t0 - SPLIT_TAIL < c['t'] < t1 + 0.5 for c in sig['score_changes'])   # 앞 구간 끝 무렵 득점 반영이 있으면 앞 포인트는 끝난 것
            if ra is not None and ra == rb and not between:
                name = '이전' if side == 'prev' else '다음'
                out.append({'code': 'MERGE', 'level': 'strong', 'at': t0 if side == 'next' else s, 'with': q,
                            'text': f'{name} 구간 {q}와 {max(0.0, t1 - t0):.1f}초 간격이고 점수판이 같습니다 — 한 포인트가 나뉘었을 수 있음 '
                                    '(첫 서브 폴트 뒤 편집 컷일 수도 있으니 영상으로 확인 후 병합).'})
        return out

    def segment_status(self, pid, flags=None):
        c = self.points[pid]['confidence']
        if c in ('manual', 'manual_excluded'):
            return 'confirmed'
        if c == 'excluded':
            return 'excluded'
        flags = self.seg_flags(pid) if flags is None else flags
        return 'review' if c == 'review' or any(f['level'] == 'strong' for f in flags) else 'ok'

    # ----- 라벨 파일
    def _fixed(self, pid):
        p = self.points[pid]
        return [pid, p['set_key'], self.videos[p['set_key']]['filename'], f"{p['start_seconds']:.3f}", f"{p['end_seconds']:.3f}", p['confidence']]

    def _load_labels(self):
        """CSV 에 있는 행만 돌려준다 {pid: {COLS}}. 구간 시각이 현재와 달라도(재검수 대상) 오류가 아니다."""
        if not self.labels_path.exists():
            return {}
        text = self.labels_path.read_text(encoding='utf-8-sig')
        rows = list(csv.DictReader(io.StringIO(text)))
        if text.strip() and (not rows or list(rows[0]) != COLS):
            raise ValueError(f'{self.labels_path}: 라벨 파일 컬럼이 예상과 다릅니다. 파일을 지우지 말고 확인하세요.')
        out = {}
        for r in rows:
            pid = r['point_id']
            if pid not in self.points or pid in out:
                raise ValueError(f'{self.labels_path}: 등록되지 않았거나 중복된 포인트 행: {pid}')
            p = self.points[pid]
            if r['set_id'] != p['set_key'] or r['video_file'] != self.videos[p['set_key']]['filename']:
                raise ValueError(f'{self.labels_path}: {pid} 행의 세트·영상 정보가 다릅니다.')
            out[pid] = {c: (r.get(c) or '') for c in COLS}
        return out

    def _load_meta(self):
        path = self.state_dir / 'meta.json'
        if not path.exists():
            return {}
        return dict(json.loads(path.read_text(encoding='utf-8')).get('points', {}))

    def labels_of(self, pid):
        r = self.rows.get(pid)
        return {c: (r[c] if r else '') for c in LABELS}

    def labeled(self, pid, rows=None):
        r = (self.rows if rows is None else rows).get(pid)
        return bool(r and r['certainty'])

    def is_stale(self, pid):
        if not self.labeled(pid) or self.points[pid]['status'] != 'active':
            return False
        r = self.rows[pid]; f = self._fixed(pid)
        return (r['start_seconds'], r['end_seconds']) != (f[3], f[4])

    @staticmethod
    def _snapshot(rows, exclude=None):
        return {pid: tuple(r[c] for c in COLS) for pid, r in rows.items() if r.get('certainty') and pid != exclude}

    def _csv_bytes(self, rows):
        buf = io.StringIO(); w = csv.writer(buf, lineterminator='\n'); w.writerow(COLS)
        for pid in self.order:
            r = rows.get(pid)
            if r and r['certainty']:
                w.writerow([r[c] for c in COLS])          # 라벨이 있는 행은 저장했던 구간 그대로(재검수 판단 근거)
            else:
                w.writerow([*self._fixed(pid), *[''] * len(LABELS)])
        for pid in sorted(rows):                          # 분리·병합으로 대체된 포인트의 라벨: 지우지 않고 보존
            if pid not in self.order and rows[pid]['certainty']:
                w.writerow([rows[pid][c] for c in COLS])
        return ('﻿' + buf.getvalue()).encode('utf-8')

    def _backup(self):
        if self.labels_path.exists():
            d = self.state_dir / 'backups'; d.mkdir(parents=True, exist_ok=True)
            stamp = now_iso().replace(':', '').replace('+', '_')
            shutil.copy2(self.labels_path, d / f'labels_af-{stamp}-{os.getpid()}-{len(list(d.iterdir()))}.csv')

    # ----- views
    def status(self, pid):
        if self.points[pid]['status'] == 'retired':
            return 'retired'
        if self.is_stale(pid):
            return 'stale'
        c = self.labels_of(pid)['certainty']
        if c:
            return {'확실': 'done', '불확실': 'uncertain', '판단불가': 'undecidable'}[c]
        if any(self.labeled(a) for a in self.ancestors(pid)):
            return 'relabel'
        return 'not_started'

    def progress(self):
        """진행률 분모 = 현재 구간 중 제외(자동 제외·사람 제외)가 아닌 포인트. 재검수·재라벨 필요는 검수 완료로 세지 않는다."""
        target = [p for p in self.order if self.points[p]['confidence'] not in NOT_TARGET]
        st = {p: self.status(p) for p in target}
        flags = {p: self.seg_flags(p) for p in self.order}
        by_set = {}
        for pid in target:
            k = self.points[pid]['set_key']; b = by_set.setdefault(k, {'total': 0, 'reviewed': 0})
            b['total'] += 1; b['reviewed'] += st[pid] in ('done', 'uncertain', 'undecidable')
        excluded = [p for p in self.order if self.points[p]['confidence'] == 'excluded']
        retired = [p for p in self.points if self.points[p]['status'] == 'retired']
        vals = list(st.values())
        return {'total': len(target), 'reviewed': sum(s in ('done', 'uncertain', 'undecidable') for s in vals),
                'not_started': vals.count('not_started'), 'done': vals.count('done'), 'uncertain': vals.count('uncertain'),
                'undecidable': vals.count('undecidable'), 'stale': vals.count('stale'), 'relabel': vals.count('relabel'),
                'segment_review': sum(self.segment_status(p, flags[p]) == 'review' for p in target),
                'split_suspect': sum(any(f['code'] == 'SPLIT' for f in flags[p]) and self.segment_status(p, flags[p]) == 'review' for p in self.order),
                'merge_suspect': sum(any(f['code'] == 'MERGE' for f in flags[p]) and self.segment_status(p, flags[p]) == 'review' for p in self.order),
                'by_set': by_set, 'active_points': len(self.order), 'auto_excluded': len(excluded),
                'auto_excluded_labeled': sum(self.labeled(p) for p in excluded),
                'manual_excluded': sum(self.points[p]['confidence'] == 'manual_excluded' for p in self.order),
                'retired': len(retired), 'retired_labeled': sum(self.labeled(p) for p in retired),
                'segment_revision': self.overlay['revision'], 'segments_file': str(self.segments_path),
                'segments_file_exists': self.segments_path.exists(),
                'target_per_set': 50, 'labels_file': str(self.labels_path), 'labels_file_exists': self.labels_path.exists()}

    def _item(self, pid, index):
        p = self.points[pid]; fl = self.seg_flags(pid) if p['status'] == 'active' else []
        return {'point_id': pid, 'set_key': p['set_key'], 'index': index, 'state': self.status(pid),
                'start_seconds': p['start_seconds'], 'end_seconds': p['end_seconds'], 'play_seconds': p['play_seconds'],
                'confidence': p['confidence'], 'origin': p['origin'], 'segment_status': self.segment_status(pid, fl) if p['status'] == 'active' else 'retired',
                'flags': sorted({f['code'] for f in fl if f['level'] == 'strong'})}

    def list_points(self):
        items = [self._item(pid, i + 1) for i, pid in enumerate(self.order)]
        retired = sorted((p for p in self.points if self.points[p]['status'] == 'retired'), key=lambda p: (self.points[p]['set_key'], self.points[p]['start_seconds']))
        return items + [self._item(pid, None) for pid in retired]

    def require(self, pid):
        if not isinstance(pid, str) or pid not in self.points:
            raise KeyError(pid)

    def video_path(self, key):
        if key not in self.videos:
            raise KeyError(key)
        return self.videos[key]['path']

    def detail(self, pid):
        self.require(pid); p = self.points[pid]; r = self.labels_of(pid); active = p['status'] == 'active'
        i = self.order.index(pid) if active else None
        prev, nxt = self.neighbors(pid) if active else (None, None)
        nb = lambda q: {'point_id': q, 'start_seconds': self.points[q]['start_seconds'], 'end_seconds': self.points[q]['end_seconds']} if q else None
        flags = self.seg_flags(pid) if active else []
        row = self.rows.get(pid)
        return {'point_id': pid, 'set_key': p['set_key'], 'set_no': int(p['set_key'][1]), 'index': (i + 1) if active else None, 'total': len(self.order),
                'video_url': f'/af-video/{p["set_key"]}', 'video_file': self.videos[p['set_key']]['filename'],
                'video_duration': self.durations.get(p['set_key']),
                'start_seconds': p['start_seconds'], 'end_seconds': p['end_seconds'], 'play_seconds': p['play_seconds'],
                'post_end_seconds': p['post_end_seconds'], 'confidence': p['confidence'], 'segment_reasons': p['reasons'],
                'auto_start_seconds': p['auto_start_seconds'], 'auto_end_seconds': p['auto_end_seconds'],
                'origin': p['origin'], 'parents': p['parents'], 'children': p['children'], 'segment_state': p['status'],
                'segment_status': self.segment_status(pid, flags) if active else 'retired', 'segment_flags': flags,
                'segment_revision': self.overlay['revision'], 'neighbors': {'prev': nb(prev), 'next': nb(nxt)},
                'label_range': [float(row['start_seconds']), float(row['end_seconds'])] if row and row['certainty'] else None,
                'relabel_from': [a for a in self.ancestors(pid) if self.labeled(a)],
                'state': self.status(pid), 'revision': self.meta.get(pid, {}).get('revision', 0), 'saved_at': r.get('saved_at') or None,
                'labels': {k: r[k] for k in INPUT_KEYS}, 'end_phase': r['end_phase'], 'warnings': consistency_warnings(r) if r['certainty'] else [],
                'prev': (self.order[i - 1] if i > 0 else None) if active else None,
                'next': (self.order[i + 1] if i + 1 < len(self.order) else None) if active else None}

    # ----- save
    def validate(self, body):
        def pick(key, allowed, name, required=False):
            v = body.get(key) or ''
            if not isinstance(v, str) or v not in allowed:
                raise ValidationError(f'{name} 값이 올바르지 않습니다: {v!r}')
            if required and not v:
                raise ValidationError(f'{name}을(를) 선택하세요(모르면 판단불가).')
            return v
        row = {'server': pick('server', ('', *SIDES3), '서브 선수', True),
               'point_winner': pick('point_winner', ('', *SIDES3), '득점 선수', True),
               'finish_type': pick('finish_type', ('', *FINISHES), '종료 방식', True),
               'certainty': pick('certainty', ('', *CERTAINTY), '정답 확실성', True),
               'out_display': pick('out_display', OUT_DISPLAY, 'OUT 표시'),
               'return_type': pick('return_type', RETURN_TYPES, '서브 리턴 유형'),
               'last_hitter': pick('last_hitter', LAST_HITTER, '마지막 타구 선수'),
               'segment_issue': pick('segment_issue', SEGMENT_ISSUES, '영상 구간 문제'),
               'reviewer': clean_text(body.get('reviewer'), '검수자', 40, multiline=False),
               'note': clean_text(body.get('note'), '검수 메모', MAX_NOTE, multiline=False)}
        if row['certainty'] == '확실':
            unknown = [n for k, n in (('server', '서브 선수'), ('point_winner', '득점 선수'), ('finish_type', '종료 방식')) if row[k] == '판단불가']
            if unknown:
                raise ValidationError(f'{", ".join(unknown)}이(가) 판단불가이면 확실로 저장할 수 없습니다(불확실 또는 판단불가로 저장).')
        row['end_phase'] = end_phase(row['finish_type'])
        return row

    def _write_meta(self):
        atomic_write_bytes(self.state_dir / 'meta.json', json.dumps({'labels_file': str(self.labels_path), 'points': self.meta},
                                                                    ensure_ascii=False, indent=2).encode('utf-8'))

    def save(self, pid, body):
        self.require(pid); only_keys(body, SAVE_KEYS)
        if body.get('point_id') != pid:
            raise ValidationError(f'요청 본문의 포인트 ID({body.get("point_id")!r})가 저장 주소의 포인트 ID({pid})와 다릅니다. 저장하지 않았습니다.')
        if type(body.get('base_revision')) is not int:
            raise ValidationError('base_revision(정수)이 필요합니다.')
        row = self.validate(body)
        with self.lock:
            if self.points[pid]['status'] != 'active':
                raise ConflictError(f'{pid} 는 분리·병합으로 대체된 구간입니다({", ".join(self.points[pid]["children"])}). 새 포인트에서 라벨을 기록하세요.')
            if body['base_revision'] != self.meta.get(pid, {}).get('revision', 0):
                raise ConflictError('다른 창에서 먼저 저장되었습니다. 새로고침한 뒤 다시 확인하세요.')
            current = self._load_labels()
            if self._snapshot(current, pid) != self._snapshot(self.rows, pid):
                raise ConflictError('labels_af.csv 가 이 화면 밖에서 수정되었습니다. 서버를 다시 시작해 최신 내용을 불러오세요.')
            row['saved_at'] = now_iso()
            full = {**dict(zip(FIXED, self._fixed(pid))), **row}
            new_rows = {**current, pid: full}
            self._backup()
            atomic_write_bytes(self.labels_path, self._csv_bytes(new_rows))
            # 읽기 확인: 실제 파일에서 이 포인트 행이 요청 값·현재 구간과 같고, 다른 라벨 행은 그대로인지
            check = self._load_labels()
            if check.get(pid) != full or self._snapshot(check, pid) != self._snapshot(current, pid):
                raise OSError('저장 후 다시 읽은 파일 내용이 요청과 다릅니다. 백업을 확인하세요.')
            self.rows = check
            self.meta[pid] = {'revision': self.meta.get(pid, {}).get('revision', 0) + 1, 'saved_at': row['saved_at']}
            self._write_meta()
            with open(self.state_dir / 'history.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps({'at': row['saved_at'], 'point_id': pid, 'revision': self.meta[pid]['revision'],
                                    'segment': [full['start_seconds'], full['end_seconds']], 'segment_revision': self.overlay['revision'], **row},
                                   ensure_ascii=False) + '\n')
                f.flush(); os.fsync(f.fileno())
        out = self.detail(pid)
        out['saved_point_id'] = pid
        return out

    # ----- 구간 수정 (분리·병합·시간 조정·확인/제외)
    def _num(self, body, key, name):
        v = body.get(key)
        if not _finite(v):
            raise ValidationError(f'{name}(초, 숫자)이 필요합니다.')
        return round(float(v), 3)

    def _check_range(self, set_key, s, e, ignore):
        if s < 0:
            raise ValidationError('시작 시각은 0초 이상이어야 합니다.')
        if e - s < MIN_SEG:
            raise ValidationError(f'구간 길이는 {MIN_SEG}초 이상이어야 합니다(시작 {s:.3f} · 끝 {e:.3f}).')
        dur = self.durations.get(set_key)
        if dur and e > dur + 0.05:
            raise ValidationError(f'끝 시각이 영상 길이({dur:.3f}초)를 넘습니다.')
        for q in self.order:
            Q = self.points[q]
            if q in ignore or Q['set_key'] != set_key:
                continue
            if Q['start_seconds'] < e - 1e-6 and s < Q['end_seconds'] - 1e-6:
                raise ValidationError(f'{q}({_clock(Q["start_seconds"])}–{_clock(Q["end_seconds"])}) 구간과 겹칩니다. '
                                      f'같은 포인트면 병합을, 아니면 {q}의 경계를 먼저 조정하세요.')

    def _post_end(self, set_key, e, ignore):
        nxt = [self.points[q]['start_seconds'] for q in self.order
               if q not in ignore and self.points[q]['set_key'] == set_key and self.points[q]['start_seconds'] >= e - 1e-6]
        cap = min(nxt) if nxt else (self.durations.get(set_key) or e + POST_MAX)
        return round(max(e, min(e + POST_MAX, cap)), 3)

    def _new_ids(self, pid, n):
        base = id_base(pid); out = []
        for suf in _suffixes():
            cand = base + suf
            if cand not in self.points and cand not in out:
                out.append(cand)
                if len(out) == n:
                    return out
        raise ConflictError('새 포인트 ID를 만들 수 없습니다.')

    def segment_op(self, op, pid, body):
        if op not in SEG_OPS:
            raise KeyError(op)
        extra = {'adjust': {'start_seconds', 'end_seconds'}, 'split': {'at_seconds'}, 'merge': {'with_point_id'}, 'status': {'action'}}[op]
        only_keys(body, {'point_id', 'segment_revision', 'reason'} | extra)
        self.require(pid)
        if body.get('point_id') != pid:
            raise ValidationError(f'요청 본문의 포인트 ID({body.get("point_id")!r})가 주소의 포인트 ID({pid})와 다릅니다. 구간을 바꾸지 않았습니다.')
        if type(body.get('segment_revision')) is not int:
            raise ValidationError('segment_revision(정수)이 필요합니다.')
        reason = clean_text(body.get('reason'), '사유', 300, multiline=False)
        with self.lock:
            if body['segment_revision'] != self.overlay['revision']:
                raise ConflictError('구간이 다른 창에서 먼저 수정되었습니다. 새로고침한 뒤 다시 확인하세요.')
            p = self.points[pid]
            if p['status'] != 'active':
                raise ConflictError(f'{pid} 는 이미 분리·병합으로 대체된 구간입니다.')
            rec = lambda q: json.loads(json.dumps({k: self.points[q][k] for k in REC_KEYS}))
            new = lambda **kw: {'reasons': [], 'children': [], 'status': 'active', 'confidence': 'manual',
                                'auto_start_seconds': None, 'auto_end_seconds': None, **kw}
            created, retired, adjusted = [], [], []
            if op == 'adjust':
                s, e = self._num(body, 'start_seconds', '시작 시각'), self._num(body, 'end_seconds', '끝 시각')
                if (s, e) == (p['start_seconds'], p['end_seconds']):
                    raise ValidationError('시작·끝 시각이 현재와 같습니다(변경 없음).')
                self._check_range(p['set_key'], s, e, {pid})
                r = rec(pid)
                r.update(start_seconds=s, end_seconds=e, post_end_seconds=self._post_end(p['set_key'], e, {pid}),
                         origin='adjusted' if r['origin'] == 'auto' else r['origin'],
                         confidence='manual_excluded' if r['confidence'] == 'manual_excluded' else 'manual')
                recs = [r]; adjusted = [pid]; focus = pid
            elif op == 'split':
                t = self._num(body, 'at_seconds', '분리 시각')
                if not (p['start_seconds'] + MIN_SEG <= t <= p['end_seconds'] - MIN_SEG):
                    raise ValidationError(f'분리 시각은 {_clock(p["start_seconds"] + MIN_SEG)} ~ {_clock(p["end_seconds"] - MIN_SEG)} 사이여야 합니다'
                                          f'(두 구간 모두 {MIN_SEG}초 이상).')
                a_id, b_id = self._new_ids(pid, 2)
                A = new(point_id=a_id, set_key=p['set_key'], start_seconds=p['start_seconds'], end_seconds=t, post_end_seconds=t,
                        origin='split', parents=[pid])
                B = new(point_id=b_id, set_key=p['set_key'], start_seconds=t, end_seconds=p['end_seconds'],
                        post_end_seconds=p['post_end_seconds'], origin='split', parents=[pid])
                old = rec(pid); old.update(status='retired', children=[a_id, b_id])
                recs = [old, A, B]; created = [a_id, b_id]; retired = [pid]; focus = a_id
            elif op == 'merge':
                other = body.get('with_point_id')
                if not isinstance(other, str) or other not in self.points:
                    raise ValidationError('병합할 상대 포인트 ID(with_point_id)가 올바르지 않습니다.')
                if other not in self.neighbors(pid):
                    raise ValidationError(f'{other} 는 {pid} 와 같은 세트에서 바로 이웃한 구간이 아닙니다(이웃 구간끼리만 병합).')
                a, b = sorted([pid, other], key=lambda q: self.points[q]['start_seconds'])
                (m_id,) = self._new_ids(a, 1)
                M = new(point_id=m_id, set_key=p['set_key'], start_seconds=self.points[a]['start_seconds'], end_seconds=self.points[b]['end_seconds'],
                        post_end_seconds=self.points[b]['post_end_seconds'], origin='merge', parents=[a, b])
                ra, rb = rec(a), rec(b)
                ra.update(status='retired', children=[m_id]); rb.update(status='retired', children=[m_id])
                recs = [ra, rb, M]; created = [m_id]; retired = [a, b]; focus = m_id
            else:
                action = body.get('action')
                if action not in SEG_ACTIONS:
                    raise ValidationError(f'구간 상태 변경 값이 올바르지 않습니다: {action!r}')
                c = p['confidence']
                to = {'confirm': 'manual', 'exclude': 'manual_excluded', 'include': 'manual'}[action]
                if action == 'confirm' and c in NOT_TARGET:
                    raise ValidationError('제외된 구간입니다. 포인트가 맞으면 "포인트로 포함"을 쓰세요.')
                if action == 'include' and c not in NOT_TARGET:
                    raise ValidationError('제외된 구간이 아닙니다.')
                if c == to:
                    raise ValidationError('이미 같은 상태입니다(변경 없음).')
                r = rec(pid); r['confidence'] = to
                recs = [r]; adjusted = []; focus = pid
            ov = json.loads(json.dumps(self.overlay))
            for r in recs:
                ov['points'][r['point_id']] = r
            ov['revision'] += 1; ov['updated_at'] = now_iso()
            try:
                pts, order = self._effective(ov)
            except ValueError as error:
                raise ValidationError(str(error))
            if len(set(pts)) != len(self.base) + len([k for k in ov['points'] if k not in self.base]):
                raise ConflictError('포인트 ID 중복이 생깁니다. 저장하지 않았습니다.')
            data = (json.dumps(ov, ensure_ascii=False, indent=1) + '\n').encode('utf-8')
            if self.segments_path.exists():
                d = self.segments_path.parent / 'backups'; d.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.segments_path, d / f'segments_af-r{self.overlay["revision"]}-{now_iso().replace(":", "").replace("+", "_")}.json')
            atomic_write_bytes(self.segments_path, data)
            if json.loads(self.segments_path.read_text(encoding='utf-8')) != ov:
                raise OSError('구간 메타데이터를 쓴 뒤 다시 읽은 내용이 다릅니다. 백업을 확인하세요.')
            before = {q: rec(q) for q in [r['point_id'] for r in recs] if q in self.points}
            self.overlay = ov; self.points, self.order = pts, order
            entry = {'at': ov['updated_at'], 'op': op, 'segment_revision': ov['revision'], 'point_id': pid, 'reason': reason,
                     'input': {k: body[k] for k in sorted(extra) if k in body}, 'created': created, 'retired': retired, 'adjusted': adjusted,
                     'before': before, 'after': {r['point_id']: r for r in recs}}
            with open(self.segments_path.parent / 'segment_history.jsonl', 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n'); f.flush(); os.fsync(f.fileno())
        return {'op': op, 'point_id': pid, 'segment_revision': ov['revision'], 'created': created, 'retired': retired, 'adjusted': adjusted,
                'stale_labels': [q for q in adjusted if self.is_stale(q)], 'retired_labels': [q for q in retired if self.labeled(q)],
                'focus': focus, 'progress': self.progress()}
