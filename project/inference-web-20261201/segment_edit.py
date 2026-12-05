"""전체 경기 분석의 포인트 구간 사용자 수정(작업 폴더 안에서만, 원본 영상·자동 분할 결과·정답 라벨은 수정하지 않음).

- 자동 분할 원본: <job>/segments.json (쓰지 않음)
- 사용자 수정: <job>/segments_user.json = {revision, points: {pid: {...}}, history: [...]} — 덮어쓰기 전 내용을 history 에 남긴다.
- 포인트 상태: active(분석 대상) / deleted(사용자 삭제) / excluded(자동 분할 규칙이 리플레이 등으로 제외 — 사용자가 'restore' 로 포함 가능)
- origin: auto(자동 분할 그대로) / auto_adjusted(자동 구간을 사용자가 시간 수정) / user_added(사용자 추가, ID U001…)
- 포인트별 분석 결과: <job>/point_results/<pid>.json (분석할 때 쓴 구간·수정 revision 기록). 구간을 바꾸면 그 포인트 결과는 'stale' 로 표시.
"""
from __future__ import annotations
import json, threading, time
from pathlib import Path

MIN_LEN = 1.0
_LOCKS = {}


class EditError(ValueError):
    def __init__(self, msg, code=400): super().__init__(msg); self.code = code


class MatchSegments:
    def __init__(self, work):
        self.w = Path(work); self.lock = _LOCKS.setdefault(str(self.w), threading.RLock())
        seg = json.loads((self.w / 'segments.json').read_text()); self.dur = seg['duration']; self.fps_hint = None
        self.auto = {p['point_id']: p for p in seg['points']}
        up = self.w / 'segments_user.json'
        self.user = json.loads(up.read_text()) if up.exists() else {'revision': 0, 'points': {}, 'history': []}

    def _save(self):
        p = self.w / 'segments_user.json'; t = p.with_suffix('.tmp'); t.write_text(json.dumps(self.user, ensure_ascii=False, indent=1)); t.replace(p)

    def effective(self):
        out = {}
        for pid, p in self.auto.items():
            out[pid] = {'point_id': pid, 'start_seconds': p['start_seconds'], 'end_seconds': p['end_seconds'], 'post_end_seconds': p.get('post_end_seconds', p['end_seconds']),
                        'confidence': p['confidence'], 'segment_notes': p.get('reasons', []), 'origin': 'auto',
                        'state': 'excluded' if p['confidence'] == 'excluded' else 'active', 'auto_seconds': [p['start_seconds'], p['end_seconds']], 'frame_window': p.get('frame_window')}
        for pid, u in self.user['points'].items():
            out[pid] = {**out.get(pid, {}), **u}
        for pid, r in out.items():
            rp = self.w / 'point_results' / f'{pid}.json'
            if rp.exists():
                res = json.loads(rp.read_text()); r['result'] = res
                r['result_stale'] = [res['segment'][0], res['segment'][1]] != [r['start_seconds'], r['end_seconds']]
        return dict(sorted(out.items(), key=lambda kv: kv[1]['start_seconds']))

    def _check(self, pid, s, e):
        if not all(isinstance(x, (int, float)) for x in (s, e)): raise EditError('시작·종료(초)는 숫자여야 합니다.')
        if s < 0 or e > self.dur + 0.05 or e - s < MIN_LEN: raise EditError(f'구간은 0–{self.dur:.1f}초 안, 길이 {MIN_LEN}초 이상이어야 합니다.')
        for q, r in self.effective().items():
            if q != pid and r['state'] == 'active' and r['start_seconds'] < e - 1e-6 and s < r['end_seconds'] - 1e-6:
                raise EditError(f'{q}({r["start_seconds"]:.1f}–{r["end_seconds"]:.1f}초)와 겹칩니다. 먼저 그 구간을 고치거나 삭제하세요.', 409)

    def edit(self, body):
        op = body.get('op'); base = body.get('revision')
        with self.lock:
            if base != self.user['revision']: raise EditError('다른 화면에서 먼저 수정되었습니다. 새로고침하세요.', 409)
            eff = self.effective(); pid = body.get('point_id')
            if op in ('adjust', 'delete', 'restore') and pid not in eff: raise EditError('없는 포인트입니다.', 404)
            before = eff.get(pid)
            if op == 'adjust':
                s, e = body.get('start_seconds'), body.get('end_seconds'); self._check(pid, s, e)
                rec = {'start_seconds': round(float(s), 3), 'end_seconds': round(float(e), 3), 'post_end_seconds': round(min(self.dur, float(e) + 3.0), 3),
                       'origin': 'user_added' if before['origin'] == 'user_added' else 'auto_adjusted', 'frame_window': None}
            elif op == 'delete': rec = {'state': 'deleted'}
            elif op == 'restore':
                self._check(pid, before['start_seconds'], before['end_seconds']); rec = {'state': 'active'}
            elif op == 'add':
                s, e = body.get('start_seconds'), body.get('end_seconds'); self._check(None, s, e)
                n = 1 + sum(1 for q in eff if q.startswith('U')); pid = f'U{n:03d}'
                rec = {'point_id': pid, 'start_seconds': round(float(s), 3), 'end_seconds': round(float(e), 3), 'post_end_seconds': round(min(self.dur, float(e) + 3.0), 3),
                       'confidence': 'user', 'segment_notes': [], 'origin': 'user_added', 'state': 'active', 'auto_seconds': None, 'frame_window': None}
            else: raise EditError(f'알 수 없는 작업: {op}')
            self.user['points'][pid] = {**self.user['points'].get(pid, {}), **rec}; self.user['revision'] += 1
            self.user['history'].append({'at': time.strftime('%F %T'), 'op': op, 'point_id': pid, 'revision': self.user['revision'],
                                         'before': {k: before.get(k) for k in ('start_seconds', 'end_seconds', 'state', 'origin')} if before else None, 'after': rec})
            self._save(); return {'point_id': pid, 'revision': self.user['revision']}

    def targets(self, ids):
        eff = self.effective(); act = {k: v for k, v in eff.items() if v['state'] == 'active'}
        if ids == 'all': return list(act.values())
        if not isinstance(ids, list) or not ids: raise EditError('분석할 포인트를 고르세요.')
        bad = [i for i in ids if i not in act]
        if bad: raise EditError(f'분석할 수 없는 포인트(삭제·제외·없음): {bad[:5]}')
        return [act[i] for i in ids]
