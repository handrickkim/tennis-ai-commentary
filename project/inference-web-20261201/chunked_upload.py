"""대용량(전체 경기) 영상 청크 업로드 저장소. 표준 라이브러리만. 파일 전체를 메모리에 올리지 않고 청크를 디스크에 바로 쓴다.

세션 폴더: <uploads_dir>/<sid>/{session.json, data.part}
- create: 파일명·크기·청크 크기 → 형식·크기 상한·디스크 여유(크기 + 보존 여유)·동시 세션 수·진행 중 총량 검사 후 세션 생성
- put_chunk(i): 본문을 1 MB 단위로 받아 offset = i × chunk 위치에 기록. 길이(마지막 청크만 짧음)·SHA-256(X-Chunk-SHA256) 확인 후 완료 표시.
               같은 청크를 다시 보내면 덮어쓴다(재전송). 실패하면 그 청크만 미완료로 남는다.
- status: 받은 청크 목록 → 브라우저가 빠진 청크만 다시 보낸다(재개)
- complete: 전 청크·크기 확인 → 전체 SHA-256 계산(스트리밍) → data.part 를 최종 파일로 이름 변경
- cancel: 세션 폴더 삭제
- cleanup: 마지막 활동 후 ttl 시간이 지난 미완료 세션 삭제(서버 시작 시 + 주기적으로)
"""
from __future__ import annotations
import hashlib, json, os, re, shutil, threading, time, uuid
from pathlib import Path

EXTS = ('.mp4', '.webm', '.mov', '.m4v', '.mkv')


class UploadError(ValueError):
    def __init__(self, msg, code=400): super().__init__(msg); self.code = code


class UploadStore:
    def __init__(self, root, cfg):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True); self.cfg = cfg; self.lock = threading.RLock()

    def _dir(self, sid):
        if not re.fullmatch(r'[0-9a-f]{16}', sid or ''): raise UploadError('세션 ID 형식 오류', 404)
        d = self.root / sid
        if not (d / 'session.json').exists(): raise UploadError('없거나 만료된 업로드 세션입니다.', 404)
        return d

    def _load(self, sid): return json.loads((self._dir(sid) / 'session.json').read_text())

    def _save(self, s):
        p = self.root / s['id'] / 'session.json'; tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(s)); os.replace(tmp, p)

    def active(self):
        out = []
        for d in self.root.iterdir():
            f = d / 'session.json'
            if f.exists():
                try: s = json.loads(f.read_text())
                except ValueError: continue
                if s['state'] == 'uploading': out.append(s)
        return out

    def create(self, name, size, chunk=None):
        c = self.cfg; name = Path(str(name)).name[:200]; ext = Path(name).suffix.lower(); chunk = int(chunk or c['chunk_bytes'])
        if ext not in EXTS: raise UploadError(f'지원하지 않는 파일 형식입니다({ext}).', 415)
        if not isinstance(size, int) or size <= 0: raise UploadError('파일 크기가 올바르지 않습니다.')
        if size > c['match_max_bytes']: raise UploadError(f'파일이 상한({c["match_max_bytes"] / 2 ** 30:.1f} GB)을 넘습니다.', 413)
        if chunk != c['chunk_bytes']: raise UploadError(f'청크 크기는 {c["chunk_bytes"]} 바이트여야 합니다.')
        with self.lock:
            self.cleanup(); act = self.active()
            if len(act) >= c['max_upload_sessions']: raise UploadError(f'동시 업로드는 {c["max_upload_sessions"]}개까지입니다.', 429)
            pend = sum(s['size'] for s in act)
            if pend + size > c['max_pending_bytes']: raise UploadError('진행 중인 업로드 총량 상한을 넘습니다.', 413)
            free = shutil.disk_usage(self.root).free
            if free - size < c['disk_reserve_gb'] * 2 ** 30: raise UploadError(f'디스크 여유 공간이 부족합니다(여유 {free / 2 ** 30:.0f} GB, 보존 {c["disk_reserve_gb"]} GB).', 507)
            sid = uuid.uuid4().hex[:16]; d = self.root / sid; d.mkdir()
            with open(d / 'data.part', 'wb') as f: f.truncate(size)   # 희소 파일(실제 디스크는 쓴 만큼만 사용)
            n = -(-size // chunk)
            s = {'id': sid, 'name': name, 'ext': ext, 'size': size, 'chunk': chunk, 'n_chunks': n, 'received': [], 'chunk_sha256': {}, 'state': 'uploading',
                 'created': time.time(), 'touched': time.time()}
            self._save(s); return self.public(s)

    @staticmethod
    def public(s):
        return {k: s[k] for k in ('id', 'name', 'size', 'chunk', 'n_chunks', 'state')} | {'received': sorted(s['received']), 'missing': [i for i in range(s['n_chunks']) if i not in set(s['received'])],
                                                                                       'final_path': s.get('final_name'), 'sha256': s.get('sha256')}

    def status(self, sid): return self.public(self._load(sid))

    def put_chunk(self, sid, i, length, rfile, sha_hex):
        s = self._load(sid)
        if s['state'] != 'uploading': raise UploadError('이미 완료·취소된 세션입니다.', 409)
        if not (0 <= i < s['n_chunks']): raise UploadError('청크 번호 범위 밖입니다.')
        want = min(s['chunk'], s['size'] - i * s['chunk'])
        if length != want: raise UploadError(f'청크 {i} 길이 {length} ≠ 예상 {want}.')
        if not re.fullmatch(r'[0-9a-f]{64}', sha_hex or ''): raise UploadError('X-Chunk-SHA256 헤더(64자리 16진수)가 필요합니다.')
        h = hashlib.sha256(); left = length; buf = bytearray()
        with open(self._dir(sid) / 'data.part', 'r+b') as f:
            f.seek(i * s['chunk'])
            while left > 0:
                b = rfile.read(min(1 << 20, left))
                if not b: break
                h.update(b); f.write(b); left -= len(b)
        if left: raise UploadError(f'청크 {i} 전송이 중간에 끊겼습니다. 다시 보내세요.')
        if h.hexdigest() != sha_hex: raise UploadError(f'청크 {i} SHA-256 불일치(전송 오류). 다시 보내세요.', 422)
        with self.lock:
            s = self._load(sid)
            if i not in s['received']: s['received'].append(i)
            s['chunk_sha256'][str(i)] = sha_hex; s['touched'] = time.time(); self._save(s)
        return {'chunk': i, 'received': len(s['received']), 'n_chunks': s['n_chunks']}

    def complete(self, sid, dest_dir):
        with self.lock:
            s = self._load(sid)
            if s['state'] == 'complete': return self.public(s)
            miss = [i for i in range(s['n_chunks']) if i not in set(s['received'])]
            if miss: raise UploadError(f'받지 못한 청크 {len(miss)}개: {miss[:10]}', 409)
            part = self._dir(sid) / 'data.part'
            if part.stat().st_size != s['size']: raise UploadError('복원된 파일 크기가 다릅니다.', 422)
            h = hashlib.sha256(); hc = []
            with open(part, 'rb') as f:   # 전체 SHA-256 + 청크별 SHA-256 재확인(스트리밍)
                for i in range(s['n_chunks']):
                    b = f.read(s['chunk']); h.update(b); hc.append(hashlib.sha256(b).hexdigest())
            bad = [i for i, x in enumerate(hc) if x != s['chunk_sha256'].get(str(i))]
            if bad: raise UploadError(f'복원 후 청크 검사 불일치 {bad[:10]}', 422)
            dest_dir = Path(dest_dir); dest_dir.mkdir(parents=True, exist_ok=True); final = dest_dir / f'{sid}{s["ext"]}'
            os.replace(part, final); s.update(state='complete', sha256=h.hexdigest(), final_name=str(final), touched=time.time()); self._save(s)
            return self.public(s)

    def cancel(self, sid):
        d = self._dir(sid)
        with self.lock: shutil.rmtree(d)
        return {'id': sid, 'state': 'cancelled'}

    def cleanup(self):
        ttl = self.cfg['upload_ttl_hours'] * 3600; now = time.time(); gone = []
        for d in list(self.root.iterdir()):
            f = d / 'session.json'
            try: s = json.loads(f.read_text()) if f.exists() else None
            except ValueError: s = None
            if s is None or (s['state'] == 'uploading' and now - s['touched'] > ttl):
                shutil.rmtree(d, ignore_errors=True); gone.append(d.name)
        return gone
