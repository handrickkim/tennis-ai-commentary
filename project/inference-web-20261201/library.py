"""서버에 이미 있는 영상 선택(승인된 폴더만, 읽기 전용, 복사 없음).

- 목록에는 불투명 ID(상대 경로의 SHA-256 앞 16자리)만 주고, 선택도 ID로만 받는다 → 경로 문자열을 입력으로 받지 않음(경로 탐색 차단).
- 승인된 루트(config allowed_video_roots, 프로젝트 기준 상대 경로) 아래의 일반 파일만. 경로의 어느 부분이라도 심볼릭 링크이면 제외.
  realpath 가 승인 루트 realpath 안에 있어야 한다. 제외 하위 경로(config excluded_video_paths)와 학습·평가 데이터 폴더는 목록에서 뺀다.
- 길이·해상도는 OpenCV 메타데이터만 읽는다(디코딩 없음), 결과는 메모리에 캐시.
"""
from __future__ import annotations
import hashlib, os
from pathlib import Path

EXTS = ('.mp4', '.webm', '.mov', '.m4v', '.mkv')
ALWAYS_EXCLUDED = ('experiments', 'datasets', 'pool', 'clips', 'frames', 'protocol', 'sealed', 'output_clips')   # 학습·val-B·test-B·정답이 있는 폴더 이름


class Library:
    def __init__(self, project, roots, excluded=()):
        self.project = Path(project).resolve(); self.roots = []; self.excluded = [(self.project / e).resolve() for e in excluded]; self._cache = {}
        for r in roots:
            p = self.project / r
            if any(part in ALWAYS_EXCLUDED for part in Path(r).parts): raise ValueError(f'허용할 수 없는 루트: {r}')
            if p.is_dir() and not p.is_symlink(): self.roots.append(p.resolve())

    def _safe(self, p):
        p = Path(p)
        if not p.is_file() or p.suffix.lower() not in EXTS: return False
        cur = p
        while cur != self.project and cur != cur.parent:   # 경로 구성 요소 중 심볼릭 링크 금지
            if cur.is_symlink(): return False
            cur = cur.parent
        rp = p.resolve()
        if not any(str(rp).startswith(str(r) + os.sep) for r in self.roots): return False
        if any(str(rp).startswith(str(e) + os.sep) or rp == e for e in self.excluded): return False
        if any(part in ALWAYS_EXCLUDED for part in rp.relative_to(self.project).parts): return False
        return True

    def _meta(self, p):
        st = p.stat(); key = (str(p), st.st_size, st.st_mtime)
        if key not in self._cache:
            import cv2
            c = cv2.VideoCapture(str(p)); n = c.get(cv2.CAP_PROP_FRAME_COUNT); fps = c.get(cv2.CAP_PROP_FPS); w = c.get(cv2.CAP_PROP_FRAME_WIDTH); h = c.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cc = int(c.get(cv2.CAP_PROP_FOURCC)); c.release()
            self._cache[key] = {'duration': round(n / fps, 1) if fps else None, 'fps': round(fps, 2) if fps else None, 'width': int(w), 'height': int(h),
                                'fourcc': ''.join(chr((cc >> 8 * i) & 0xFF) for i in range(4)).strip('\x00 ')}
        return self._cache[key]

    def items(self):
        out = {}
        for r in self.roots:
            for dirpath, dirnames, files in os.walk(r, followlinks=False):
                dirnames[:] = [d for d in dirnames if not Path(dirpath, d).is_symlink() and d not in ALWAYS_EXCLUDED]
                for f in files:
                    p = Path(dirpath, f)
                    if self._safe(p):
                        rel = str(p.relative_to(self.project)); vid = hashlib.sha256(rel.encode()).hexdigest()[:16]
                        out[vid] = {'id': vid, 'name': rel, 'bytes': p.stat().st_size, 'path': p}
        return out

    def listing(self):
        return [{'id': v['id'], 'name': v['name'], 'size_mb': round(v['bytes'] / 2 ** 20, 1), **self._meta(v['path'])} for v in sorted(self.items().values(), key=lambda x: x['name'])]

    def get(self, vid):
        it = self.items().get(vid)
        if not it or not self._safe(it['path']): raise KeyError(vid)
        return it
