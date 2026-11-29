"""원격 ZIP(구글 드라이브 output_clips.zip, 62GB)에서 전체를 받지 않고 HTTP Range 로 목록과 필요한 파일만 꺼낸다.
python remote_zip.py list  → ../meta/clips_zip_index.json
python remote_zip.py get <이름목록.txt> <저장폴더>"""
import json, struct, sys, urllib.request, zlib
from pathlib import Path

URL = ('https://drive.usercontent.google.com/download?id=1tGdYvJxKKLIMByrNj_5D56cr-n_u1Syc'
       '&export=download&confirm=t&uuid=5697cb7f-1181-4b7e-ab51-5587eaa033b6')
HERE = Path(__file__).resolve().parent


def rng(a, b):
    with urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={a}-{b}'}), timeout=120) as r:
        assert r.status == 206, r.status
        total = int(r.headers['Content-Range'].split('/')[-1]); return r.read(), total


def central_directory():
    _, total = rng(0, 0)
    tail, _ = rng(total - 65536, total - 1)
    i = tail.rfind(b'PK\x05\x06'); assert i >= 0
    n, cd_size, cd_off = struct.unpack('<HII', tail[i + 10:i + 20])
    j = tail.rfind(b'PK\x06\x06')  # zip64 EOCD
    if j >= 0:
        n, cd_size, cd_off = struct.unpack('<QQQ', tail[j + 32:j + 56])
    cd, _ = rng(cd_off, cd_off + cd_size - 1)
    out, p = [], 0
    while p < len(cd) and cd[p:p + 4] == b'PK\x01\x02':
        meth, = struct.unpack('<H', cd[p + 10:p + 12]); crc, csize, usize = struct.unpack('<III', cd[p + 16:p + 28])
        nl, el, kl = struct.unpack('<HHH', cd[p + 28:p + 34]); loff, = struct.unpack('<I', cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nl].decode('utf8', 'replace'); ex = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q + 4 <= len(ex):  # zip64 extra
            hid, hl = struct.unpack('<HH', ex[q:q + 4]); body = ex[q + 4:q + 4 + hl]
            if hid == 1:
                vals = list(struct.unpack('<' + 'Q' * (hl // 8), body[:hl // 8 * 8])); k = 0
                if usize == 0xFFFFFFFF: usize = vals[k]; k += 1
                if csize == 0xFFFFFFFF: csize = vals[k]; k += 1
                if loff == 0xFFFFFFFF: loff = vals[k]
            q += 4 + hl
        out.append({'name': name, 'method': meth, 'crc32': crc, 'csize': csize, 'usize': usize, 'offset': loff})
        p += 46 + nl + el + kl
    return {'total_bytes': total, 'entries_declared': n, 'entries': out}


def get(entry, dest):
    h, _ = rng(entry['offset'], entry['offset'] + 29)
    assert h[:4] == b'PK\x03\x04'; nl, el = struct.unpack('<HH', h[26:30])
    s = entry['offset'] + 30 + nl + el
    data, _ = rng(s, s + entry['csize'] - 1)
    if entry['method'] == 8: data = zlib.decompress(data, -15)
    elif entry['method'] != 0: raise ValueError(entry['method'])
    assert zlib.crc32(data) & 0xFFFFFFFF == entry['crc32'], 'CRC 불일치'
    dest.write_bytes(data); return len(data)


if __name__ == '__main__':
    idx = HERE.parent / 'meta' / 'clips_zip_index.json'
    if sys.argv[1] == 'list':
        idx.parent.mkdir(exist_ok=True); d = central_directory(); json.dump(d, open(idx, 'w'), ensure_ascii=False)
        print('total', d['total_bytes'], 'declared', d['entries_declared'], 'parsed', len(d['entries']))
    else:
        ents = {e['name']: e for e in json.load(open(idx))['entries']}
        out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
        for nm in Path(sys.argv[2]).read_text().split():
            n = get(ents[nm], out / Path(nm).name); print('ok', nm, n, flush=True)
