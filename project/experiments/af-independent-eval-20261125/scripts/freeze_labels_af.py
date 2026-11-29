"""검수 완료 후 AF 독립 평가 데이터 고정(읽기 + 새 파일 쓰기만). 사람이 직접 실행한다.
 1) check_labels_af.py 검사가 오류 없이 통과해야 진행
 2) labels/frozen/labels_af-<시각>.csv 로 복사(읽기 전용 권한)
 3) labels/freeze-<시각>.json: 라벨 CSV·분할 결과·구간 수정 메타데이터·원본 영상 3개의 sha256(영상은 다시 계산해 videos_manifest 와 대조), 집계,
    평가 대상 포인트 ID(eval_point_ids: 현재 구간·제외 아님·라벨 있음·재검수 아님). 분리·병합으로 대체된 포인트의 보존 라벨은 평가에 쓰지 않는다
 4) 구간 수정 메타데이터가 있으면 labels/frozen/segments_af-<시각>.json 으로 복사(읽기 전용)
고정 이후 라벨을 고치면 새 고정본을 만들고, 평가에는 고정본 해시를 기록한다(평가 결과를 보고 라벨을 바꾸지 않음).
사용: freeze_labels_af.py
"""
from __future__ import annotations
import hashlib, json, os, shutil, subprocess, sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    labels = ROOT / 'labels/labels_af.csv'
    if not labels.exists():
        sys.exit('labels/labels_af.csv 가 없습니다.')
    chk = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/check_labels_af.py')], capture_output=True, text=True)
    try:
        report = json.loads(chk.stdout)
    except ValueError:
        sys.exit('라벨 검사를 실행하지 못했습니다:\n' + chk.stderr[-2000:])
    if chk.returncode != 0 or not report['ok']:
        sys.exit('라벨 검사 오류가 있어 고정하지 않습니다:\n' + '\n'.join(report['errors']))
    ptr = ROOT / 'results/base_points.json'
    BASE = json.loads(ptr.read_text(encoding='utf-8'))['points_file'] if ptr.exists() else 'results/points_af.json'
    stamp = datetime.now(KST).strftime('%Y%m%d-%H%M%S')
    frozen = ROOT / f'labels/frozen/labels_af-{stamp}.csv'; frozen.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(labels, frozen); os.chmod(frozen, 0o444)
    seg = ROOT / 'segments/segments_af.json'
    seg_doc = None
    if seg.exists():
        fseg = ROOT / f'labels/frozen/segments_af-{stamp}.json'; shutil.copy2(seg, fseg); os.chmod(fseg, 0o444)
        seg_doc = {'path': str(fseg.relative_to(ROOT)), 'sha256': sha256(fseg), 'revision': json.loads(seg.read_text(encoding='utf-8'))['revision']}
    vm = json.loads((ROOT / 'results/videos_manifest.json').read_text(encoding='utf-8'))
    videos = {}
    for k, v in vm.items():
        now = sha256(v['path'])
        if now != v['sha256']:
            sys.exit(f'{k}: 원본 영상 해시가 분할 시점과 다릅니다.')
        videos[k] = {'filename': v['filename'], 'size': v['size'], 'sha256': now}
    doc = {'frozen_at': datetime.now(KST).isoformat(timespec='seconds'), 'session_id': 'alcaraz_fritz_match_01',
           'note': '독립 평가 전용(1–3세트 = 하나의 경기). 학습 데이터에 넣지 않음. 평가는 고정본으로 1회.',
           'labels_csv': {'path': str(frozen.relative_to(ROOT)), 'sha256': sha256(frozen)},
           'base_points': {'path': BASE, 'sha256': sha256(ROOT / BASE), 'pointer': 'results/base_points.json'},
           'segments_af_json': seg_doc or '구간 수정 없음(자동 분할 그대로)',
           'eval_point_ids': report['eval_point_ids'],
           'videos': videos, 'label_check': report['counts'], 'label_warnings': report['warnings']}
    out = ROOT / f'labels/freeze-{stamp}.json'
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'고정 완료: {out}\n라벨 sha256 {doc["labels_csv"]["sha256"]}')


if __name__ == '__main__':
    main()
