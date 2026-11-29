"""Convert reviewed forehand labels to ms-swift Qwen3-VL SFT JSONL.

Usage:
    python build_forehand_sft.py --videos "C:\\...\\클립 영상" --output ./sft_data
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

LABEL_KEYS = ('preparation', 'forward_swing', 'impact', 'follow_through', 'uncertainty')
SOURCE_SPLITS = {'#1.mp4': 'train', '#2.mp4': 'train', '#3.mp4': 'train',
                 '#4.mp4': 'validation', '#5.mp4': 'test'}
EXPECTED = {'train': 12, 'validation': 5, 'test': 3}
V2_PHASES = ('ready', 'turn_takeback', 'forward_drop', 'impact', 'follow_finish')

PROMPT = (
    '<video>이 테니스 포핸드 영상에서 실제로 관찰되는 움직임을 한국어로 설명하세요. '
    '준비, 전진 스윙, 임팩트 부근, 팔로스루 순서로 설명하되 '
    '공과 라켓의 직접 접촉이 보이지 않는다면 단정하지 마세요. '
    '영상에서 확인할 수 없는 관절 각도나 교정 방법을 추측하지 마세요.'
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', type=Path, default=Path('data/forehand_labels_20.json'))
    parser.add_argument('--review', type=Path, default=Path('data/forehand_data_review.csv'))
    parser.add_argument('--videos', type=Path, required=True, help='Folder containing all 20 video clips')
    parser.add_argument('--output', type=Path, default=Path('sft_data'))
    parser.add_argument('--absolute-paths', action='store_true', help='Use native absolute paths for the ms-swift CLI')
    parser.add_argument('--v2', type=Path, help='Reviewed five-stage annotations indexed by video')
    parser.add_argument('--prompt-file', type=Path, help='Five-stage plain-text instruction used with --v2')
    args = parser.parse_args()

    raw = json.loads(args.labels.read_text(encoding='utf-8-sig'))
    labels = raw['labels']
    if len(labels) != 20:
        raise ValueError(f'Expected 20 labels, found {len(labels)}')
    v2_by_video = None
    prompt = PROMPT
    if args.v2 is not None:
        if args.prompt_file is None:
            parser.error('--v2 requires --prompt-file')
        if args.output.resolve().is_relative_to(Path(__file__).resolve().with_name('sft_data')):
            parser.error('Choose a separate --output directory for v2')
        instruction = args.prompt_file.read_text(encoding='utf-8-sig').strip()
        headings = re.findall(r'(?m)^[1-5]\. [^\n]+$', instruction)
        if [line[0] for line in headings] != list('12345') or '<video>' in instruction:
            raise ValueError('Expected five instruction headings and no video placeholder')
        prompt = '<video>' + instruction
        records = json.loads(args.v2.read_text(encoding='utf-8-sig'))['labels']
        v2_by_video = {row['video']: row for row in records}
        if len(records) != 20 or len(v2_by_video) != 20 or set(v2_by_video) != {row['video'] for row in labels}:
            raise ValueError('v2 must contain a one-to-one mapping to the 20 original clips')
    elif args.prompt_file is not None:
        parser.error('--prompt-file requires --v2')
    splits = {'train': [], 'validation': [], 'test': []}
    seen = set()
    content_hashes = {}
    with args.review.open(newline='', encoding='utf-8-sig') as stream:
        reviewed = list(csv.DictReader(stream))
    review_by_video = {row['video']: row for row in reviewed}
    if len(reviewed) != 20 or len(review_by_video) != 20:
        raise ValueError('Expected 20 unique CSV review records')
    missing = []
    for rec in labels:
        video = rec['video']
        source = rec['source_video']
        split = rec['split']
        if Path(video).name != video or not video.startswith(f'{Path(source).stem}_FH_') or not video.endswith('.mp4'):
            raise ValueError(f'Video name does not match source: {video}, {source}')
        if source not in SOURCE_SPLITS or SOURCE_SPLITS[source] != split:
            raise ValueError(f'Split does not match source: {video}, {split}')
        if video in seen:
            raise ValueError(f'Duplicate video: {video}')
        seen.add(video)
        path = (args.videos / video).resolve()
        if not path.is_file():
            missing.append(str(path))
            continue
        if any(not isinstance(rec.get(k), str) or not rec[k].strip() for k in LABEL_KEYS):
            raise ValueError(f'Missing required annotation: {video}')
        if rec.get('impact_visibility') not in ('confirmed', 'inferred', 'unclear'):
            raise ValueError(f'Unexpected impact status: {video}')
        review = review_by_video.get(video)
        for key in ('source_video', 'split', 'impact_visibility', *LABEL_KEYS):
            if review is None or review.get(key) != rec[key]:
                raise ValueError(f'CSV and JSON differ for {video}: {key}')
        times = rec['representative_frames_seconds']
        stamps = [times[k] for k in ('preparation','forward_swing','impact_candidate','follow_through')]
        start, end = rec['impact_review_window_seconds']
        if not (0 <= stamps[0] < stamps[1] < stamps[2] < stamps[3] <= 4 and 0 <= start <= stamps[2] <= end <= 4):
            raise ValueError(f'Invalid phase or impact timestamps: {video}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in content_hashes:
            raise ValueError(f'Byte-identical clips: {video}, {content_hashes[digest]}')
        content_hashes[digest] = video
        answer = '\n'.join([
            '준비: ' + rec['preparation'],
            '전진 스윙: ' + rec['forward_swing'],
            '임팩트 부근: ' + rec['impact'],
            '팔로스루: ' + rec['follow_through'],
            '관찰 한계: ' + rec['uncertainty'],
        ])
        if v2_by_video is not None:
            enriched = v2_by_video[video]
            if enriched['source_video'] != source or enriched['split'] != split:
                raise ValueError(f'v2 split or source mismatch: {video}')
            if enriched['review_status'] != '검수 완료':
                raise ValueError(f'v2 clip still requires video review: {video}')
            texts = [enriched['phases'][phase]['approved_commentary'] for phase in V2_PHASES]
            if any(not isinstance(t, str) or not t.strip() for t in texts):
                raise ValueError(f'Missing approved v2 commentary: {video}')
            answer = '\n\n'.join(f'{heading}\n{body.strip()}' for heading, body in zip(headings, texts))
        splits[split].append({
            'messages': [
                {'role': 'user', 'content': prompt},
                {'role': 'assistant', 'content': answer},
            ],
            'videos': [str(path) if args.absolute_paths else video],
        })

    if missing:
        print('영상 파일 누락/이름 불일치:')
        for path in missing:
            print(' -', path)
        raise FileNotFoundError(f'{len(missing)} clips missing; JSONL files were not created.')

    if set(review_by_video) != seen or {k: len(v) for k, v in splits.items()} != EXPECTED:
        raise ValueError('Review video names or 12/5/3 split counts do not match')
    args.output.mkdir(parents=True, exist_ok=True)
    targets = {'train': 'train.jsonl', 'validation': 'val.jsonl', 'test': 'test.jsonl'}
    for split, records in splits.items():
        target = args.output / targets[split]
        with target.open('w', encoding='utf-8') as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f'{target}: {len(records)} rows')
    print('완료. test.jsonl은 학습에 사용하지 마세요.')

if __name__ == '__main__':
    main()
