"""TennisVL JSON(train_stats·test) → 랠리 단위 표(rallies.jsonl) + 필드 어휘 통계(field_stats.json).
메타데이터 문자열은 ast.literal_eval 로만 읽는다(임의 필드 생성 없음). 원본 JSON 은 수정하지 않는다."""
import ast, collections as C, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = {'train': ROOT / 'downloads/gdrive/tennis_data_train_stats_.json',
       'test': ROOT / 'downloads/github/data/tennis_vl_test.json',
       'test_stats': ROOT / 'downloads/github/data/tennis_data_test_stats_.json'}


def meta_of(human):
    s = human.split('Metadata: ', 1)[1]
    s = s.split('\n\nLive Stats:', 1)[0].strip()
    return ast.literal_eval(s)


def match_id(video):
    return re.sub(r'_\d+_\d+\.mp4$', '', video.split('/')[-1])


def rows(split):
    data = json.load(open(SRC[split]))
    for mi, item in enumerate(data):
        conv = [t for t in item['conversations'] if t['from'] != 'system']
        hs = [t['value'] for t in conv if t['from'] == 'human']; gs = [t['value'] for t in conv if t['from'] == 'gpt']
        assert len(hs) == len(gs) == len(item['videos']), (split, mi)
        for k, (h, g, v) in enumerate(zip(hs, gs, item['videos'])):
            yield {'split': split, 'match_idx': mi, 'turn': k, 'video': v, 'match_id': match_id(v), 'meta': meta_of(h),
                   'has_live_stats': 'Live Stats:' in h, 'commentary_en': g.split('\n\nMetadata:', 1)[0].strip()}


if __name__ == '__main__':
    out = ROOT / 'meta'; out.mkdir(exist_ok=True)
    stats = {}
    for split in ('train', 'test'):
        R = list(rows(split)); voc = C.defaultdict(C.Counter)
        with open(out / f'rallies_{split}.jsonl', 'w') as f:
            for r in R: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        for r in R:
            m = r['meta']; voc['meta_keys'][tuple(sorted(m))] += 1
            for sh in m.get('rally', []):
                for key in ('type', 'wing', 'technique', 'direction_rough', 'shot_outcome', 'hitter_pos_rough'):
                    voc[key][str(sh.get(key))] += 1
                voc['shot_keys'][tuple(sorted(sh))] += 1
            po = m.get('point_outcome'); voc['point_outcome_tail'][re.sub(r'^.*? (?=[a-z\-]+$)', '', po) if po else 'None'] += 1
            voc['rally_len'][min(len(m.get('rally', [])), 12)] += 1
        stats[split] = {'matches': len({r['match_id'] for r in R}), 'items': len({r['match_idx'] for r in R}), 'rallies': len(R),
                        **{k: dict(v.most_common(40)) for k, v in voc.items() if k != 'meta_keys' and k != 'shot_keys'},
                        'meta_keys': {'|'.join(k): v for k, v in voc['meta_keys'].items()},
                        'shot_keys': {'|'.join(k): v for k, v in voc['shot_keys'].items()}}
    json.dump(stats, open(out / 'field_stats.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1)[:6000])
