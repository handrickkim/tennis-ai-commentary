"""최종 학습 데이터 생성(학습 실행 없음) → data/train.jsonl(296), data/test_*.jsonl, data/fewshot.jsonl, data/final_bank.json, data/manifest.json

문장 = review_r1 판정 + 2차 검수(R2_EXCLUDE) 후 남은 86패턴. 모든 문장은 AI(Claude) 작성 합성 데이터 — human_written=False.
사용자 검토 상태를 문장마다 기록: 수정안·신규 = 사용자 조건부 승인(2026-11-27) / 기존 pass = 2차 검수 결과와 함께 최종 확인 요청 중.
분할·입력·평가 데이터는 build_data.py 와 같은 규칙(같은 함수 재사용). 패턴 배정: 조합마다 실제 포인트를 해시 순서로 돌며 패턴을 순환 배정
(→ 패턴 사용 횟수 균등, 같은 포인트의 4개 사본은 서로 다른 패턴).
"""
from __future__ import annotations
import hashlib, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import phrase_bank as PB, review_r1 as RV, build_data as BD  # noqa: E402

R2_EXCLUDE = {
 'B6-6': '"서브권을 쥐고도" — 서버가 이겨야 한다는 경기 상황 함의',
 'B8-6': '"서브권을 쥐고도" — 서버가 이겨야 한다는 경기 상황 함의',
 'N3-1': '"서브권을 가진 이 포인트를" 어색',
 'N3-2': '"득점은 셸턴입니다" 어색',
 'N5-1': '"득점은 셸턴입니다" 어색',
 'N7-1': '"득점은 셸턴입니다" 어색',
 'N6-1': '"서브를 넣은 셸턴의 공이 아웃" — 서브 자체가 아웃된 것으로 읽힐 수 있어 더블폴트와 혼동',
 'N8-1': '"서브를 넣은 셸턴의 공이 네트를 넘지 못했습니다" — 서브 폴트로 읽힐 수 있어 더블폴트와 혼동',
}
DATE = '2026-11-27'


def final_bank():
    bank = {}
    for ci, key in enumerate(PB.BANK):
        L = []
        for i, t in enumerate(PB.BANK[key]):
            v, why, rev = RV.REVIEW[key][i]
            if v == 'pass':
                L.append({'pattern_id': f'B{ci}-{i}', 'template': t, 'origin': 'AI 초안(1차) — Claude 1차 검수 통과', 'user_review': '최종 확인 요청 중(2차 검수 결과 보고)'})
            if rev:
                L.append({'pattern_id': f'B{ci}-{i}r', 'template': rev, 'origin': 'AI 수정안(Claude 1차 검수)', 'user_review': f'조건부 승인 {DATE}'})
        for j, t in enumerate(RV.NEW[key]):
            L.append({'pattern_id': f'N{ci}-{j}', 'template': t, 'origin': 'AI 신규(Claude)', 'user_review': f'조건부 승인 {DATE}'})
        for p in L:
            p.update(author='AI(Claude) 합성', human_written=False)
        bank[key] = [p for p in L if p['pattern_id'] not in R2_EXCLUDE]
    return bank


def main():
    out = HERE / 'data'
    if out.exists(): raise FileExistsError(out)
    v0 = HERE / 'data_v0_unreviewed'
    bank = final_bank(); FB = {f'{k[0]}|{k[1]}': v for k, v in bank.items()}
    V = [json.loads(l) for l in BD.VIEW.read_text().splitlines() if l.strip()]
    train_pts = [v for v in V if v['session_id'] != 'zverev_alcaraz_match_01' or v['set_id'] == 'set_01']
    assert len(train_pts) == 74
    counter = Counter(); train = []
    for v in sorted(train_pts, key=lambda v: BD.h(v['clip_id'])):
        fin, ws = v['finish_type'], v['point_winner'] == v['server_position']; pats = bank[(fin, ws)]; base = BD.h(v['clip_id'])
        for j in range(4):
            if j < 3:
                k = (base + 7 * j) % len(BD.TRAIN_NAMES); srv, rcv, kind = BD.TRAIN_NAMES[k], BD.TRAIN_NAMES[(k + 1 + j) % len(BD.TRAIN_NAMES)], 'name_pair'
            else:
                srv, rcv, kind = f"{v['server_position']} 선수", f"{BD.OPP[v['server_position']]} 선수", 'position_label'
            win = srv if ws else rcv; p = pats[counter[(fin, ws)] % len(pats)]; counter[(fin, ws)] += 1
            train.append({'example_id': f"{v['clip_id']}#{j}", 'group_id': v['clip_id'], 'split': 'train', 'session_id': v['session_id'], 'set_id': v.get('set_id'),
                          'augmentation': None if j == 0 else kind, 'name_kind': kind, 'input': BD.inp(srv, win, fin), 'target': PB._fill(p['template'], srv, win),
                          'pattern_id': p['pattern_id'], 'bank_key': [fin, ws], 'target_author': p['author'], 'human_written': False,
                          'target_review': {'origin': p['origin'], 'user_review': p['user_review']}, 'label_source': 'mm_events_v3_view(사람 라벨)'})
    out.mkdir()
    BD.write(out / 'train.jsonl', sorted(train, key=lambda t: t['example_id']))
    for f in ('test_gold_events.jsonl', 'test_pipeline_v3.jsonl'):   # 평가 입력은 v0 와 동일(문장과 무관) — 그대로 복사
        (out / f).write_bytes((v0 / f).read_bytes())
    cand = sorted([t for t in train if t['name_kind'] == 'name_pair'], key=lambda t: BD.h('fewshot' + t['example_id']))
    fs = [next(t for t in cand if t['input']['finish_type'] in ('서브 에이스', '서비스 위너')), next(t for t in cand if t['input']['finish_type'] in ('아웃', '네트 실수'))]
    BD.write(out / 'fewshot.jsonl', fs)
    (out / 'final_bank.json').write_text(json.dumps({'note': '모든 문장 AI(Claude) 작성 합성. 사람 작성 아님', 'r2_excluded': R2_EXCLUDE, 'bank': FB}, ensure_ascii=False, indent=1) + '\n')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    meta = {'instruction': BD.INSTRUCTION, 'status': '학습 전 — 사용자 최종 확인 대기', 'patterns_total': sum(len(v) for v in bank.values()),
            'code_sha256': {f: sha(HERE / f) for f in ('phrase_bank.py', 'review_r1.py', 'build_data.py', 'build_final.py')},
            'sources_sha256': {'view': sha(BD.VIEW)}, 'files_sha256': {f.name: sha(f) for f in sorted(out.glob('*.json*')) if f.name != 'manifest.json'}}
    (out / 'manifest.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1) + '\n')
    print(len(train), meta['patterns_total'])


if __name__ == '__main__':
    main()
