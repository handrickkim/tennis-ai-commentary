"""득점 선수·마지막 타구자·종료 방식의 규칙 관계로 오류를 분해 (읽기만, GPU 없음).

라벨 규칙(error_patterns.py 에서 35/35, 15/15 확인):
 - 랠리 종료: 위너 ⇔ 득점 = 마지막 타구자, 아웃·네트 실수 ⇔ 득점 ≠ 마지막 타구자
 - 서브 종료: 에이스·서비스 위너 ⇒ 득점 = 서버, 더블폴트 ⇒ 득점 = 리시버
질문: (1) 모델 출력이 이 규칙과 모순되는가 (2) '마지막 타구자'·'득점 선수'를 외부에서 정확히 준다면 6종 중 무엇이 풀리고 무엇이 남는가
입력: hier-finish-20261125/runs/{F,H}{42,43,44}/eval.jsonl (F = 'free', H = 'B3'), view(정답 타구 순서)
출력: results/joint_rules.json
"""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
VIEW = EXP / 'hier-finish-20261125/data/view_za_split.jsonl'
SERVE = ('서브 에이스', '서비스 위너', '더블폴트'); RALLY = ('위너', '아웃', '네트 실수')


def main():
    view = {json.loads(l)['clip_id']: json.loads(l) for l in VIEW.read_text(encoding='utf-8').splitlines() if l.strip()}
    out = {}
    for form, field in (('F', 'free'), ('H', 'B3')):
        for s in (42, 43, 44):
            recs = [json.loads(l) for l in (EXP / f'hier-finish-20261125/runs/{form}{s}/eval.jsonl').read_text().splitlines() if l.strip()]
            c = Counter()
            for r in recs:
                v = view[r['clip_id']]; p = json.loads(r[field]); gf = v['finish_type']; pf = p.get('finish_type'); pw = p.get('point_winner')
                last = (v.get('shot_sequence') or [{}])[-1].get('player_position'); srv = v['server_position']; gw = v['point_winner']
                c['n'] += 1; c['finish_correct'] += pf == gf; c['winner_correct'] += pw == gw
                # (1) 모델 내부 모순 (정답 정보 없이 판정 가능한 것만: 서브 종료 예측 ↔ 서버)
                if pf in ('서브 에이스', '서비스 위너') and pw != p.get('server'): c['contradiction_aceSW_winner_not_pred_server'] += 1
                if pf == '더블폴트' and pw == p.get('server'): c['contradiction_DF_winner_is_pred_server'] += 1
                if gf in RALLY:
                    c['rally_n'] += 1
                    # 정답 마지막 타구자를 알 때, 모델의 (득점, 종료) 쌍이 규칙과 맞는가
                    if pf in RALLY:
                        rule_ok = (pf == '위너') == (pw == last)
                        c['rally_pred_rally'] += 1; c['rally_rule_consistent_with_true_last_hitter'] += rule_ok
                    # 위너 vs 실수(아웃·네트) 이진 구분
                    c['rally_win_vs_err_correct'] += (pf == '위너') == (gf == '위너') and pf in RALLY
                    # 아웃 vs 네트 (정답이 실수이고 예측도 실수일 때)
                    if gf in ('아웃', '네트 실수'):
                        c['err_n'] += 1
                        if pf in ('아웃', '네트 실수'): c['err_pred_err'] += 1; c['err_out_vs_net_correct'] += pf == gf
                # 가상 보정 A: 정답 득점 + 정답 마지막 타구자로 위너/실수 결정, 아웃/네트는 모델 값(모델이 위너라 했으면 '아웃'으로 대체 = 다수 클래스 가정 없음 → 미결로 집계)
                # 가상 보정 B: 서브/랠리 그룹 정답 + 서브 종료 안에서 리턴 접촉 유무(정답 타구 수)로 에이스/SW 결정, DF 는 서브 시도 수
                if gf in RALLY:
                    if gf == '위너': c['oracleA_correct'] += 1
                    elif pf == gf: c['oracleA_correct'] += 1
                    elif pf not in ('아웃', '네트 실수'): c['oracleA_err_type_undecided'] += 1
                else:
                    c['oracleB_correct'] += 1  # 타구 수(1=에이스, 2=SW, 0=DF)가 정확하면 서브 종료 3종은 결정적
            n_srv = sum(1 for r in recs if view[r['clip_id']]['finish_type'] in SERVE)
            c['n_serve_end'] = n_srv
            c['oracle_AB_upper'] = c['oracleA_correct'] + c['oracleB_correct']
            out[f'{form}{s}'] = dict(c)
    note = {'oracle_AB_upper': '정답 그룹 + 정답 득점·마지막 타구자 + 정답 타구 수(서브 종료) 를 줬을 때 6종 정확도. 남는 것은 아웃 vs 네트 구분뿐 — 외부 정보 가치의 상한이며 실제 성능 아님',
            'oracleA_err_type_undecided': '정답이 아웃/네트인데 모델이 위너·서브 종료 등으로 답해 아웃/네트 값이 없는 경우(보정 후에도 틀림으로 셈)'}
    (HERE / 'results/joint_rules.json').write_text(json.dumps({'note': note, 'models': out}, ensure_ascii=False, indent=1))
    keys = ['finish_correct', 'winner_correct', 'contradiction_aceSW_winner_not_pred_server', 'contradiction_DF_winner_is_pred_server', 'rally_n', 'rally_pred_rally',
            'rally_rule_consistent_with_true_last_hitter', 'rally_win_vs_err_correct', 'err_n', 'err_pred_err', 'err_out_vs_net_correct', 'oracleA_err_type_undecided', 'oracle_AB_upper']
    print('model', *keys, sep='\t')
    for k, c in out.items(): print(k, *[c.get(x, 0) for x in keys], sep='\t')


if __name__ == '__main__':
    main()
