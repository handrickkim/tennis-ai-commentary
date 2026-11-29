"""해설 연결기 v3.1 — v3(tennisvl-commentary-bridge-v3-20261128/bridge_v3.py)의 **문형 은행만** 교체한 표현 수정판 (CPU, 규칙 기반).

보존: bridge_v3.py 파일은 수정하지 않는다. 별도 모듈 인스턴스로 읽어 BANK 와 SEED 만 바꾼다
      → 입력 검증·충돌 처리(BR.validate), 사실 점검(check_v3 = V2.check_v2 규칙 + IMPLY + 재해석 대조), 보류·hold_soft·finish_type 경로,
        이름 표기(영문 원문, 조사 없음), 직전 문형 회피 정책은 **v3 코드 그대로** 쓴다(요구 7: 사실 검증 로직 불변).
v3.1 에서 바뀐 것(문형만):
  1. 쉼표: 문장마다 쉼표 최대 1개(득점자 호명 'Kenin, …' 자리). '서브와 리턴, 2구 만에' → '서브와 리턴 2구 만에'.
  2. 위력·결정 암시 제거: '서브 한 방(으로)' → '1구 만에'. '서브 직후' 제거. (에이스·서브 위력·결정타를 암시하지 않음)
  3. 시제: 진행 묘사('랠리가 이어집니다 … 끝내')를 결과 서술로 통일 — 모든 본문은 중계체 현재형('지켜냅니다/가져갑니다/승부가 납니다').
     (v1 부터 있는 '마지막 타구는 …였습니다' 는 검증된 포/백일 때만 붙는 기존 경로라 그대로 둠 — 데모 설정에서는 항상 억제)
  4. 3구 이상 랠리 표현: 3–4구 문형 3개 중 2개에 '랠리'를 명시(정보량은 같음 — 3구 이상 = 랠리 종료. 듣는 사람이 바로 알도록).
추가(검사만, 생성·사실 점검에는 관여하지 않음): style_lint — 쉼표 수, 위력 암시어, 과거형·진행 묘사를 문장 단위로 보고."""
from __future__ import annotations
import importlib.util, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; EXP = HERE.parent
_spec = importlib.util.spec_from_file_location('_bridge_v3_core_for_v3_1', EXP / 'tennisvl-commentary-bridge-v3-20261128/bridge_v3.py')
core = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = core; _spec.loader.exec_module(core)
V3_BANK_ORIGINAL = {k: list(v) for k, v in core.BANK.items()}

BANK = {
    ('n1', 'srv'): ['{S}, 1구 만에 자신의 서브 포인트를 지켜냅니다.',
                    '1구 만에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다!'],
    ('n1', 'ret'): ['1구 만에 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다.',
                    '{R}, 1구 만에 {S}의 서브 포인트를 가져갑니다!'],
    ('n2s', 'srv'): ['서브와 리턴 2구 만에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다!',
                     '{S}, 서브와 리턴 2구 만에 자신의 서브 포인트를 지켜냅니다.'],
    ('n2s', 'ret'): ['서브와 리턴 2구 만에 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다!',
                     '{R}, 서브와 리턴 2구 만에 {S}의 서브 포인트를 가져갑니다.'],
    ('n2', 'srv'): ['{S}, 2구 만에 자신의 서브 포인트를 지켜냅니다.',
                    '2구 만에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다!'],
    ('n2', 'ret'): ['{R}, 2구 만에 {S}의 서브 포인트를 가져갑니다.',
                    '2구 만에 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다!'],
    ('n34', 'srv'): ['{S}, {n}구 랠리 끝에 자신의 서브 포인트를 지켜냅니다!',
                     '{n}구 랠리 끝에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다.',
                     '{S}, {n}구 만에 자신의 서브 포인트를 지켜냅니다.'],
    ('n34', 'ret'): ['{R}, {n}구 랠리 끝에 {S}의 서브 포인트를 가져갑니다!',
                     '{n}구 랠리 끝에 승부가 납니다. {R}, {S}의 서브 포인트를 빼앗습니다.',
                     '{R}, {n}구 만에 {S}의 서브 포인트를 가져갑니다.'],
    ('n58', 'srv'): ['{S}, {n}구 랠리 끝에 자신의 서브 포인트를 지켜냅니다!',
                     '{n}구까지 이어진 공방! {S}, 자신의 서브 포인트를 지켜냅니다.',
                     '{n}구 공방 끝에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다.'],
    ('n58', 'ret'): ['{R}, {n}구 랠리 끝에 {S}의 서브 포인트를 가져갑니다!',
                     '{S}의 서브로 시작된 {n}구 랠리! {R}, 포인트를 가져갑니다.',
                     '{n}구까지 이어진 공방! {R}, {S}의 서브 포인트를 빼앗습니다.'],
    ('n911', 'srv'): ['{n}구의 긴 랠리! {S}, 끝내 자신의 서브 포인트를 지켜냅니다.',
                      '{S}, {n}구까지 이어진 긴 랠리 끝에 자신의 서브 포인트를 지켜냅니다!'],
    ('n911', 'ret'): ['{n}구의 긴 랠리! {R}, 끝내 {S}의 서브 포인트를 가져갑니다.',
                      '{R}, {n}구까지 이어진 긴 랠리 끝에 {S}의 서브 포인트를 빼앗습니다!'],
    ('n12', 'srv'): ['12구 넘게 이어진 랠리! {S}, 자신의 서브 포인트를 지켜냅니다.',
                     '{S}, 12구 이상의 긴 랠리 끝에 자신의 서브 포인트를 지켜냅니다!'],
    ('n12', 'ret'): ['12구 넘게 이어진 랠리! {R}, 끝내 {S}의 서브 포인트를 가져갑니다.',
                     '{R}, 12구 이상의 긴 공방 끝에 {S}의 서브 포인트를 빼앗습니다!'],
    ('ps', 'srv'): ['서브와 리턴에서 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다.'],
    ('ps', 'ret'): ['서브와 리턴에서 승부가 납니다. {R}, {S}의 서브 포인트를 가져갑니다.'],
    ('pr', 'srv'): ['{S}, 랠리 끝에 자신의 서브 포인트를 지켜냅니다.',
                    '랠리 끝에 승부가 납니다. {S}, 자신의 서브 포인트를 지켜냅니다!'],
    ('pr', 'ret'): ['{R}, 랠리 끝에 {S}의 서브 포인트를 가져갑니다!',
                    '{S}의 서브로 시작된 랠리! {R}, 포인트를 가져갑니다.'],
    ('none', 'srv'): ['{S}, 자신의 서브 포인트를 지켜냅니다!'],
    ('none', 'ret'): ['{R}, {S}의 서브 포인트를 가져갑니다!'],
}
assert set(BANK) == set(V3_BANK_ORIGINAL)
core.BANK = BANK
core.SEED = 'tennis-commentary-v3.1-20261128'

# v3 의 공개 이름을 그대로 노출(시험·비교 코드가 v3 와 같은 인터페이스로 쓰도록)
for _k in ('V2', 'BR', 'OTHER', 'SAFE', 'HOLD_SOFT', 'IMPLY', 'SCORE_V', 'display_names', 'fill', 'name_forms', 'pick', 'read_claims_v3', 'check_v3',
           'soft_hold_reason', 'bridge_v3', 'generate_match'):
    globals()[_k] = getattr(core, _k)
SEED = core.SEED
bridge_v3_1 = core.bridge_v3

# ---- 표현 점검(보고용, 생성·사실 점검과 무관) ----
POWER = ('한 방', '하나로', '직후', '강력', '위력', '날카로', '폭발', '꽂', '대포', '시원하게', '완벽')
PAST = r'(었|았|였|했)습니다'
PROGRESS = ('이어집니다', '이어지고', '진행됩니다')


def style_lint(text):
    main = re.sub(r' 마지막 타구는 [^.]*였습니다\.$', '', text)   # 기존 포/백 문장(검증 시만)은 제외
    sents = [s for s in re.split(r'(?<=[.!?])\s+', main) if s]
    return {'max_commas_per_sentence': max(s.count(',') for s in sents), 'total_commas': main.count(','),
            'power_words': [w for w in POWER if w in main], 'past_tense': bool(re.search(PAST, main)), 'progress_verbs': [w for w in PROGRESS if w in main],
            'rally_word': ('랠리' in main or '공방' in main), 'n_sentences': len(sents)}
