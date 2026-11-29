"""사용자 메모(pairs_log.jsonl 최초 저장본) 수동 코딩표. 메모에 적힌 내용만 코딩한다(메모에 없는 사실 오류는 추정하지 않음).
필드
  winner : 사용자가 영상으로 판단한 득점자 판정 — 'reversed'(해설과 반대) | 'correct'(해설과 같음) | 'undetermined'(영상으로 확정 불가라고 적음) | None(언급 없음)
  actual_winner : 메모가 실제 득점자로 지목한 선수(성) — 위치 변환은 analyze.py 가 이름 매핑으로 수행
  server_claim : 메모가 실제 서버로 지목한 선수(성)  (P04 만)
  count_claim  : 메모가 실제 타구 수로 적은 값. P32 는 '서브 에이스' 표현 제안에서 1구를 암시(implied)
  fault        : 메모가 서브 폴트 장면이라고 적음
  truncated    : 메모가 영상이 포인트 결정 전에 끝났다고 적음
  cause        : 메모에 적힌 종료 원인 (ace / out / net / net_cord / smash_winner / fault)
  cause_omitted: 메모가 '해설이 종료 원인을 전달하지 못함'을 명시
  evidence     : 'visual_detail'(누가·어떤 타구가·어떻게 끝났는지 장면 서술) | 'direct'(실제 결과만 단정, 장면 서술 없음)
                 | 'implied'(표현 제안 속 암시) | 'opinion_only'(사실 판단 없음, '별도 확인 필요' 등)
  wording      : 메모가 지적한 표현 문제 [(측, 구절, 지적 내용)]  — 측은 A/B (블라인드 표기 그대로)
  quote        : 근거 메모 발췌(원문 그대로)"""
CODING = {
 'P01': dict(winner='reversed', actual_winner='Pegula', evidence='direct', quote='실제로는 Azarenka의 상대 선수가 득점했으며, Azarenka는 서브 포인트를 지키지 못함'),
 'P02': dict(evidence='opinion_only', wording=[('A', '서브한 포인트에서 4구 랠리 끝에', '어색'), ('A', 'Kenin 선수 이름 반복', '반복')], quote='실제 득점 결과와의 일치 여부는 별도 확인이 필요함'),
 'P03': dict(evidence='opinion_only', wording=[('B', '서브한 포인트에서 3구 랠리 끝에', '장황·어색'), ('B', 'Murray 선수 이름 2회', '반복')], quote='(사실 판단 없음)'),
 'P04': dict(server_claim='Sabalenka', evidence='direct', wording=[('B', 'Anisimova 이름 반복', '반복')],
             quote='실제 영상은 Sabalenka의 서브 게임이지만, 해설 A와 B 모두 Anisimova가 서브한 것으로 잘못 설명'),
 'P05': dict(evidence='opinion_only', wording=[('A', '서브한 포인트에서 3구 랠리 끝에', '기계적·장황'), ('B', '짧은 3구 랠리', "부자연스러움 → '3구 만에' 제안")], quote='실제 득점 결과와의 일치 여부는 별도 확인이 필요함'),
 'P06': dict(winner='undetermined', fault=True, cause='fault', evidence='visual_detail', wording=[('A', '2구 랠리', '부적절')],
             quote='실제 영상에서는 Tiafoe의 서브가 폴트된 상황 … 첫 번째 서브 폴트인지 더블폴트인지 영상만으로 확인되지 않으므로 실제 득점자는 단정할 수 없음'),
 'P07': dict(winner='reversed', actual_winner='Djokovic', cause='out', evidence='visual_detail', wording=[('A', '12구 이상 랠리 끝에', 'B의 12구 이상의 긴 공방보다 덜 자연스러움')],
             quote='Federer의 마지막 타구가 아웃되어 Djokovic이 포인트를 획득했으나, 해설 A와 B 모두 Federer가 득점했다고 잘못 설명'),
 'P08': dict(winner='reversed', actual_winner='Halep', cause='net_cord', cause_omitted=True, evidence='visual_detail',
             quote='Halep의 마지막 타구가 네트 코드를 맞고 Williams의 코트 안에 떨어져 Halep이 포인트를 획득 … 네트 코드에 맞고 넘어간 결정적인 장면도 설명하지 못함'),
 'P09': dict(evidence='opinion_only', wording=[('A', 'Swiatek 이름 2회 · 서브한 포인트에서 8구 랠리 끝에', '반복·기계적')], quote='실제 득점 결과와의 일치 여부는 별도 확인이 필요함'),
 'P10': dict(evidence='opinion_only', wording=[('B', '서브한 포인트에서 12구 이상 랠리 끝에', '기계적·장황')], quote='실제 득점 결과와의 일치 여부는 별도 확인이 필요함'),
 'P11': dict(evidence='opinion_only', wording=[('A', 'Shelton 이름 2회 · 서브한 포인트는 1구로 끝났고', '반복·기계적')], quote='실제 득점 결과 및 서브 성공 여부는 별도로 확인이 필요함'),
 'P12': dict(evidence='opinion_only', wording=[('A', '서브한 포인트에서 11구 랠리 끝에', '기계적·장황')], quote='실제 Paolini의 득점 여부는 영상 전체를 확인해야 하므로 사실 정확성은 별도로 평가해야 함'),
 'P13': dict(evidence='opinion_only', wording=[('B', 'Paolini 이름 2회 · 서브한 포인트에서 6구 랠리 끝에', '반복·기계적')], quote='실제 득점 결과와의 일치 여부는 별도 확인이 필요함'),
 'P14': dict(winner='reversed', actual_winner='Halep', cause='net', cause_omitted=True, evidence='visual_detail',
             quote='Williams의 마지막 타구가 네트에 걸려 Halep이 포인트를 획득 … 두 해설 모두 이 결정적인 종료 상황을 전달하지 못함'),
 'P15': dict(evidence='opinion_only', wording=[('A', 'Azarenka 이름 2회 · 서브한 포인트에서 12구 이상 랠리 끝에', '반복·기계적')], quote='실제 득점 결과와의 일치 여부는 별도 확인이 필요함'),
 'P16': dict(evidence='opinion_only', wording=[('B', '서브한 포인트에서 7구 랠리 끝에', '기계적·장황')], quote='실제 득점 결과와의 일치 여부는 별도 확인이 필요함'),
 'P17': dict(winner='reversed', actual_winner='Azarenka', count_claim=3, cause='out', evidence='visual_detail', wording=[('A', '리턴 단계에서 끝난 2구 포인트', '기계적')],
             quote='서브한 선수의 세 번째 타구가 아웃되어 리시버가 포인트를 획득 … 실제로 세 번째 타구까지 진행되었는데 두 해설 모두 2구 포인트로 설명'),
 'P18': dict(winner='reversed', actual_winner='Sabalenka', count_claim=3, cause='net', cause_omitted=True, evidence='visual_detail',
             wording=[('A', '랠리를 마무리하며', '상대 실수로 끝난 포인트를 득점자가 마무리한 것처럼 표현')],
             quote='서버의 세 번째 타구가 네트에 걸리면서 리시버가 포인트를 획득 … 상대의 실수로 포인트가 끝난 상황을 정확하게 전달하지 못함'),
 'P19': dict(evidence='opinion_only', wording=[('A', 'Williams 이름 2회 · 서브한 포인트에서 8구 랠리 끝에', '반복·기계적')], quote='실제 득점 결과와의 일치 여부는 별도 영상 확인이 필요함'),
 'P20': dict(winner='reversed', actual_winner='Murray', cause='out', cause_omitted=True, evidence='visual_detail', wording=[('A', '마지막에', '불필요')],
             quote='Tsitsipas의 마지막 타구가 아웃되어 Murray가 포인트를 획득 … Tsitsipas의 아웃 실수로 포인트가 종료된 상황을 설명하지 못함'),
 'P21': dict(winner='correct', actual_winner='Raducanu', count_claim=3, cause='out', cause_omitted=True, evidence='visual_detail', wording=[('A', '서브한 포인트에서 3구 랠리 끝에', '기계적·장황')],
             quote='서버인 Sakkari의 세 번째 타구가 아웃되어 리시버인 Raducanu가 포인트를 획득 … 득점자는 올바르게 … 아웃 실수로 포인트가 종료된 핵심 상황을 전달하지 못함'),
 'P22': dict(winner='undetermined', fault=True, cause='fault', evidence='visual_detail', wording=[('A', '1구로 끝났고', '기계적')],
             quote='Sakkari의 서브가 폴트되었으나 … 첫 번째 서브 폴트인지 두 번째 서브 폴트인지 영상만으로 확인할 수 없어 최종 득점자는 확정할 수 없음'),
 'P23': dict(evidence='opinion_only', wording=[('A', '2구 랠리 끝에', '서브·리턴 상황에 부적합')], quote='실제 서브·리턴 여부와 득점 결과는 영상 전체를 확인해 별도로 판단해야 함'),
 'P24': dict(winner='reversed', actual_winner='Zverev', cause='out', cause_omitted=True, evidence='visual_detail',
             wording=[('B', '랠리를 마무리하며', '득점 선수가 결정타를 성공시킨 듯한 인상')],
             quote='Thiem의 마지막 타구가 아웃되면서 Zverev가 포인트를 획득 … Thiem의 아웃 실수라는 종료 원인을 전달하지 못함'),
 'P25': dict(evidence='opinion_only', wording=[('B', 'Williams 이름 2회 · 2구 랠리 끝에', '반복·부적합')], quote='사실 정확성은 별도로 평가해야 함'),
 'P26': dict(winner='correct', actual_winner='Williams', cause='ace', cause_omitted=True, evidence='visual_detail', wording=[('B', '서브한 포인트는 1구로 끝났고', '기계적')],
             quote='Williams의 서브 에이스로 포인트가 종료 … 서브 에이스라는 결정적인 종료 유형을 설명하지 못함'),
 'P27': dict(winner='correct', actual_winner='Zverev', evidence='direct', wording=[('A', '2구 랠리 끝에', '부적절'), ('B', '리턴 단계에서 끝난 2구 포인트', '기계적·중계에서 어색')],
             quote='실제 영상에서는 Zverev가 자신의 서브 포인트를 획득했으며, 해설 A와 B 모두 득점 결과는 올바르게 전달함'),
 'P28': dict(winner='undetermined', truncated=True, evidence='visual_detail',
             quote='실제 영상은 랠리가 진행되는 도중 종료되어 포인트가 결정되는 장면이 포함되지 않음 … 득점자 오답으로 확정할 수는 없음'),
 'P29': dict(winner='correct', actual_winner='Paolini', cause='out', cause_omitted=True, evidence='visual_detail', wording=[('B', '짧은', '생략 가능')],
             quote='리시버의 마지막 타구가 아웃되어 서버인 Paolini가 포인트를 획득 … 아웃 실수로 포인트가 종료된 핵심 상황을 전달하지 못함'),
 'P30': dict(winner='reversed', actual_winner='Tsitsipas', count_claim=3, cause='net', cause_omitted=True, evidence='visual_detail', wording=[('A', '이름·"포인트" 반복', '반복')],
             quote='머레이가 3구째 공을 네트에 걸려 실점한 상황을 득점한 것으로 잘못 설명했으며, 포인트 종료 원인도 반영하지 못함'),
 'P31': dict(winner='reversed', actual_winner='Sabalenka', evidence='direct', wording=[('A', '이름·"포인트" 반복', '반복')],
             quote='실제로 사발렌카가 득점한 상황을 아니시모바가 득점한 것으로 잘못 설명함'),
 'P32': dict(winner='correct', actual_winner='Kenin', count_claim=1, count_implied=True, cause='ace', cause_omitted=True, evidence='implied',
             wording=[('A', '1구로 끝난 포인트', "'서브 에이스로 득점합니다'가 더 적절"), ('B', '이름·"포인트" 반복', '반복')],
             quote="두 해설 모두 득점 선수는 정확하게 설명했으나, '1구로 끝난 포인트'보다 '서브 에이스로 득점합니다'라는 표현이 실제 테니스 중계에 더 적절함"),
 'P33': dict(evidence='opinion_only', wording=[('B', '이름·"포인트" 반복', '장황·기계적')], quote='동일한 정보를 전달하더라도 A가 … 더 우수함 (사실 판단 없음)'),
 'P34': dict(winner='correct', actual_winner='Djokovic', cause='out', cause_omitted=True, evidence='visual_detail',
             quote='두 해설 모두 득점 선수는 정확하게 설명했으나, 드 미노의 백핸드 아웃으로 랠리가 종료되었다는 구체적인 상황을 반영하지 못함'),
 'P35': dict(winner='correct', actual_winner='Coric', cause='out', cause_omitted=True, evidence='visual_detail',
             quote='두 해설 모두 득점 선수는 정확하게 설명했으나, 즈베레프의 백핸드 아웃으로 포인트가 종료되었다는 구체적인 상황을 반영하지 못함'),
 'P36': dict(winner='correct', actual_winner='Tsitsipas', cause='smash_winner', cause_omitted=True, evidence='visual_detail',
             quote='두 해설 모두 득점 선수는 정확하게 설명했으나, 머레이의 로브가 치치파스의 키를 넘기지 못하고 스매시를 허용했다는 구체적인 경기 상황과 득점 과정을 반영하지 못함'),
 'P37': dict(winner='correct', actual_winner='Khachanov', count_claim=1, cause='ace', cause_omitted=True, evidence='visual_detail',
             wording=[('B', '리턴 단계에서 끝난', '잘못된 경기 정보(실제 에이스)'), ('B', '"포인트" 반복', '반복')],
             quote='실제 카차노프의 서브 에이스로 종료된 1구 포인트를 2구 포인트로 잘못 설명함. 특히 B는 리턴 단계에서 종료되었다는 잘못된 경기 정보를 전달함'),
 'P38': dict(winner='correct', actual_winner='Djokovic', count_claim=2, cause='net', cause_omitted=True, evidence='visual_detail', wording=[('B', '"포인트" 반복', '반복')],
             quote='두 해설 모두 득점 선수와 타구 횟수는 정확하지만, 페더러의 리턴이 네트에 걸렸다는 구체적인 포인트 종료 원인을 반영하지 못함'),
 'P39': dict(winner='correct', actual_winner='Khachanov', count_claim=2, cause='out', cause_omitted=True, evidence='visual_detail', wording=[('A', '"포인트" 반복', '반복')],
             quote='두 해설 모두 득점 선수와 타구 횟수는 정확하지만, 캐스퍼 루드의 리턴이 아웃되었다는 구체적인 포인트 종료 원인을 반영하지 못함'),
 'P40': dict(winner='correct', actual_winner='Swiatek', cause='out', cause_omitted=True, evidence='visual_detail',
             wording=[('B', '랠리를 마무리하며', '서버가 직접 위너를 기록한 것처럼 해석될 여지')],
             quote='두 해설 모두 득점 선수는 정확하지만, 리시버의 백핸드가 아웃되었다는 구체적인 포인트 종료 원인을 반영하지 못함'),
}
assert len(CODING) == 40
