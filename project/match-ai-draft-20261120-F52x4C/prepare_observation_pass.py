from pathlib import Path
O=Path(__file__).resolve().parent;s=(O/'infer_segments.py').read_text()
s=s.replace("OUT=O/'inference'","OUT=O/'inference_observations'")
prompt='''실제 입력 영상 프레임을 보고 사람이 고칠 한국어 관찰 초안을 쓰세요. 정확한 샷 종류가 안 보여도 실제 보이는 준비 자세, 라켓 스윙, 좌우 이동, 전진 또는 멈춤은 설명할 수 있습니다. 보이는 동작부터 짧게 쓰세요. 일반적인 테니스 지식으로 빈 동작을 채우지 마세요.
가까운 쪽 선수와 먼쪽 선수를 구분하고 코트 선과의 관계가 분명할 때만 위치를 쓰세요. 시점이 달라지면 같은 인물이라고 임의 연결하지 마세요. 여러 타구가 보이면 관찰된 순서만 쓰되 포핸드/백핸드/발리/공 방향을 식별할 수 없으면 그 항목을 판단불가로 두세요. 모든 샷을 확인했다고 하지 마세요.
입력은 전체 포인트의 일부일 수 있습니다. 영상의 마지막 부분이 아닐 때 포인트가 끝났다고 하지 마세요. 공의 최종 결과가 직접 보이지 않으면 득점자는 판단불가입니다. 점수판 숫자, 선수 표정, 자막/파일명의 이름으로 승자나 득점자를 추측하지 마세요. 재방송 표식·반복·속도 변화가 불명확하면 리플레이 여부도 판단불가입니다. 다른 후보를 비교하지 않았으므로 동일 포인트 중복은 판단불가입니다.
아래 제목으로 각각 짧은 한 문장만 쓰세요. JSON이나 예시 복사는 필요 없습니다. 같은 말을 반복하지 마세요.
관찰 동작:
가까운 선수:
먼쪽 선수:
샷 순서:
종료 상황과 득점자:
불확실 정보:
리플레이와 중복:
근거 시점: 이 입력 부분을 0초로 한 대략 시각을 알면 쓰고, 정확한 동작 시각을 알 수 없으면 판단불가라고 쓰세요.'''
a=s.index("base_prompt='''");b=s.index("(OUT/'prompt.txt')",a);s=s[:a]+'base_prompt='+repr(prompt)+'\n'+s[b:]
s=s.replace('max_new_tokens=1024','max_new_tokens=768').replace('core.generate(model,processor,batch,1024,','core.generate(model,processor,batch,768,')
s=s.replace("plan=json.loads((O/'analysis_plan.json').read_text());", "reference=json.loads((O/'inference/results.json').read_text());assert reference['status']=='completed';baseline_by_id={x['id']:x for x in reference['records']}\nplan=json.loads((O/'analysis_plan.json').read_text());")
a=s.index("   frameout=OUT/'input_frames'");b=s.index('   note=',a)
s=s[:a]+'''   frameout=O/'inference'/'input_frames'/row['clip_id']/ident
   ref=baseline_by_id[ident]
   controls={k:info[k]==ref['media'][k] for k in ['source_indices','segment_local_indices','width','height','sampled_rgb_sha256','clip_times_seconds','original_source_pts_seconds']}
   assert all(controls.values()),controls
   assert (frameout/'input_sheet.jpg').is_file()
'''+s[b:]
s=s.replace('JSON의 t는 이 부분의 0~','근거 시점은 이 부분의 0~').replace('초 범위 또는 null만 사용하세요.','초 범위의 대략 시각이며 모르면 판단불가로 쓰세요.')
s=s.replace('rec=dict(id=ident,','rec=dict(control_checks=controls,id=ident,')
(O/'infer_observations.py').write_text(s);print('Observation pass prepared; structured pass remains preserved')
