_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
O=Path(__file__).resolve().parent
R=Path((_WS + '/tennis-commentary/rally-20261119-1uEd7X'))
prompt='''테니스 영상에 실제로 보이는 동작만 한국어 중계 초안으로 작성하세요. 화면을 시간 순서대로 살펴보고, 가까운 선수의 준비, 이동, 라켓 스윙 중 분명한 동작을 골라 설명하세요. 서로 다른 동작을 짧은 두 문장으로 쓰되, 근거가 부족하면 한 문장으로 끝내세요. 같은 말이나 비슷한 설명을 반복하지 마세요.
사실 판단 규칙:
- 인물은 화면 가까운 선수 또는 화면 먼쪽 인물로 지칭하세요. 네트 앞인지 베이스라인인지 분명하지 않으면 위치를 단정하지 마세요. 옆 코트나 대기 인물을 상대 선수로 단정하지 마세요.
- 두 사람이 보이거나 스윙을 반복하는 것만으로 같은 공을 주고받는 랠리라고 단정하지 마세요. 공의 연속 이동이 보이지 않으면 반환, 라켓 접촉, 바운드, 득점 결과를 서술하지 마세요.
- 선수 이름, 점수, 세트, 승패, 득점, 인아웃, 정확한 타구 수, 구속, 회전, 전술 의도는 쓰지 마세요. 자막과 원본 파일명도 그러한 판단의 근거로 삼지 마세요. 측정 없이 빠르다거나 정확하다고 평가하지 마세요.
- 확인할 수 없는 정보는 먼저 단정한 다음 취소하지 말고, 불확실 항목에서만 설명하세요. 빈 내용을 늘리지 말고 자연스러운 한국어로 끝맺으세요.
다음 두 줄만 출력하세요.
중계: 관찰 가능한 동작을 한두 문장으로 설명.
불확실: 이 영상에서 공의 연속 교환, 먼쪽 인물의 동작 또는 랠리 경계를 확인할 수 있는지 한 문장으로 설명.'''
(O/'improved_prompt.txt').write_text(prompt)
s=(R/'infer.py').read_text()
a=s.index("prompt='''");b=s.index("(OUT/'prompt.txt')",a)
s=s[:a]+'prompt=(O/\'improved_prompt.txt\').read_text()\n'+s[b:]
s=s.replace("(O/'rally_candidates.json')", "(Path('$TENNIS_WORKSPACE/tennis-commentary/rally-20261119-1uEd7X')/'rally_candidates.json')")
s=s.replace('[(64,448),(32,320)]','[(64,448)]')
s=s.replace("selected=[r for r", "baseline=json.loads(Path('$TENNIS_WORKSPACE/tennis-commentary/rally-20261119-1uEd7X/inference/results.json').read_text()); baseline_by_id={r['id']:r for r in baseline['records']}\n selected=[r for r")
s=s.replace("assert int(batch['input_ids'].shape[-1])<5000", "assert int(batch['input_ids'].shape[-1])<5500\n    reference=baseline_by_id[ident]\n    controls={k:media[k]==reference['media'][k] for k in ['source_indices','source_fps','width','height','sampled_rgb_sha256','video_grid_thw','video_tokens']}\n    controls['frames']=frames==reference['frames'];controls['max_side']=side==reference['max_side']\n    controls['clip_path']=str(path)==reference['clip']\n    assert all(controls.values()),controls")
s=s.replace('rec=dict(id=ident,','rec=dict(control_checks=controls,id=ident,')
(O/'infer_improved.py').write_text(s)
print(O/'infer_improved.py')
