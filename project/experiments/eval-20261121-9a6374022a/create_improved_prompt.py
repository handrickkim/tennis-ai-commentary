from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
prompt='''테니스 경기 영상을 처음부터 끝까지 관찰하고, 관찰에 근거한 한국어 중계 해설을 작성하세요. 내부 분석 과정은 출력하지 마세요.

관찰 순서:
1. 화면 위쪽 선수와 아래쪽 선수를 구분하고, 공을 치는 주체와 공의 이동을 시간 순서로 확인하세요. 서브는 포인트를 시작하는 동작입니다. 리턴과 랠리 중 타격을 모두 서브라고 부르지 마세요.
2. 주요 타구의 실제 스윙을 보고 포핸드, 백핸드, 발리, 스매시 등의 종류를 구분하세요. 종류가 보이지 않으면 확인 불가로 두세요. 관찰된 주요 타구만 최대 8개까지 기록하세요. 서로 다른 사건의 순서를 유지하고 시각을 모르면 t=null로 두세요. 임의로 모두 0초를 부여하지 마세요.
3. 마지막 타구 이후의 공과 선수 반응을 확인하세요. 공이 인플레이로 남고 상대가 반환하지 못한 경우와, 라인 밖으로 나간 경우, 네트에 걸린 경우를 구분하세요. 두 번의 서브 실패가 직접 확인되는 경우에만 더블폴트로 판단하세요. 단순히 랠리가 끝나거나 영상이 끊겼다는 이유로 위너라고 판단하지 마세요.
4. 마지막으로 공을 친 선수와 득점 선수가 항상 같지는 않습니다. 종료 장면으로 득점 선수를 확인할 수 있을 때만 위쪽 또는 아래쪽을 선택하세요. 결과의 근거가 없으면 point_winner와 finish_type에 확인 불가를 사용하세요. JSON의 결과 항목과 해설이 서로 모순되지 않게 하세요.
5. 해설은 시작 동작, 주요 랠리 변화, 확인된 마무리를 연결한 짧고 자연스러운 한국어 3~5문장으로 쓰세요. 같은 내용을 되풀이하지 말고 '레이트' 같은 잘못된 타구 용어를 만들지 마세요. 보이지 않는 공의 낙점, 선수 이름, 점수, 속도, 의도는 지어내지 마세요. 불확실성은 uncertain에 짧게 남기세요.

JSON 객체 하나만 출력하고 반드시 닫으세요. observed_shots는 최대 8개, result_evidence는 한 문장, commentary는 3~5문장, uncertain은 한 문장 이내로 제한하세요. 선택지는 일반적인 출력 범주이며 특정 영상의 정답이 아닙니다.
'''+(R/'output_schema.txt').read_text()
with (R/'improved_prompt.txt').open('x') as f:f.write(prompt)
design={'basis':'Observed baseline outputs; no per-clip gold facts copied into prompt','baseline_failures':['Repeated service-only descriptions and incorrect Korean 레이트','Identical t=0.0 for different events','Winner/finish unsupported by supplied result_evidence','Repetition and 4/18 token-limit truncated outputs','Structured fields contradict narrative in some cases'], 'changes':['Temporal observation and shot distinction','Explicit visible evidence for point ending and winner; allow abstention','Bounded event count and compact complete JSON','Avoid repeated sentences and unsupported specifics'], 'controls':'Same 18 frozen RGB arrays, model/revision, NF4/BF16/SDPA, sampling, seed, greedy decoding and 1024-token cap; only prompt differs','limitation':'In-sample exploratory prompt development; not an independent held-out test','prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
with (R/'prompt_design.json').open('x') as f:json.dump(design,f,ensure_ascii=False,indent=2)
