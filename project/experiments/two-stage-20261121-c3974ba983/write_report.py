from pathlib import Path
import json,statistics,hashlib
R=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());JL=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
S=J(R/'comparison_summary.json');G={g['clip_id']:g for g in JL(R/'dataset-snapshot.jsonl')};modes=('baseline','stage1','stage2')
E={m:{r['clip_id']:r for r in JL(R/m/'evaluation_objective.jsonl')} for m in modes};P={m:{r['clip_id']:r for r in J(R/m/'results.json')['records']} for m in modes}
hall=JL(R/'reference_conflict_review_candidates.jsonl');server_bad=[r['clip_id'] for r in hall if r['mode']=='stage1' and r['server_reference_check']['known_mismatch']]
notes={
'M02_P03':'기존 Baseline의 득점/종료 필드는 맞았지만 새 관찰은 타구 종류를 모두 판단불가로 두고 발리·로브·스매시를 기록하지 못했다. 2단계 해설은 비어 있고 uncertain에 불명확하다는 문장만 남았다.',
'M02_P04':'1단계는 서버 위쪽만 기록하고 observed_shots를 빈 목록으로 뒀다. 긴 랠리와 아래쪽 포핸드 위너를 확인하지 못했고 2단계는 빈 해설을 반환했다.',
'M02_P05':'실제 아래쪽 서브인데 1단계는 위쪽으로 기록했다. 아웃과 아래쪽 득점은 판단불가, 타구 객체는 종류를 알 수 없는 항목들이다. 2단계는 새로운 시각 정보 없이 이를 보완하지 못했다.',
'M03_P01':'실제 아래쪽 서버를 위쪽으로 기록했고 포핸드·백핸드 랠리와 위쪽 포핸드 다운더라인 위너를 확인하지 못했다. 2단계는 해설을 생성하지 않았다.',
'M03_P02':'서버를 위쪽으로 잘못 기록하고 타구 목록·last_shot을 비웠다. 득점·종료 모두 판단불가이고 2단계도 빈 해설이다.',
'M03_P03':'아래쪽 서브와 포핸드 전개를 확인하지 못하고 서버 위쪽만 단정했다. 2단계에는 이를 교정할 영상 입력이 없었다.',
'M03_P04':'아래쪽 서브를 위쪽으로 기록하고 타구 종류·last_shot·득점·종료를 판단하지 못했다. 서브 플러스 원 공격을 중계할 근거를 1단계가 제공하지 못했다.',
'M04_P01':'서버를 위쪽으로 잘못 기록하고 타구 목록을 비웠다. 실제 백핸드 슬라이스 네트 실수와 위쪽 득점을 식별하지 못했다.',
'M04_P02':'실제 아래쪽 서브인데 위쪽으로 기록했다. 드롭샷·발리와 마지막 네트 실수는 관찰되지 않았고 종료·득점도 판단불가였다. 2단계는 빈 해설과 정보 부족이라는 uncertain만 반환했다.',
'M04_P03':'아래쪽 서버는 맞았지만 더블폴트와 위쪽 득점을 판단하지 못했다. 영상이 타격 종료 전에 끝났다는 uncertainty를 적었으나 실제 끝 장면에 대한 정확성은 사람 영상 검수가 필요하다. 2단계는 이 불확실성을 반복했을 뿐 해설을 생성하지 않았다.',
'M04_P04':'실제 위쪽 득점인데 1단계가 아래쪽이라고 단정한 유일한 검수 대상 득점 응답이다. 2단계는 point_winner 필드 자체를 누락했고 빈 commentary를 반환했다. 이를 2단계의 정답 교정으로 세지 않았다.'}
analysis={'scope':'Reference-reviewed11 only; unreviewed7 predictions preserved without scores','main_result':'No valid nonempty stage2 commentary in this configuration. No demonstrated accuracy improvement.','known_stage1_wrong_winner_clips':['M04_P04'],'stage1_explicit_unknown_winner_count':10,'stage1_explicit_unknown_finish_count':11,'stage1_server_known_mismatch_clips':server_bad,'server_check_is_supplementary_not_baseline_primary_metric':True,'stage2_empty_commentary_count_all18':18,'stage2_missing_outcome_fields_count_reviewed11':11,'accidental_corrections':J(R/'accidental_corrections.json'),'case_notes':[{'clip_id':cid,'analysis':notes[cid],'assessor':'AI-assisted reference/text comparison','human_video_review_status':'미검수'} for cid in G if cid in notes],'failure_chain':['Stage1 supplies no recognized shot types or last_shot on the reviewed11; result mostly unknown and server often wrong','Stage2 has no image information to repair missing observations','Stage2 emits a syntactically valid but incomplete object with empty commentary and uncertain only; schema/instruction failure separate from observation uncertainty'],'hypotheses_not_proven':['Empty/unknown values in prompt schemas may anchor model output','Combined detailed Korean instructions and audit schema may impair compliance','Weak visual grounding may reflect spatial/temporal information, pipeline preprocessing, quantization, or model limitations; none isolated here'],'controls_verified':'Same A RGB, indices, encoded image tensor; fixed revision/NF4/BF16/SDPA/packages. Stage2 receives exact raw model stage1 output only, no new video/gold.','confounds':'Baseline max1024 vs stages512+512 and new prompts/schema; not pure architectural causal comparison','human_video_review_status':'미검수'}
with (R/'failure_analysis.json').open('x',encoding='utf-8') as f:json.dump(analysis,f,ensure_ascii=False,indent=2)
L=[]
def a(s=''):L.append(s)
a('Qwen3-VL-4B 테니스 중계 — 2단계 추론 실험')
a('2026-11-21 Asia/Seoul');a('저장 위치: '+str(R));a()
a('기존 A의18개 결과를 재사용하고 새18개 영상의 관찰→해설36회 GPU 추론을 모두 실행했다. CUDA 오류·OOM은0이다. 그러나 2단계 commentary가18개 모두 빈 문자열이고 결과 필드도 누락되어, 유효한 중계 해설 생성은0/18이다. 이번 설정에서 정확도 개선은 확인되지 않았다. 실행 성공36회와 제품 결과인 해설 생성 성공0회를 구분해야 한다.');a()
a('실험 조건과 정답 분리')
a('기준 실험: $TENNIS_WORKSPACE/tennis-commentary/experiments/endfocus-20261121-f6432a0b54/A_uniform/')
a('모델: Qwen/Qwen3-VL-4B-Instruct; revision ebb281ec70b05090aa6165b016eac8ec08e71b17. $TENNIS_WORKSPACE/tennis-vlm-env와 기존 로컬 캐시를 사용했다. NF4 double quantization, BF16 compute, SDPA, visual/lm_head 양자화 제외, NF4 Linear252개, RTX4070 단일GPU 설정이다. 설치·다운로드·파인튜닝은 없었다.')
a('기존 forehand_vlm.py의 encode_video/generate/VideoMetadata, 기존 입력 manifest 및 Excel writer를 재사용했다. 기존 코드·데이터·결과 파일은 수정하지 않았다.')
a('입력은 A의 전체 균등64프레임 그대로이며 실제448×256, video_grid_thw=[32,16,28], visual tokens3584개다. 영상·원본 프레임 번호·시각·RGB SHA256·processor가 만든 encoded pixel tensor SHA256가 기존 A와18개 전부 일치했다.')
a('1단계는 영상과 일반 관찰 지시만 받고 server_position, observed_shots, last_shot, finish_type, point_winner, uncertainty를 생성했다. 주요 타구 최대8개와 짧은 설명으로 제한했다. 추가 confirmed_rally_shot_count는 영상 전체에서 타격을 실제로 셀 수 있을 때만 정수, 그렇지 않으면 null로 두도록 했다. 이는 긴 랠리 표현 조건을 추적하기 위한 모델 관찰값이며 정답 타구 수를 제공한 것이 아니다.')
a('2단계에는 고정된 일반 해설 지시와 1단계가 직접 생성한 원문 문자열만 전달했다. 영상·프레임·파일명·clip_id·정답·이전 Baseline 해설은 주지 않았다. actual batch에 pixel/video 키가 없고 input_observation_raw 및 SHA256가1단계 output과18개 모두 같음을 검증했다. 1단계가 잘린 경우에도 내용을 복구하지 않고 원문 그대로 전달해 판단불가로 처리하도록 했다.')
a('2단계 출력은 commentary와 그 해설에서 명시한 득점·종료·타구를 확인할 audit 필드를 요청했다. 이는 기존 평가 규칙을 재사용하고 단계별 변경을 추적하기 위한 설계다. 평가 필드와 실제 문장이 모순될 경우 별도 검수가 필요하며 자동으로 고치지 않는다.')
a('정답 JSONL/Excel·샷 순서·득점·정답 해설은 추론기가 읽지 않는다. 정답은 추론 후 평가 프로세스에서만 읽었다. preflight-audit.json과 input-controls-and-leakage-audit.json에 확인 결과를 저장했다.');a()
a('생성 설정과 비교 한계')
a('동일 모델 revision/quantization/compute dtype/attention, seed42, greedy(do_sample=False), use_cache=True를 유지했다. Baseline은 한 번에1024토큰, 새 방식은1단계512+2단계512토큰으로 제한했다. 합계 상한은1024지만 단계별 상한과 프롬프트·출력 스키마·요청 문장 수가 다르다. 따라서 구조 분리 효과만을 인과적으로 분리한 실험은 아니다.')
a('2단계는1단계에 없는 기술·방향·득점·점수 등을 추가하지 말고, 결과가 불명확하면 단정하지 않도록 요청했다. confirmed_rally_shot_count가 정수10 이상일 때만 긴 랠리 표현을 허용했다. 검수11개에서 이 값은 모두 null이었고 실제2단계 해설도 모두 비어 있었다. 긴 랠리를 쓰지 않았다는 점을 해설 품질 향상으로 보지 않는다.');a()
a('평가 범위')
a('commentary_reviewed=true인11개만 확정 정답 평가에 포함했다. 나머지7개(M01_P01~P05,M02_P01~P02)는 추론 결과만 보존하고 모든 정답 기반 평가·오류 교정 판단에서 제외했다. JSON 형식이나 토큰 수 같은 실행 품질은 전체18개에 대해 기록했다.')
a('기존 평가기의 정규화·정확도·타구 종류 집합·완전 첫 루트 JSON 파싱 규칙을 그대로 재사용했다. CLI 조건명만 바꿨고 평가기 해시를 사전에 고정했다. 불명/누락/파싱 실패에 정답 점수를 주지 않고 확정 정답11개를 분모로 유지한다. 임의로 누락된 point_winner를 판단불가 문자열로 채우거나 잘린 JSON 내부 객체를 정상 답으로 쓰지 않았다.');a()
a('주요 비교: 검수 완료11개')
a('항목 | Baseline A | 1단계 관찰 | 2단계 해설')
a('득점 선수 정확도 | 3/11(27.27%) | 0/11(0%) | 0/11(결과 필드 누락)')
a('종료 방식 정확도 | 5/11(45.45%) | 0/11(0%) | 0/11(결과 필드 누락)')
a('주요 타구 종류 집합 micro F1 | 0.3333 | 0 | 0')
a('타구 종류 집합 recall | 0.2000 | 0 | 0')
a('득점 명시적 판단불가 | 0/11 | 10/11(90.91%) | 0/11(대신11개 필드 누락)')
a('종료 명시적 판단불가 | 0/11 | 11/11(100%) | 0/11(대신11개 필드 누락)')
a('득점·종료 필드 누락 | 0/11 | 0/11 | 11/11')
a('루트 JSON 파싱 실패 | 2/11 | 0/11 | 0/11')
a('1단계 득점 응답은 M04_P04의 아래쪽1개뿐이며 실제 위쪽 득점과 반대다. 나머지10개는 판단불가다. 종료는11개 모두 판단불가이므로 실제 종류를 맞힌 명시 응답이 없다. 2단계의0/11은11개를 명시적으로 오판한 것과 다르며, 결과 필드를 출력하지 못해 정답이 없는 상태다.')
a('2단계에는 uncertain에 자연스러운 불확실성 문장이 있는 경우가 있지만 commentary는 빈 문자열이다. uncertain을 해설로 바꾸거나 없는 outcome 필드를 추정하여 점수를 주지 않았다.');a()
a('JSON 완성률과 유효 해설: 전체18개')
a('항목 | Baseline A | 1단계 | 2단계')
a('루트 JSON 문법 완성 | 14/18 | 16/18 | 18/18')
a('필수 스키마 및 기본 내용 검사 통과 | 14/18 | 16/18 | 0/18')
a('파싱된 비어 있지 않은 commentary | 14/18 | 해당 없음 | 0/18')
a('상한 도달 | 4/18 | 2/18 | 0/18')
a('1단계 형식 실패는 미검수 영상 M01_P02/M01_P03이며512토큰에서 잘렸다. 검수11개는 모두 완전 JSON이었다. 그러나 정상 구조를 갖췄다는 것이 유용한 관찰을 의미하지 않는다. 검수11개는 구체적 타구 종류를 한 개도 제공하지 못하고 last_shot도 모두 null이었다.')
a('2단계는 전부 {commentary:빈 문자열, uncertain:불명확성} 형태의 짧은 JSON을 반환했다. point_winner/finish_type/observed_shots/result_evidence를 빠뜨리고 해설도 비었으므로 문법 정상18/18을 해설 생성 성공으로 보고하지 않는다.');a()
a('포인트별 오류 추적')
a('clip_id | 정답 득점/종료 | Baseline 득점/종료 | 1단계 득점/종료 | 2단계')
for cid,g in G.items():
 if cid not in E['stage1']:continue
 b,o=E['baseline'][cid],E['stage1'][cid]
 a(f"{cid} | {b['gold_point_winner']}/{b['gold_finish_type']} | {b['predicted_point_winner'] or '파싱 불가'}/{b['predicted_finish_type'] or '파싱 불가'} | {o['raw_predicted_point_winner']}/{o['raw_predicted_finish_type']} | 빈 해설·결과 필드 누락")
a()
for cid in ('M04_P02','M04_P03','M04_P04','M02_P03'):
 a(cid+': '+notes[cid])
a('나머지 포인트의 근거와 전체 단계 원문도 failure_analysis.json, stage_trace_reviewed11.jsonl 및 Excel에 보존했다.');a()
a('1단계가 틀렸지만2단계가 우연히 맞은 경우')
a('명시적인1단계 오답→2단계 정답:0건. 1단계 판단불가/누락→2단계 정답:0건. 단계 전이는11개 확정 정답만 검사했다. M04_P04는1단계 오답→2단계 필드 누락이며 교정이 아니다. accidental_corrections.json에 두 유형을 분리해 빈 목록과 판정 기준을 남겼다. 미검수7개에는 이 판정을 하지 않았다.');a()
a('구체적 사실·환각에 대한 평가')
a('같은 기존 자동 규칙에서 결과 필드가 정답과 명시적으로 충돌한 클립은 Baseline6개,1단계1개,2단계0개다. 그러나1단계는 대부분 기권이고2단계는 해설 자체가 없으므로 이 숫자로 환각 문제가 해결됐다고 결론 내릴 수 없다.')
a('추가 진단으로1단계 서버를 검수된 server_position과 대조했을 때4/11 일치,7/11 불일치였다. 이는 기존 Baseline의 주요 지표를 바꾼 것이 아니라 새 관찰 필드의 참고 진단이다. 오인 클립: '+', '.join(server_bad)+'.')
a('M04_P04의 아래쪽 득점 단정은 정답과 반대인 구체적 사실이다. M04_P03의 영상이 타격 종료 전에 끝났다는 문장은 정답 문장만으로 시각적 참거짓을 완전히 확정하지 않고 영상 검수 후보로 남겼다. 정답이 언급하지 않은 내용을 곧바로 실제 영상에 없는 정보로 단정하지 않았다.')
a('2단계는 새로운 기술·결과를 생성하지 않았지만 유용한 해설도 전혀 생성하지 않았다. 비어 있는 답변을 높은 사실성으로 평가하지 않았다. 사람 검수 상태는 모두 미검수이며 Excel 구체적사실검수11 시트에서 원본 영상과 실제 입력 프레임을 함께 확인할 수 있다.');a()
a('실패 원인 해석')
a('확인된 실패 사슬은 (1)1단계가 구체적 타구·마지막 타구·종료 근거를 공급하지 못함, (2)2단계에는 보완할 새 영상 정보가 없음, (3)2단계가 해설 및 필수 필드를 빠뜨리는 지시/스키마 준수 실패도 함께 발생했다는 것이다. 관찰의 정보 부족과 출력 형식 실패를 분리해야 한다.')
a('프롬프트 스키마의 빈 문자열·판단불가 기본값을 모델이 복제하는 편향, 상세한 한국어 지시와 audit 필드의 부담은 가능한 가설이다. 특정 스키마나 문장만 바꾸는 대조 실험을 하지 않았으므로 단독 원인으로 확정하지 않는다. 해상도·프레임 정보·정규화·양자화·모델 자체 시각 이해 한계의 기여도도 이번 실험으로 분리하지 못했다.')
a('입력 누락 여부는 점검했다. 1단계 encoded pixel tensor는 기존 A와 동일하고,2단계는1단계 원문을 정확히 받았다. 따라서 영상·관찰 문자열이 아예 전달되지 않은 실험은 아니다. 이것만으로 모델이 영상을 정확히 해석했다는 뜻은 아니다.');a()
a('GPU 및 시간: 각 단계18개 전체')
a('항목 | 기존 Baseline(참고) | 1단계 | 2단계')
for k,label,fmt in [('generation_total_seconds','총 생성 초','.2f'),('generation_mean_seconds','평균 생성 초','.2f'),('generated_tokens_mean','평균 생성 토큰','.2f'),('sampled_device_peak_mib','GPU 전체 관측 peak MiB','d'),('torch_peak_allocated_gib','Torch allocated peak GiB','.3f'),('torch_peak_reserved_gib','Torch reserved peak GiB','.3f')]:a(label+' | '+' | '.join(format(S[m]['runtime_all18'][k],fmt) for m in modes))
a(f"새 두 단계 합계 생성 시간은 {S['pipeline']['total_generation_seconds']:.2f}초, 영상당 평균 {S['pipeline']['mean_generation_seconds_per_clip']:.2f}초다. 이것은 모델.generate 구간 합계이고 전처리/로딩은 제외한다. 2단계가 매우 짧은 빈 해설을 출력했으므로 시간 단축을 효율 향상으로 주장하지 않는다.")
a('GPU 전체 피크는200ms 간격 nvidia-smi 관측치이며 순간 피크를 놓칠 수 있다. 단계별Torch 피크/시간/토큰/EOS/상한과 전체 gpu-samples.csv를 저장했다. 모델 하나를 계속 사용했고 2단계에는1단계의 영상 텐서나 KV cache를 전달하지 않았다. 다른 사용자의 프로세스는 종료하지 않았다. Transformers video pixel-cap 동작 안내 경고는 로그에 보존했으며 실제 grid/token은 기존과 동일했다.');a()
a('다음 작업 제안')
a('현재2단계 구성을 기존 Baseline 대신 채택하지 않는다. 우선1단계에서 작은 수의 실제 타구와 마지막 상황을 구별하는지 사람 검수와 짧은 구간 진단으로 확인해야 한다. 관찰이 비어 있으면 해설 모델은 새 사실을 만들어 보충할 수 없다.')
a('2단계는 후속 별도 실험에서 출력 스키마를 단순화하고, 관찰이 불충분할 때 빈 문자열 대신 불확실성을 설명하는 짧은 문장을 생성하도록 검증하는 것이 좋다. 빈 해설·필수 필드 누락을 실패로 처리하는 검증은 유지한다. 이 제안은 아직 실행하거나 개선 효과를 검증한 결과가 아니다.')
a('프롬프트·스키마·단계별 상한 효과를 나눠 통제한 뒤 판단불가 비율과 정답 정확도, 실제 비어 있지 않은 해설의 사실성을 함께 비교해야 한다. 같은11개 실패를 반복 분석한 탐색 실험이므로 독립 최종 성능은 별도 미사용 포인트에서 평가해야 한다. 이번 실험에서는 추가 프롬프트 튜닝 재실행이나 파인튜닝을 하지 않았다.');a()
a('산출물')
for f,d in [('two_stage_evaluation.xlsx','11시트: 비교, 포인트11, 전체 Baseline/stage1/stage2, 판단불가/누락, 오류 전파, 타구, 사실 검수, 입력 통제'),('stage1_predictions.jsonl','18개 관찰 원문/엄격 JSON/스키마 문제/시간/메모리'),('stage2_predictions.jsonl','18개 해설 원문과 정확한1단계 입력/해시/시간/메모리'),('baseline_predictions.jsonl','재사용한 Baseline18개'),('predictions_all.jsonl','Baseline18+신규36=54행, mode+clip_id로 구분'),('evaluation_reviewed11.jsonl','11개×3조건, 미검수7개 점수 없음'),('stage_trace_reviewed11.jsonl','관찰→해설 결과 전이와 추가 사실 후보'),('accidental_corrections.json','오답→정답/불명→정답 별도 집계'),('comparison_summary.json / failure_analysis.json','기계 판독 비교와 포인트별 오류 분석'),('reference_conflict_review_candidates.jsonl','정답 대비 모순 및 사람 영상 검수 후보'),('point_comparison_11.csv','간단 포인트별 비교'),('stage1/ / stage2/','각 개별JSON/TXT와 전체results.json 및 predictions.jsonl'),('stage1_prompt.txt / stage2_prompt.txt','실제 사용 프롬프트'),('gpu-samples.csv / inference.log','GPU 관측/단계별 실행 로그'),('input-controls-and-leakage-audit.json','A 픽셀 일치/2단계 텍스트만/관찰 원문 전달 확인'),('preservation-verification.json / deliverable-validation.json','기존 파일 보존 및 산출물 검사')]:a(f+' — '+d)
a('Excel 포인트별11 시트에서 정답/각 단계 결과/원문을 함께 보고 오류전파11에서 단계별 변경을 확인한다. 구체적사실검수11의 노란 칸은 사람 검수용으로 비워 두었다. 링크는Ubuntu 서버 경로이므로 Windows Excel에서는 서버 접근 또는 경로 변환이 필요하다. 기존 A의64프레임 컨택트시트를 링크로 재사용했으며 원본은 수정하지 않았다.')
p=J(R/'preservation-verification.json');a(f"기존 프로젝트/기준 실험/core의 {p['protected_existing_files']:,}개 파일은 크기·mtime·SHA256 모두 유지됐고 삭제되지 않았다. 평가기는 단계 간 동일한 해시를 유지했다. 모델·영상·패키지 설치/다운로드와 학습은 없었고 GPU 추론 프로세스는 종료했다.")
with (R/'REPORT.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(L)+'\n')
print('REPORT and failure analysis written.')
