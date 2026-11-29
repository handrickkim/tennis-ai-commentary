from pathlib import Path
from collections import Counter
import hashlib,json,statistics
R=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text())
JL=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def writej(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
S=J(R/'comparison_summary.json');modes=('A_uniform','B_endfocus')
E={m:{e['clip_id']:e for e in JL(R/m/'evaluation_objective.jsonl')} for m in modes}
P={m:{e['clip_id']:e for e in J(R/m/'results.json')['records']} for m in modes}
M={m:{e['clip_id']:e for e in JL(R/(m+'-manifest.jsonl'))} for m in modes}
G={g['clip_id']:g for g in JL(R/'dataset-snapshot.jsonl')};sampling=J(R/'sampling-audit.json')
common=[cid for cid,e in E['A_uniform'].items() if e['json_parse_success'] and E['B_endfocus'][cid]['json_parse_success']]
common_scores={m:{k:sum(E[m][cid][k] for cid in common) for k in ('winner_correct','finish_correct')} for m in modes}
restored=[cid for cid,e in E['A_uniform'].items() if not e['json_parse_success'] and E['B_endfocus'][cid]['json_parse_success']]
evidence_unknown={m:[cid for cid,e in E[m].items() if not e['result_evidence'] or e['result_evidence']=='확인 불가'] for m in modes}
text_unknown={m:[cid for cid,e in E[m].items() if e['predicted_commentary']=='확인 불가'] for m in modes}
analysis={'evaluated_clips':11,'unreviewed_excluded':7,'in_sample_exploratory':True,'common_complete_json':{'count':len(common),'clip_ids':common,'scores':common_scores,'note':'Post-hoc diagnostic subset; primary denominator remains all 11 reviewed clips, not a replacement headline metric'},'restored_complete_json_clips':restored,'result_evidence_unknown_clips':evidence_unknown,'commentary_unknown_clips':text_unknown,'primary_interpretation':'B end accuracy 7/11 vs A5/11 is complete-output recovery and majority-winner behavior, not demonstrated discrimination of point endings. Winner accuracy unchanged.','A_reproduced_prior_outputs_exactly':J(R/'baseline-reproducibility.json')['exact_outputs'],'classification_change_common_json':{'winner':sum(E['A_uniform'][cid]['predicted_point_winner']!=E['B_endfocus'][cid]['predicted_point_winner'] for cid in common),'finish':sum(E['A_uniform'][cid]['predicted_finish_type']!=E['B_endfocus'][cid]['predicted_finish_type'] for cid in common)},'case_analysis':[],'previous_doublefault_bias':{'evidence':J(R/'previous-failure-audit.json'),'conclusion':'Under identical uniform visual inputs, the old improved prompt shifted outputs to doublefault for all 11 reviewed clips. In the new baseline-prompt B run, all reviewed outputs are winner instead. Prompt-associated class anchoring is plausible; the specific phrase or sole root cause has not been causally isolated.','not_claimed':'This experiment does not prove sampling is the sole cause or that model visual tensors are absent.'},'recommendation':{'default_next_experiment_input':'A_uniform as reproducible full-flow control; do not replace with B as a proven accuracy improvement','B_role':'Secondary diagnostic condition for end-scene visibility and output completion','next_diagnostic':'Separate full-context and a short end-window as independent views; verify end-event visibility/timestamp mapping before considering higher-resolution/crop controls. Untested proposal; not executed.'},'human_video_review_status':'미검수'}
case_notes={
'M04_P02':{'reference':'아래쪽 포핸드 드롭샷과 양쪽 포핸드 발리 이후 아래쪽 백핸드 슬라이스가 네트에 걸려 위쪽 득점','observation':'A와 B 모두 아래쪽 위너로 판단. B에도 드롭샷·발리·네트 실수에 해당하는 타구 설명이 없다. 마지막4초 표본은 15개에서48개로 늘었으나 해당 오인을 해소하지 못했다.','limitations':'48개가 모두 타격 장면인 것은 아니다. 포인트 뒤 정지/이동 프레임도 포함된다. 초반16프레임은 앞선 드롭샷을 놓칠 수 있다. 공의 네트 접촉 시각은 원본 영상 사람이 추가 검수해야 한다.'},
'M04_P03':{'reference':'아래쪽의 첫째·둘째 서브 폴트로 랠리 없이 위쪽 득점','observation':'A와 B 모두 아래쪽 위너. B는 실제 폴트를 서비스가 상대 선수를 넘어 승점으로 인정된 장면처럼 설명한다. 이전 개선 프롬프트는 더블폴트 범주만 맞고 득점 방향은 반대로 판단했다.','limitations':'B의 마지막4초는 두 번째 서브 및 이후를 강조하며 첫 번째 서브는 앞16프레임에 의존한다. 상대 리턴 동작, 두 실패 여부와 득점 주체를 분리하는 추론이 여전히 안 됐다.'},
'M02_P03':{'reference':'발리·로브·스매시를 거쳐 아래쪽 백핸드 발리 위너로 득점','observation':'A/B의 결과 필드는 아래쪽 위너로 맞지만 B 해설에는 위쪽이 포인트를 잡았다는 반복 문장도 있어 JSON·해설이 충돌한다. 결과 클래스 일치가 전체 해설 정확성을 보장하지 않는다.','limitations':'검수 정답과 생성 텍스트 비교에 근거한 판단이다. 사람의 전체 영상 재검수와 구분한다.'},
'M02_P04':{'reference':'긴 랠리 후 아래쪽 포핸드 위너','observation':'B 결과는 위쪽 위너이지만 근거와 해설은 위쪽 서비스가 아웃됐다고 한다. 실제 정답과도 다르고 출력 내부도 모순된다.','limitations':'선수별 마지막 타구·득점 방향·종료 범주를 각각 검증해야 한다.'},
'M03_P01':{'reference':'아래쪽 서브로 시작해 긴 랠리 후 위쪽 포핸드 다운더라인 위너','observation':'B는 위쪽 위너 필드만 맞고 result_evidence와 commentary를 모두 확인 불가로 출력했다. 정확도 점수는 규칙대로 주되 올바른 중계 해설 성공으로 해석하지 않는다.','limitations':'근거 없는 결과 필드가 우연히 맞는 문제와 실제 영상 관찰의 성공을 구분한다.'},
'M03_P02':{'reference':'긴 랠리 후 아래쪽 백핸드 위너','observation':'A의 잘린 JSON이 B에서는 완전해져 종료 방식 점수만 증가했다. 득점은 여전히 위쪽으로 틀렸고 B의 해설·근거는 확인 불가이다.','limitations':'파싱 복구에 따른 증가이며 타구/랠리 이해 향상 근거는 없다.'},
'M03_P04':{'reference':'아래쪽 서브·위쪽 포핸드 리턴·아래쪽 세 번째 포핸드 위너','observation':'A의 잘린 JSON이 B에서 완전해져 위너 점수를 받았지만, 위쪽 득점 오인은 남고 서비스 설명만 반복한다.','limitations':'원래 A 원문에도 위너 필드는 있었지만 완전 JSON이 아니므로 주평가에서는 점수를 주지 않았다.'}}
for cid,note in case_notes.items():
 row={'clip_id':cid,**note,'human_video_review_status':'미검수','comparisons':{}}
 for m in modes:
  e=E[m][cid];row['comparisons'][m]={'predicted_winner':e['predicted_point_winner'],'predicted_finish':e['predicted_finish_type'],'winner_correct':e['winner_correct'],'finish_correct':e['finish_correct'],'json_valid':e['json_parse_success'],'raw_output':P[m][cid]['output'],'frame_sheet':M[m][cid]['frame_sheet'],'source_indices':M[m][cid]['source_indices']}
 analysis['case_analysis'].append(row)
writej(R/'failure_analysis.json',analysis)
L=[]
def a(s=''):L.append(s)
a('Qwen3-VL-4B 테니스 중계 AI — 영상 입력 방식 개선 실험')
a('2026-11-21 Asia/Seoul')
a('저장 경로: '+str(R));a()
a('36회 추론(A18/B18)을 모두 완료했고 실패·OOM은 0회다. A는 이전 Baseline의 18개 원문을 모두 정확히 재현했다. B는 JSON 정상 출력과 종료 필드 채점률을 높였지만, 종료 유형을 전부 위너로 분류했다. 실제 종료 상황 구분이나 주요 타구 인식 향상은 입증되지 않았다. 다음 실험의 기준 입력은 전체 흐름을 유지하는 A를 권한다. B는 종료 장면 집중의 보조 진단 조건으로 유지한다.');a()
a('기존 실험 확인 및 통제')
a('기존 실험: $TENNIS_WORKSPACE/tennis-commentary/experiments/eval-20261121-9a6374022a/')
a('프로젝트의 기존 GPU Conda와 캐시를 재사용했다. 설치·다운로드·파인튜닝은 수행하지 않았다. 기존 forehand_vlm.py의 encode_video, generate, VideoMetadata와 기존 실험 실행기를 새 폴더에서 재사용했다. 기존 코드 파일은 수정하지 않았다.')
a('모델 Qwen/Qwen3-VL-4B-Instruct; 고정 revision ebb281ec70b05090aa6165b016eac8ec08e71b17. NF4 double quantization, BF16, SDPA, visual/lm_head 양자화 제외, 실제 NF4 Linear252개. 단일 RTX4070(12282MiB)에 모델 하나씩 로딩했다.')
a('기존 Baseline 프롬프트를 바이트 단위로 그대로 사용했다. SHA256=1ac093a843227e8f454c5ece67e46a1c6946fc818f5836b4c337a7878dd8047e. 개선/더블폴트 편향 프롬프트는 이번 추론에 사용하지 않았다.')
a('do_sample=False(greedy), max_new_tokens=1024, seed42, use_cache=True. 두 조건의 inherited generation_config, processor config, 라이브러리 버전도 일치한다. 동일 영상·64프레임·448×256·시각 토큰3584개, video_grid_thw=[32,16,28]를 유지했다.')
a('모델에는 영상 픽셀과 실제 프레임 시각/FPS, 일반 Baseline 요청만 입력했다. 정답 shot_sequence/commentary/득점/종료/검수 플래그를 입력하지 않았으며 clip_id나 파일명을 텍스트 요청에 넣지 않았다. 추론기는 레이블 없는 조건별 manifest만 읽고 정답은 별도 평가기에서 읽었다.');a()
a('입력 A/B 정의')
a('A_uniform: np.linspace(0,N-1,64).round()로 영상 전체 균등 샘플. 기존 RGB 배열을 그대로 재사용하고 해시를 검증했다.')
a('B_endfocus: 마지막4초 시작 start=N-ceil(4×FPS). 앞구간 [0,start-1]에서16개, 끝구간 [start,N-1]에서48개를 각각 균등 샘플해 시간순으로 합쳤다. 중복 인덱스 없이 총64개이며 마지막 프레임을 포함한다. 4초와16/48 배분은 결과 확인 전에 모든 영상에 동일하게 고정했다.')
a('마지막4초의 A 입력 수는 영상별8~39개이고 B는48개다. B 끝구간 평균 간격은0.0844초(원본30FPS에서 실제 간격은2~3프레임)다. 앞구간의 밀도는 줄어드므로 B가 전체 시간 해상도를 높인 실험은 아니다.')
a(f"B 앞구간 최대 샘플 간격은 영상별 {min(x['B_prefix_max_gap_seconds'] for x in sampling):.3f}~{max(x['B_prefix_max_gap_seconds'] for x in sampling):.3f}초다. 파일의 마지막4초는 실제 포인트 종료 전4초와 같다고 보장할 수 없고 포인트 후 프레임을 포함할 수 있다.")
a('모든 원본 프레임 번호·시각·크기·RGB SHA256는 조건별 manifest에 있다. 실제 모델의 encoded pixel tensor 해시와 input_ids 해시도 기록했으며 18개 전부 A/B가 다르다. 영상 텐서가 바뀌지 않은 가짜 비교는 아니었다. 입력 텐서가 다르다는 것이 모델이 실제 동작을 올바르게 읽었다는 증거는 아니다.')
a('설치된 프로세서는 metadata.frames_indices/FPS로 시각을 계산하며 temporal_patch_size=2의 두 프레임 평균을0.1초 단위로 표시한다. B에도 원래 시각을 그대로 넘겼으며 연속 균등 FPS 영상처럼 시각을 조작하지 않았다. 16/48은 각각2의 배수라 경계에 걸친 프레임 쌍이 없다. 구체적 코드 점검은 input-pipeline-audit.json에 남겼다.');a()
a('평가 범위와 객관적 수치')
a('최종 JSONL의18개 영상 존재·해시·디코딩을 확인했다. commentary_reviewed=true11개만 확정 정답 평가, 나머지7개(M01_P01~P05,M02_P01~P02)는 추론만 저장했다. 정답 없는 경우 임의 정답 처리하지 않았다. 확인 불가와 파싱 실패에는 정답 점수를 주지 않고 전체 검수11개를 분모로 유지한다.')
a('조건 | 이전 Baseline | A_uniform | B_endfocus')
a('득점 선수 정확도 | 3/11(27.27%) | 3/11(27.27%) | 3/11(27.27%)')
a('종료 방식 정확도 | 5/11(45.45%) | 5/11(45.45%) | 7/11(63.64%)')
a('JSON 정상/검수11 | 9/11 | 9/11 | 11/11')
a('JSON 정상/전체18 | 14/18 | 14/18 | 17/18')
a('출력 상한 도달/전체18 | 4/18 | 4/18 | 1/18')
a('타구 종류 집합 micro F1 | 0.3333 | 0.3333 | 0.3333')
a('타구 종류 집합 recall | 0.2000 | 0.2000 | 0.2000')
a('B의 종료 정확도는18.18%p 증가했지만, 증가한 것은 A에서 JSON이 잘렸던 M03_P02/M03_P04의 위너 필드가 완전하게 출력된 효과다. A 원시 응답에도 위너 필드가 있었으나 완전 JSON이 아니어서 주평가에서 점수를 주지 않았다. B가 새로운 종료 사건을 인식해 오류를 고친 사례로 보지 않는다.')
a(f'두 조건 모두 완전 JSON인 {len(common)}개만 보는 사후 진단에서는 A/B 각각 득점3/9, 종료5/9이고 득점·종료 클래스 변화는0개다. 이9개 진단은 선택된 부분집합이며 주평가 분모11개를 대체하지 않는다.')
a('검수11개 정답 종료 분포는 위너7,아웃1,네트 실수2,더블폴트1이다. B의7/11은 위너만 예측하는 다수 클래스 기준선과 정확히 같다. 따라서 전체 종료 유형 판별 성능이 좋아졌다고 결론 내리지 않는다.');a()
a('종료 종류 | 정답 개수 | A 맞힘 | B 맞힘')
for t,v in S['A_uniform']['finish_classification'].items():a(f"{t} | {v['support']} | {v['tp']} | {S['B_endfocus']['finish_classification'][t]['tp']}")
a('A의 완전 JSON9개는 전부 위너, 나머지2개는 파싱 실패다. B의11개도 전부 위너다. 두 조건 모두 아웃·네트 실수·더블폴트 recall=0이며, 이 유형을 한 번도 예측하지 않아 precision은 산출 불가다.');a()
a('포인트별 객관적 비교: W=득점 맞힘/F=종료 맞힘; O=정답,X=오답 또는 파싱 실패')
a('clip_id | 정답(득점/종료) | A W/F | B W/F | 변화')
for cid,e in E['A_uniform'].items():
 b=E['B_endfocus'][cid];fmt=lambda x:('O' if x['winner_correct'] else 'X')+'/'+('O' if x['finish_correct'] else 'X')
 a(f"{cid} | {e['gold_point_winner']}/{e['gold_finish_type']} | {fmt(e)} | {fmt(b)} | "+('A JSON 잘림→B 정상; 종료 점수만 추가' if cid in restored else '결과 클래스 채점 변화 없음'))
a('M02_P03,M03_P01,M04_P04는 두 결과 필드가 모두 맞았다. 하지만 B의 M03_P01은 해설과 근거가 확인 불가이고, M02_P03 해설은 결과 필드와 모순되므로 전체 중계 성공으로 세지 않았다.');a()
a('주요 타구 인식')
a('자동 지표는 observed_shots와 검수 shot_sequence에서 타구 종류 집합의 일치를 본 참고 지표다. 프레임·타격 선수·실제 이벤트가 정렬된 타구 인식 정확도가 아니다. 종류 단어만 나온 것을 영상 동작 정답으로 간주하지 않는다.')
a('타구 | 정답 영상 수 | A 종류 일치 | B 종류 일치')
for t,v in S['A_uniform']['per_shot_type'].items():a(f"{t} | {v['gold_clips']} | {v['matched_clips']} | {S['B_endfocus']['per_shot_type'][t]['matched_clips']}")
a('서브를 제외한 포핸드·백핸드·발리·스매시·슬라이스·로브·드롭샷의 종류 일치는 두 조건 모두0이다. 종료 집중이 주요 타구 인식에 도움이 됐다는 근거를 얻지 못했다.');a()
a('우선 실패 사례 분석')
for cid in ('M04_P02','M04_P03','M02_P03','M02_P04','M03_P01','M03_P02','M03_P04'):
 n=case_notes[cid];a(cid+' 정답: '+n['reference']);a('관찰: '+n['observation']);a('한계: '+n['limitations']);a()
a('이전 개선 프롬프트의 더블폴트 편향 원인')
a('기존 두 프롬프트 실험의18개 RGB 해시·프레임 번호·visual grid가 같았음을 재확인했다. Baseline은 위너 위주였지만 개선 프롬프트에서는 검수11개 전체가 더블폴트로 변했다. 개선문에는 두 서브 실패를 직접 확인할 때만 더블폴트라고 하라는 규칙이 추가됐고 실제 응답이 그 문구를 근거처럼 반복했다. 프롬프트의 특정 범주에 끌리는 현상과 영상 근거 부족이 함께 의심된다.')
a('이번 B는 더 촘촘한 종료 장면을 넣어도 Baseline 프롬프트에서는 더블폴트가 아니라 전부 위너로 예측했다. 따라서 이전의 전부 더블폴트 문제를 영상 균등 샘플링 하나의 원인으로 설명할 수 없다. 다만 특정 문장 하나가 단독 원인인지는 해당 문장만 제거하는 별도 통제 실험을 하지 않아 확정하지 않는다. 영상 해상도·정규화·양자화·모델 자체 한계의 기여도도 이번 두 조건만으로 분리하지 못했다.');a()
a('환각·근거 없는 결과와 주관적 검수의 구분')
a('정답 득점/종료와 반대인 완전 JSON 필드를 자동 검출한 클립은 A6/11,B8/11이다. B의 증가에는 A에서 파싱 실패였던2개가 판정 가능해진 영향이 있으므로 전체 환각이 증가했다고 직접 해석할 수 없다. 이 수치는 서술 전체의 환각률도 아니다.')
a('명시적 모순 예: M04_P03의 아래쪽 위너와 서비스가 상대를 넘어 승점이 됐다는 설명은 검수된 더블폴트·위쪽 득점과 다르다. M02_P04의 ‘위쪽 서비스 아웃’ 근거와 위쪽 위너 필드도 서로 양립하지 않는다. M02_P03의 위쪽 포인트 반복은 아래쪽 위너 필드 및 정답과 충돌한다.')
a('B의 검수 대상 중 해설과 결과 근거 모두 확인 불가인 사례: '+', '.join(text_unknown['B_endfocus'])+'. 그래도 결과 필드는 단정되어 있어, 필드 정확도를 관찰 근거의 신뢰성으로 해석할 수 없다.')
a('사람이 전체 원본 영상을 새로 검수한 것은 아니다. 정답에 없는 추가 주장은 곧바로 영상에 없는 정보로 확정하지 않고 후보로 남겼다. 사람 검수 상태는 전부 미검수이며 Excel 환각검수11에서 실제 영상/추출 프레임과 함께 판정할 수 있다. 정답과 생성 텍스트의 비교에 따른 정성 분석은 객관적 클래스 정확도와 구분했다. 자연스러움에 대한 별도 사람 점수는 만들지 않았다.');a()
a('GPU 및 추론 시간: 각18개 전체. generate 구간은 CUDA 동기화 기준이며 전처리·로딩 제외다.')
a('항목 | A_uniform | B_endfocus')
for k,label,fmt in [('generation_total_seconds','총 생성 초','.2f'),('generation_mean_seconds','평균 생성 초','.2f'),('preprocess_mean_seconds','평균 전처리 초','.3f'),('generated_tokens_mean','평균 생성 토큰','.2f'),('sampled_device_peak_mib','GPU 전체 관측 peak MiB','d'),('torch_peak_allocated_gib','Torch allocated peak GiB','.3f'),('torch_peak_reserved_gib','Torch reserved peak GiB','.3f')]:a(label+' | '+' | '.join(format(S[m]['runtime_all18'][k],fmt) for m in modes))
a('GPU 전체 피크는200ms 간격 nvidia-smi 관측치라 순간 피크를 놓칠 수 있다. 영상별 Torch allocated/reserved와 GPU CSV를 함께 보존했다. B의 시간 단축에는 출력 토큰 감소 영향이 있어 같은 길이 생성에서의 속도 향상으로 해석하지 않는다. A의 상한 도달은 M01_P01,M01_P04,M03_P02,M03_P04이고 B는 M01_P03 하나다. B의 잘린 영상은 미검수 대상이므로 정답 평가는 하지 않았다.')
a('추론 오류0/OOM0, 모델은 각 조건별 하나만 로딩했다. 다른 사용자 프로세스를 종료하지 않았다. Transformers video pixel-cap 동작 경고는 로그에 남겼고 A/B grid 및 시각 토큰 수는 같았다. 이를 고치기 위해 기존 환경을 변경하지 않았다.');a()
a('다음 실험에 대한 제안')
a('현재 두 방식 중 다음 실험의 기준 입력은 A_uniform으로 유지하는 것이 타당하다. A는 전체 흐름을 보존하고18/18 원문 재현성이 확인됐다. B의 장점은 출력 완성률 개선과 종료 근처 프레임 확보지만, 유형 구분·득점·주요 타구 개선이 없고 앞부분 밀도를 크게 줄이므로 전체 중계 기본값으로 채택할 근거는 부족하다.')
a('다음에는 전체 흐름과 짧은 종료 구간을 별도 관찰 입력으로 나누고, 실제 종료 사건이 프레임에 포착되는지 먼저 확인하는 진단을 제안한다. 필요하면 공/라켓 가시성을 높이는 해상도·코트 영역 확대를 하나씩 통제해 비교한다. 이는 미실행 제안이며 더 좋다고 검증된 설정이 아니다. 생성 상한이나 프롬프트 변경은 영상 입력 효과와 섞지 말고 별도 실험으로 둔다.')
a('종료 유형의 다수 클래스 기준선, 기권률, JSON 완성률, 공통 정상 출력에서의 판정 변화를 함께 보고해야 한다. 같은11개로 실패를 분석한 탐색 실험이므로 향후 확정 평가는 별도 미사용 경기/포인트에서 해야 한다. 파인튜닝은 실행하지 않았다.');a()
a('저장 파일과 검수 방법')
for f,d in [('A_uniform_predictions.jsonl','전체18개 A 결과, 전체 원문/프레임/시각/시간/메모리/엄격 JSON'),('B_endfocus_predictions.jsonl','전체18개 B 결과, 동일 형식'),('predictions_all.jsonl','두 조건 총36개; mode+clip_id 키'),('endfocus_evaluation.xlsx','11시트: 요약, 포인트11, 전체A/B, 종료 종류별/혼동표, 타구 종류, 샘플링, 재현성, 환각 검수'),('point_comparison_11.csv','검수11개의 간단 비교표'),('comparison_summary.json','정확도/종료 유형별 지표/타구 집합/자원 기록'),('failure_analysis.json','주요7개 사례, 공통 정상 출력9개 분석, 이전 더블폴트 편향 분석'),('hallucination_review_candidates.jsonl','검수11개×2조건의 모순/미확인 주장 검수 후보'),('sampling-audit.json','끝4초 프레임 수/샘플 간격/앞구간 희소화'),('A_uniform-manifest.jsonl / B_endfocus-manifest.jsonl','실제 프레임 인덱스·시각·RGB 해시'),('frame_sheets_A/ / frame_sheets_B/','각 조건 실제 입력64프레임 컨택트시트'),('A_uniform/ / B_endfocus/','개별응답 JSON/TXT, 전체results.json, gpu-samples.csv'),('baseline-reproducibility.json / matched-controls.json','이전A 재현 및 두 조건의 입력/설정 통제'),('input-pipeline-audit.json / previous-failure-audit.json','원본 FPS/프레임 시각 전달 점검과 이전 실패 비교'),('preservation-verification.json / deliverable-validation.json','기존 파일 보존 및 산출물 검증')]:a(f+' — '+d)
a('Excel 포인트별11 시트에서 정답과A/B 해설을 비교하고, 영상·입력 프레임 링크로 해당 자료를 확인한다. 환각검수11 시트의 검수 상태/영상에 없는 정보/메모 칸만 사람이 입력하면 된다. 서버 파일 링크이므로 Windows에서 Excel을 열 경우 서버 접근 또는 경로 변환이 필요하다. 미검수7개에는 정답 점수를 넣지 않았다.')
p=J(R/'preservation-verification.json')
a(f"기존 프로젝트·직전 실험 및 재사용 core의 {p['protected_existing_files']:,}개 파일은 SHA256·크기·mtime가 모두 동일했고 삭제도 없었다. 평가기는 A/B 사이 동일한 해시로 유지됐다. 모델·영상·환경 패키지를 새로 다운로드/설치하지 않았고 기존 LoRA나 결과를 덮어쓰지 않았다. GPU 추론 프로세스는 종료했으며 종료 후 관측 GPU 사용량은52MiB다.")
with (R/'REPORT.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(L)+'\n')
print('REPORT.txt and failure_analysis.json written.')
