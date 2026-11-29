from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());plan=J(R/'experiment-plan.json');S=J(R/'comparison_summary.json');data=J(R/'G0_existing_greedy/results.json');P={(r['clip_id'],r['stage']):r for r in data['records']};reviews=J(R/'qualitative_review.json');V={(r['clip_id'],r['stage']):r for r in reviews['reviews']};refs={g['clip_id']:g for g in J(R/'reference_after_inference.json')['records']};preserve=J(R/'preservation-verification.json')
L=[]
def a(s=''):L.append(s)
a('Qwen3-VL-4B 테니스 중계 — 자연어 출력 정상화 테스트');a('2026-11-21 Asia/Seoul');a('결과 경로: '+str(R));a()
a('결론: 지정한2개 영상에서 A직접해설과 B관찰→해설의6회추론을완료했고 빈응답은0개였다. JSON출력을강제하지않으면 실제한국어문장은생성됐다. 그러나 반복과영상내용/검수정답에맞지않는설명이남아해설품질이나성능이개선됐다고결론내리지않는다. B가A보다낫다는근거도얻지못했다. 전체18개GPU추론은하지않았다.');a()
a('기존 진단과 재사용 범위')
a('진단 경로: '+plan['diagnostic'])
a('기존 output_validation.py의 natural_language 검사는 비어 있지 않은 응답만 확인한다. 이 검사를 참고하되 새로운 natural_language_checks.py에서 자유형식 자연어의 빈값·문장수(추정)·반복 후보·EOS·토큰 상한을 따로 확인했다. 자동형식검사를 사실정확성이나자연스러움확정판정으로사용하지않는다.')
a('forehand_vlm.py의 VideoMetadata/encode_video와기존캐시된64프레임을재사용했다. 기존코드·프레임·라벨·평가결과·설치환경은수정하지않았다. 원본모델응답을 JSON필드로변환하거나중복제거/잘림복구/문자치환하지않았다.');a()
a('입력·모델·생성 설정')
a('영상은 M03_P04와 M04_P03만사용했다. 전체균등64프레임,실제448×256,video_grid_thw=[32,16,28],visualtokens3584개다. A와B관찰의프레임번호·원본시각·RGB해시·processor encoded tensor해시가서로같고기존A와도같다. 영상재추출이나다운로드는없었다.')
a('모델: Qwen/Qwen3-VL-4B-Instruct; 고정 revision ebb281ec70b05090aa6165b016eac8ec08e71b17. $TENNIS_WORKSPACE/tennis-vlm-env와기존로컬모델캐시만사용했다. NF4 double quantization/BF16/SDPA,visual과lm_head양자화제외,실제NF4 Linear252개다.')
a('생성은6회모두동일: do_sample=False(greedy), seed42, max_new_tokens=256,use_cache=True,repetition_penalty=1.0. 상한은직전영상진단과같은256을유지했다. 이번에는디코딩·반복억제·샘플링설정을바꾼추가조건을실행하지않았다. G0_existing_greedy가유일한실행조건이다.')
a('A는영상으로해설을한번생성한다. B는같은영상으로관찰을생성하고,별도텍스트전용요청에고정된B해설지시+두개개행+관찰원문을전달했다. B2의입력은B1원문과SHA256가일치하고 pixel/video tensor가없다. 이전대화나A해설을B2에넣지않았다.')
a('GPU실행기는두영상의라벨없는manifest,요청프롬프트와설정만읽었다. 정답샷순서·득점선수·정답해설은입력하지않았다. 두영상은모두commentary_reviewed=true이며정답은6회실행완료후사후분석에서만읽었다. 모델입력에는clip_id·파일명도텍스트로넣지않았다.');a()
a('사용한 프롬프트 — 사용자 요청 문구 그대로')
for stage,prompt in J(R/'prompts.json').items():a(stage+': '+prompt)
a()
a('출력 형식 비교 — 각 단계2개, 자동검사')
a('항목 | A 직접해설 | B 관찰 | B 최종해설')
keys=[('empty','빈 응답'),('EOS','EOS 종료'),('token_limit','토큰 상한 도달'),('repetition_candidate','반복 후보'),('within2to3sentences','2~3문장(자동 추정)'),('nonrepetitive_EOS_short_format_candidate','EOS·무반복·2~3문장 형식 후보')]
for key,label in keys:a(label+' | '+' | '.join('해당 없음' if S['stages'][st][key] is None else f"{S['stages'][st][key]}/2" for st in ('A_direct','B_observation','B_commentary')))
a('A는두영상모두2~3문장을출력하고EOS로끝났지만M04_P03은같은문장을반복했다. M03_P04는문자반복후보가아니어도문장뜻이비슷하고표현이부자연스럽다. 형식후보1/2를정확한해설1/2로해석하지않는다.')
a('B의관찰2개는모두반복후256상한에걸렸다. M03_P04의B2는반복을이어가며상한에걸렸고, M04_P03의B2는2문장EOS이나실제포인트맥락과맞지않는다. 빈해설문제는이번두영상에서재현되지않았지만, 신뢰할만한관찰/중계로정상화됐다고볼수없다.')
a('문장수는구두점·개행기준이며의미상정상문장인지판정하지않는다. 반복검사는동일문장과word4gram/char12gram후보를쓰므로동의어를이용한의미반복이나자연스러움은별도검토했다. 과거진단의정상2문장/반복2응답으로검사기의회귀확인을남겼다.');a()
a('영상·단계별 생성 기록')
a('영상 | 단계 | 생성 토큰 | 종료 | 생성 초 | 관측 GPU peak MiB')
for cid in ('M03_P04','M04_P03'):
 for stage in ('A_direct','B_observation','B_commentary'):
  r=P[cid,stage];a(f"{cid} | {stage} | {r['generation_stats']['generated_tokens']} | {r['generation_stats']['finish_reason']} | {r['generation_seconds']:.2f} | {r['memory']['sampled_device_peak_mib']}")
a('토큰 수는생성된EOS를포함하고입력토큰과분리해저장했다. 생성출력의prefix가input_ids와같음을assert한후input길이이후만decode했다. raw_with_special_tokens와generated_token_ids도보존했다. M03_P04 B2끝의replacement문자는상한에서잘린원문이며고치거나숨기지않았다.')
a(f"A 총생성시간{S['stages']['A_direct']['generation_total_seconds']:.2f}초, B관찰+해설총생성시간{S['B_pipeline_generation_seconds']:.2f}초다. 전처리/로딩제외CUDA동기화generate시간이다. 출력길이와호출횟수가달라순수속도비교는아니다. GPU전체피크는200ms관측치라순간최댓값을놓칠수있고Torch allocated/reserved도각레코드에저장했다. 오류/OOM은0이다.");a()
a('사후 정답 대비 및 두 단계 충실성 평가')
a('방법: 검수정답문장·샷순서및기존입력프레임대비AI참고분석이다. 새사람영상검수는수행하지않았고상태는미검수다. 정답미언급만으로실제영상에없는정보라고단정하지않는다.')
for cid in ('M03_P04','M04_P03'):
 a(cid+' 검수 정답: '+refs[cid]['commentary'])
 for stage in ('A_direct','B_observation','B_commentary'):
  v=V[cid,stage];a(stage+' 타구/흐름: '+v['shot_match']);a('정합성: '+v['reference_conflict']);a('추가 검수/해석 후보: '+('; '.join(v['unverified_claims']) if v['unverified_claims'] else '별도 구체 주장 후보 없음. 다만 정보가 없다는 것이 정확한 해설은 아님'));a('언어 품질: '+v['language_quality']);a('관찰 충실성: '+v['source_faithfulness'])
 a()
a('어느출력에서도서브·포핸드·더블폴트등정답의구체적타구/종료를식별한것을확인하지못했다. 일반적인공치기/상대반응서술을정확한샷인식으로점수화하지않았다. 득점결과를명시하지않았다는이유만으로이를맞힌답으로처리하지않았다.')
a('M04_P03의검수정답은두서브실패로랠리가없는포인트다. A의상대방이공을쳤다는설명과B의공격/받아들이기흐름은정상랠리처럼중계하면정답맥락과맞지않는다. 실제포인트전후의공잡기나후진/상대반응이영상에있는지는정답텍스트만으로확정하지않고사람이원본을확인해야한다.')
a('M04_P03 B2는B1의공격/빠른움직임은가져왔지만정확한스피드,계속압박,상대가주의를기울이는듯하다는정확성·심리해석을추가했다. 읽히는문장을만든것이관찰에충실하거나실제포인트를맞힌것을보장하지않는다.')
a('따라서선택한두영상에서A의EOS완결성은더안정적이었으나두단계B의사실성개선근거는없다. 관찰의반복/오인이B2로전파됐고새해설이그오류를교정하지못했다. 두사례만으로일반성능우열이나독립평가성능을주장하지않는다.');a()
a('실제 모델 출력 전체 — 원문 그대로')
for cid in ('M03_P04','M04_P03'):
 for stage in ('A_direct','B_observation','B_commentary'):
  r=P[cid,stage];a('===== '+cid+' / '+stage+' / G0_existing_greedy =====');a('----- BEGIN EXACT MODEL OUTPUT -----');a(r['output']);a('----- END EXACT MODEL OUTPUT -----');a()
a('별도 RAW_OUTPUTS.txt와각단계개별TXT도동일원문이며JSONL에는입력·토큰·EOS·메모리까지있다. 반복구간을생략하거나문법을고치지않았다.');a()
a('저장 파일 및 후속 판단')
for f,desc in [('RAW_OUTPUTS.txt','6개모델응답전체원문과토큰/종료사유'),('predictions.jsonl','G0 6회입력·전체응답·토큰IDs·검사·시간·GPU기록'),('natural_language_comparison.xlsx','설정/형식비교/원문및검토6/사후참조2/입력통제2,5시트'),('comparison_summary.json','빈값·반복·문장수·시간요약'),('qualitative_review.json','포인트별AI참고사실성·언어품질·추가해석검토'),('G0_existing_greedy/A_direct/','A두영상개별원문TXT·메타데이터JSON'),('G0_existing_greedy/B_observation/','B1두영상전체관찰원문'),('G0_existing_greedy/B_commentary/','B2두영상개별해설원문'),('G0_existing_greedy/gpu-samples.csv','GPU관측원자료'),('frame_sheets/','기존64프레임및동작후보시트복사'),('input_and_no_leakage_audit.json','동일픽셀·정확한B1→B2·레이블비입력확인'),('natural_language_checks.py / natural_check_regression.json','자유형식검사와실제기존응답회귀확인'),('run_natural_language.py / prompts.json','새실험실행기·사용자원문프롬프트'),('preservation-verification.json / deliverable-validation.json','기존파일보존및산출물검증')]:a(f+' — '+desc)
a('이번최소테스트는빈JSONcommentary우회후한국어텍스트생성이가능한지확인한것이다.2개영상의형식/내용문제가남아있으므로전체18개추론이나성능개선확정을하지않았다. 추가생성설정실험·패키지설치·모델다운로드·파인튜닝도하지않았다.')
a(f"기존프로젝트/진단/core의 {preserve['protected_existing_files']:,}개파일크기·mtime·SHA256가유지되고누락0이다. 재사용forehand_vlm.py도변경없다. GPU추론프로세스는모두종료했다.")
with (R/'REPORT.txt').open('x',encoding='utf-8') as f:f.write('\n'.join(L)+'\n')
print('Full report saved including all six exact raw responses.')
