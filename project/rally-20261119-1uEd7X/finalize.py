from pathlib import Path
import json,csv,collections,hashlib,zipfile,subprocess,re,datetime
O=Path(__file__).resolve().parent;rows=json.loads((O/'rally_candidates.json').read_text());inv=json.loads((O/'inventory_134.json').read_text());inf=json.loads((O/'inference/results.json').read_text())
assert len(rows)==11 and len(inv)==134
quality={'R002':'단어 빠르게 반복, 토큰 상한에서 종료, U+FFFD 포함. 중계문 사용 불가.', 'R004':'준비姿势의 한자 혼용. 가까운 선수를 네트 앞이라고 서술하지만 대표 프레임에서는 베이스라인 부근에 있어 위치 표현 부정확. 상대와 타구 순서 서술도 검수 필요.', 'R006':'가까운 선수를 네트 앞이라고 서술한 위치 오류. 상대 선수 서술은 구체 근거 부족. 요청한 불확실 항목 누락.', 'R009':'연습 장면이라는 표현은 장면과 부합하나, 두 선수의 라켓 스윙 반복이라는 일반적 서술에 머묾. 반환·타구 수는 실제 영상 대조 필요.', 'R011':'준비姿势의 한자 혼용. 상대가 달린다는 표현과 공이 라켓에 맞아 떨어진다는 주장은 입력 프레임만으로 확정하기 어려움. 작은 공/먼 선수 가시성 한계.'}
metric=[]
for r in inf['records']:
 out=r['output'];metric.append(dict(id=r['id'],frames=r['frames'],width=r['media']['width'],height=r['media']['height'],video_tokens=r['media']['video_tokens'],input_tokens=r['input_tokens'],generated_tokens=r['generation_stats']['generated_tokens'],finish_reason=r['generation_stats']['finish_reason'],generation_seconds=r['generation_seconds'],peak_allocated_MiB=r['memory']['peak_allocated_bytes']/1024**2,peak_reserved_MiB=r['memory']['peak_reserved_bytes']/1024**2,max_sample_gap_seconds=r['media']['max_sample_gap_seconds'],cjk_mixed=bool(re.search('[\u4e00-\u9fff]',out)),uncertainty_section='불확실:' in out,replacement_character='\ufffd' in out,quality_review=quality[r['id']],accuracy_status='예비 시각/텍스트 검토; 독립 정답 비교 미수행'))
with (O/'inference/metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(metric[0]));w.writeheader();w.writerows(metric)
res=['# 기본 모델 실제 생성 결과(원문)','', 'Qwen/Qwen3-VL-4B-Instruct / NF4 / 64 frames / 448 max side / greedy / max_new_tokens=384. 잘림·반복·혼용을 수정하지 않은 원문이다.','']
for r in inf['records']:
 res += ['## '+r['id'],'',f"{r['frames']}프레임, {r['media']['width']}×{r['media']['height']}, {r['generation_stats']['generated_tokens']}토큰, 종료={r['generation_stats']['finish_reason']}",'','```text',r['output'],'```','', '예비 검토: '+quality[r['id']],'']
(O/'inference/responses.md').write_text('\n'.join(res))
# Keep model output separate from any human reference or training label.
review=[]
for r in rows:
 review.append(dict(id=r['id'],source=r['source'],start_seconds=r['start_seconds'],end_seconds=r['end_seconds'],duration_seconds=r['duration_seconds'],clip=r['clip'],category=r['category'],quality=r['quality'],observed=r['observed'],uncertain=r['uncertain'],human_two_player_exchange='',human_continuous_same_ball='',human_match_or_practice='',human_start_end_complete='',human_usable='',human_reference_commentary='',human_notes='',status='검수 필요',split='미지정',session_group=r['session_group']))
with (O/'human_rally_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows(review)
samples=[]
for line in (O/'inference/gpu-samples.csv').read_text().splitlines():
 parts=line.split(',')
 try:samples.append([int(parts[1].strip()),int(parts[2].strip())])
 except (ValueError,IndexError):pass
counts=dict(collections.Counter(r['screening_category'] for r in inv));before=json.loads((O/'protected_before.json').read_text());changes=[]
for root,previous in before.items():
 now={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in Path(root).rglob('*') if p.is_file()}
 changes += [p for p in set(previous)|set(now) if previous.get(p)!=now.get(p)]
assert not changes
# Reconfirm all protected source files against their prior migration/audit hashes.
for r in inv:
 h=hashlib.sha256()
 with Path(r['path']).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 assert h.hexdigest()==r['sha256']
summary=dict(source_file_count=134,short_files_excluded=87,long_files_visually_screened=47,screening_counts=counts,practice_rally_candidate_segments=11,unique_selected_source_files=len(set(r['source'] for r in rows)),total_candidate_seconds=sum(r['duration_seconds'] for r in rows),confirmed_competitive_match_rallies=0,independent_rally_point_count='미확정: 같은 연습 교환의 일부 구간을 포함하므로 11개의 독립 포인트로 산입하지 않음',target_20_to_30_independent_match_rallies_met=False,inference_status=inf['status'],inference_completed=len(inf['records']),eos_outputs=sum(r['generation_stats']['ended_with_eos'] for r in inf['records']),token_limit_outputs=sum(r['generation_stats']['reached_token_limit'] for r in inf['records']),gpu_sampled_peak_used_MiB=max(s[0] for s in samples),gpu_sampled_min_free_MiB=min(s[1] for s in samples),peak_torch_allocated_MiB=max(m['peak_allocated_MiB'] for m in metric),peak_torch_reserved_MiB=max(m['peak_reserved_MiB'] for m in metric),inference_errors=inf['errors'],all_134_source_hashes_unchanged=True,project_and_previous_reviews_unchanged=True,split='미지정',deadline='2026-11-28 19:00 Asia/Seoul')
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
lines=['# 테니스 자동 중계: 랠리 자료 조사 및 Qwen3-VL-4B 기초 추론','', '제출 기한: 2026년 11월 28일 19:00 (Asia/Seoul). 모든 결과는 이 별도 디렉터리에 저장했다.','', '## 핵심 결과','', '**134개 파일을 조사했으나 실제 경기 포인트로 확정한 랠리는 0개다.** 확인된 자료는 대부분 자세·피딩·연습 장면이며, 두 선수의 대응이 보이는 연습 랠리 구간 후보 11개(원본 6개, 총 '+f"{summary['total_candidate_seconds']:.1f}"+'초)를 추출했다. 후보 모두 최종 검수 전이고 동일 공의 연속 교환을 확정한 독립 포인트 수는 미확정이다. 실제 경기 랠리 20~30개 확보 목표는 달성하지 못했다. 부족분을 중복 창 분할로 채우거나 연습 스윙을 경기로 바꿔 세지 않았다.','', '대표 5개로 Qwen3-VL-4B-Instruct 기본 모델을 실제 GPU 실행했다. 생성 실행 5/5 성공, OOM 0건. 그러나 한 응답은 반복 후 잘렸고 다른 응답에도 한자 혼용·위치 오류·근거 부족이 있어 자동 중계 품질이 검증됐다는 결론은 내릴 수 없다.','', '## 134개 조사 범위와 분류','', '이 134개는 고유 장편 원본 134개가 아니라, 원본과 짧은 파생 클립을 합친 파일 수다. 네 기존 폴더의 22/7/102/3개 파일 모두 존재하고 이전 검사 SHA-256과 일치했다. 5초 미만 87개는 길이로 우선 제외했고, 나머지 47개는 전 구간에서 균등 추출한 12프레임 개요로 시각 탐색했다. 선수 원본은 앞선 작업의 세부 프레임 탐색도 참고했으며, 선정 구간은 새 대표 프레임으로 확인했다. 전 프레임의 수동 공 추적이나 모든 랠리 자동 검출을 수행한 것은 아니다.','', '| 분류 | 파일 수 |','| --- | ---: |']
labels={'short_single_stroke_or_processed':'5초 미만 단일 타구/파생 파일(길이 기준 제외)','drill_feeding_or_short_exchange_mixed':'대기·피딩·개별 타구/짧은 교환 혼재, 연속 랠리 미확인','portrait_reencoded_drill':'작은 가로 영상을 세로로 재녹화한 연습 자료','practice_exchange_candidate':'이번 연습 랠리 후보를 추출한 원본','possible_duplicate_practice_session':'동일 세션/내용 중복 가능성으로 보류한 Alcaraz','possible_duplicate_practice_recording':'Captures/Zverev와 중복 가능성 있는 재녹화','single_player_drill':'상대가 보이지 않는 단일 선수 연습'}
for k,n in counts.items():lines.append(f'| {labels[k]} | {n} |')
lines+=['', '경기 점수판이 없다는 사실만으로 경기 여부를 부정한 것은 아니다. 선수 간 연속 교환의 근거, 피딩·대기 정황, 원본의 연습 장면, 같은 장면 재녹화 가능성을 함께 검토했으며 경기 여부가 확실하지 않으면 미확정으로 남겼다. [전체 134개 분류](screening_134.csv)와 scout/의 47개 개요 이미지에 근거를 보존했다.','', '## 후보별 원본 구간 및 품질','', '| ID | 원본 | 구간(초) | 길이 | 대표 추론 | MP4·프레임 |','| --- | --- | --- | ---: | --- | --- |']
for r in rows:
 clip=Path(r['clip']).relative_to(O).as_posix();f1=Path(r['representative_sheets'][0]).relative_to(O).as_posix();f2=Path(r['representative_sheets'][1]).relative_to(O).as_posix()
 lines.append(f"| {r['id']} | {Path(r['source']).name} | {r['start_seconds']:.3f}–{r['end_seconds']:.3f} | {r['duration_seconds']:.1f}초 | {'예' if r['representative'] else ''} | [MP4](<{clip}>) · [앞](<{f1}>) · [뒤](<{f2}>) |")
lines+=['', '모든 구간은 5~15초이며, 30FPS·원본 해상도의 비디오 전용 MP4다. 오디오는 사용하지 않았다. 원본 PTS에 따라 재샘플하여 가변 프레임률의 시간 왜곡을 줄였고, 출력 전 프레임 재디코딩으로 프레임 수를 확인했다. 각 후보에 대표 24프레임(12프레임 모음 2장)과 출력-원본 프레임 대응을 저장했다.','', '대부분 품질은 중간이다. 가까운 선수와 코트는 보이나 상대 선수와 공이 작다. R001 등은 측면 이동 중 가까운 선수가 일부 화면 밖으로 나간다. R010은 브라우저 UI와 작은 영상 창 때문에 낮은 품질이며 피딩/랠리 구별도 특히 검수해야 한다. R011은 광각과 자막이 있다. 상세 품질과 출처는 [rally_candidates.csv](rally_candidates.csv)에 기록했다.','', '## 관찰 사실과 불확실성','', '- 관찰: 네트와 코트 양쪽 인물, 가까운 선수의 반복 스윙·준비·이동 및 상대측 대응 움직임.','- 미확정: 선수 신원, 각 스트로크의 정확한 종류/횟수, 모든 바운드와 공의 연속 궤적, 정확한 타격 접촉, 포인트 시작·종료와 득점, 인/아웃·승패·전술·구속.','- 연습 장면의 반복 스윙은 경기 포인트의 증거가 아니다. 두 선수가 보인다는 사실만으로 같은 공의 연속 교환을 확정하지 않았다.','- Alca/Alcaraz, Sinner/화면 녹화, Zverev/다른 Zverev 재녹화는 같은 세션/내용 중복 가능성을 보존했다. 이번 후보도 독립 평가셋이 아니며 split을 정하지 않았다.','', '## 실제 기본 모델 추론 조건','', '- 모델: `Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.','- 기존 `$TENNIS_WORKSPACE/.cache/tennis-vlm/huggingface/hub`에서 local_files_only로 로딩. 네트워크 연결도 차단했다. 다운로드/설치 없음.','- 기존 tennis-vlm-env. NF4 4비트 double quantization, 계산 BF16, 비전 인코더 BF16 유지, SDPA. 실제 4비트 레이어 '+str(inf['actual_quantized_layers'])+'개, 모든 파라미터 cuda:0, LoRA/어댑터 없음.','- 영상당 균등 64프레임, 최대 변 448px(실제 448×256), 비디오 토큰 3,584개. 실제 샘플 간격과 프레임 번호는 JSON에 보존했다.','- greedy decoding, seed 42, max_new_tokens=384. 메모리 부족 시 32프레임/320px로 줄이는 경로를 준비했으나 사용하지 않았다.','- 인코딩/생성은 기존 forehand_vlm.py 함수를 읽기 전용으로 재사용했고, 포핸드 프롬프트 대신 관찰 범위를 제한하는 한국어 중계 프롬프트를 사용했다. 선수명/점수/결과를 영상 근거 없이 단정하지 않도록 지시했다.','', '| ID | 입력 토큰 | 생성 토큰 | 종료 | 생성 시간(초) | PyTorch reserved 피크(MiB) |','| --- | ---: | ---: | --- | ---: | ---: |']
for m in metric:lines.append(f"| {m['id']} | {m['input_tokens']} | {m['generated_tokens']} | {m['finish_reason']} | {m['generation_seconds']:.3f} | {m['peak_reserved_MiB']:.1f} |")
lines += ['',f"GPU: {inf['gpu']}. 전체 nvidia-smi 관측 피크 {summary['gpu_sampled_peak_used_MiB']} MiB, 최소 관측 여유 {summary['gpu_sampled_min_free_MiB']} MiB(200ms 간격으로 순간 피크는 놓칠 수 있음). PyTorch allocated 피크 {summary['peak_torch_allocated_MiB']:.1f} MiB, reserved 피크 {summary['peak_torch_reserved_MiB']:.1f} MiB. CUDA OOM 및 실행 오류는 없었다.",'', '[프롬프트](inference/prompt.txt) · [실제 출력 전문](inference/responses.md) · [원문 JSON](inference/results.json) · [측정 CSV](inference/metrics.csv). input_frames/에는 실제 모델 입력 PNG 320장을 저장했다. 모델 출력은 사람 정답이나 학습 라벨로 편입하지 않았다.','', '## 실제 출력의 문제점','']
for k,v in quality.items():lines.append('- '+k+': '+v)
lines+=['', '형식상 EOS 종료 4/5, 토큰 상한 도달 1/5. 한자 혼용은 R004/R011, 불확실 항목 누락은 R006에서 보인다. 이러한 자동 텍스트 검사와 일부 프레임 대조는 전체 사실 정확도 평가를 대신하지 않는다. 반복 응답을 조용히 수정하거나 좋은 출력만 골라 보고하지 않았다.','', '## 부족한 데이터와 다음 작업','', '현재 확보된 것은 연습 랠리 구간 후보 11개이며, 실제 경기 랠리 20~30개는 부족하다. 같은 교환을 더 잘게 잘라 독립 경기 랠리 수를 늘리지 않았다. 추가 다운로드는 하지 않았다.','', '1. 11개 구간을 [사람 검수표](human_rally_review.csv)에서 확인해 같은 공의 연속 교환, 두 선수의 참여, 연습/경기 여부, 시작·종료와 사용 가능 여부를 기록한다. 피딩이면 제외한다.','2. 실제 경기 과제가 필수라면 사용자가 확보한 경기 원본을 추가로 제공해야 한다. 20~30개 포인트를 경기/세션 단위로 구분하고 같은 경기의 인접 창을 독립 평가로 섞지 않는다. 기존 포핸드 데이터의 split은 변경하지 않는다.','3. 사람의 사실 기반 한국어 중계 정답을 만들고, 반복·선수 위치·타구/득점 환각·시간 순서·한국어 자연스러움을 평가한다. 기본 모델의 출력으로 자동 정답을 만들지 않는다.','4. 반복 제어와 프롬프트 개선은 새 실험으로 비교한다. 현재 결과는 기본 모델 실행 가능성만 보여주며 완성된 자동 중계 시스템이 아니다.','', '제출 일정 제안(모두 KST): 11/20~22 자료 검수 및 사용자 보유 경기 원본 확보, 11/23~24 정답 중계/평가표 작성, 11/25~26 기본 모델 비교와 중계 데모, 11/27 결과·오류 사례 정리, 11/28 최종 점검 후 19:00 이전 제출. 이번에 학습이나 LoRA 변경은 수행하지 않았다.','', '## 보존','', '134개 기존 영상 SHA-256을 작업 전후 재확인했고, 기존 프로젝트·forehand-review 전체의 파일 목록·크기·수정 시각 변경이 없었다. 기존 검수표, 원본 영상, 이전 어댑터, 학습·검증·테스트 데이터는 수정하지 않았다. 모든 새 결과는 현재 tennis-commentary 별도 폴더에만 생성했다.','']
(O/'report.md').write_text('\n'.join(lines));print(json.dumps(summary,ensure_ascii=False,indent=2))
subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.free','--format=csv'],stdout=(O/'gpu-after.txt').open('w'),check=True)
# Convenient portable package, including actual input frames and unedited model outputs; no model weights.
archive=O/'rally_data_and_baseline_results.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(O.rglob('*')):
  if p.is_file() and p!=archive and 'runtime_cache' not in p.parts and p.suffix not in ['.py'] and p.name not in ['protected_before.json']:
   z.write(p,'rally_review/'+p.relative_to(O).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('ZIP',archive,archive.stat().st_size,'bytes',archive.stat().st_size/1024**2,'MiB')
