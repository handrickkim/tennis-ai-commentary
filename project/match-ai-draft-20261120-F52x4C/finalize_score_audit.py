_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,csv,zipfile,hashlib
from collections import Counter
from append_workbook import append_sheets
O=Path(__file__).resolve().parent;X=Path((_WS + '/tennis-commentary/match-points-20261120-xN9aCS/review_package/candidate_review.xlsx'))
def csvread(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
# Separate first/last numeric-display audit by this conversation's AI. It is NOT Qwen OCR and NOT a scorer decision.
values={
'M01_P01':('색상칸 상/하 0/0; 오른쪽 40/40','색상칸 상/하 0/0; 오른쪽 40/40','표본 간 표시 변화 미관찰'),
'M01_P02':('색상칸 0/0; 오른쪽 상단 빈칸/하단 AD','색상칸 0/1; 오른쪽 두 행 빈칸','표시 변화 관찰'),
'M01_P03':('색상칸 0/1; 오른쪽 40/30','색상칸 0/1; 오른쪽 40/30','표본 간 표시 변화 미관찰'),
'M01_P04':('색상칸 0/2; 오른쪽 30/30','색상칸 0/2; 오른쪽 30/30','표본 간 표시 변화 미관찰'),
'M01_P05':('색상칸 0/2; 오른쪽 상단 빈칸/하단 AD','색상칸 0/2; 오른쪽 상단 빈칸/하단 AD','표본 간 표시 변화 미관찰'),
'M02_P01':('이름/그래픽 전환 중; 점수 숫자 미표시','이름/그래픽 표시; 점수 숫자 미표시','판단불가: 수치 대조 불가'),
'M02_P02':('색상칸 1/0; 오른쪽 30/30','색상칸 1/0; 오른쪽 30/30','표본 간 표시 변화 미관찰'),
'M02_P03':('색상칸 1/0; 오른쪽 40/40','색상칸 1/0; 오른쪽 40/40','표본 간 표시 변화 미관찰'),
'M02_P04':('색상칸 1/0; 오른쪽 상단 AD/하단 빈칸','색상칸 1/0; 오른쪽 상단 AD/하단 빈칸','표본 간 표시 변화 미관찰'),
'M02_P05':('색상칸 2/0; 오른쪽 40/15','색상칸 3/0; 오른쪽 두 행 빈칸','표시 변화 관찰'),
'M03_P01':('색상칸 0/0; 오른쪽 30/30','색상칸 0/0; 오른쪽 30/30','표본 간 표시 변화 미관찰'),
'M03_P02':('색상칸 0/0; 오른쪽 상단 빈칸/하단 AD','색상칸 0/0; 오른쪽 상단 빈칸/하단 AD','표본 간 표시 변화 미관찰'),
'M03_P03':('색상칸 0/0; 오른쪽 상단 AD/하단 빈칸','색상칸 0/0; 오른쪽 상단 AD/하단 빈칸','표본 간 표시 변화 미관찰'),
'M03_P04':('색상칸 2/2; 오른쪽 30/40','색상칸 2/2; 오른쪽 40/40','표시 변화 관찰'),
'M04_P01':('색상칸 0/1; 오른쪽 15/0','색상칸 0/1; 오른쪽 15/0','표본 간 표시 변화 미관찰'),
'M04_P02':('색상칸 0/1; 오른쪽 40/40','색상칸 0/1; 오른쪽 상단 빈칸/하단 AD로 전환 중','표시 변화 관찰'),
'M04_P03':('색상칸 0/1; 오른쪽 상단 빈칸/하단 AD','색상칸 0/1; 오른쪽 상단 빈칸/하단 AD','표본 간 표시 변화 미관찰'),
'M04_P04':('색상칸 0/2; 오른쪽 15/40','색상칸 0/3; 오른쪽 두 행 빈칸','표시 변화 관찰')}
ev={x['clip_id']:x for x in json.loads((O/'scoreboard_audit/evidence.json').read_text())};supp={x['clip_id']:x for x in json.loads((O/'supplementary_visual_notes.json').read_text())};rows=csvread(O/'match_review_AI_draft.csv');segs=csvread(O/'segment_analysis.csv');audits=[]
for r in rows:
 cid=r['clip_id'];a,b,change=values[cid];r.update(보조AI_점수판첫표본=a,보조AI_점수판끝표본=b,보조AI_점수표시변화=change,보조AI_점수판작성주체='대화 AI의 별도 숫자 표본 판독; Qwen OCR 아님; 사람 검수 전')
 r['AI_득점검증상태']='첫/끝 점수표시를 종료모습과 분리 대조함: '+change+'. 그러나 마지막 공의 직접 결과와 행/선수 연결은 미확정. 숫자만으로 득점자 추정하지 않음.'
 audits.append(dict(clip_id=cid,첫표본_클립초=ev[cid]['samples'][0]['clip_seconds'],끝표본_클립초=ev[cid]['samples'][1]['clip_seconds'],첫표본_프레임=ev[cid]['samples'][0]['frame'],끝표본_프레임=ev[cid]['samples'][1]['frame'],보조AI_첫표시=a,보조AI_끝표시=b,표시변화=change,종료모습_분리관찰=supp[cid]['note'],득점자='판단불가',판정한계='두 숫자 표본/일부 종료 움직임만 대조. 마지막 공의 인아웃/접촉·바운드·득점자를 직접 확정하지 않음. 숫자 무변화는 포인트 종료 없음이라는 뜻 아님.',작성주체='대화 AI의 보조 표본 판독. Qwen 원문 아님/사람 검수 아님',AI입력프레임_링크=ev[cid]['page'],상태='AI 초안 / 검수 필요',split='미지정'))
csvwrite(O/'match_review_AI_draft.csv',rows);csvwrite(O/'scoreboard_comparison.csv',audits)
(O/'scoreboard_audit/observations.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2))
temp=O/'match_review_AI_draft.finalizing.xlsx';validation=append_sheets(X,temp,[('AI 분석 초안',rows),('AI 구간별 원문',segs),('AI 점수판 분리대조',audits)]);temp.replace(O/'match_review_AI_draft.xlsx')
old=json.loads((O/'excel_preservation_validation.json').read_text());old.update(validation);(O/'excel_preservation_validation.json').write_text(json.dumps(old,ensure_ascii=False,indent=2));pres=json.loads((O/'preservation_validation.json').read_text());pres['excel_preservation']=old;(O/'preservation_validation.json').write_text(json.dumps(pres,ensure_ascii=False,indent=2))
summary=json.loads((O/'summary.json').read_text());summary.update(scoreboard_first_last_pairs=18,scoreboard_numeric_display_changed=5,scoreboard_numeric_display_unchanged=12,scoreboard_unreadable_pairs=1,scoreboard_author='supplementary conversation AI; not Qwen OCR',scorers_confirmed=0);(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
report=(O/'analysis_report.md').read_text();report=report.replace('`AI 분석 초안` 18행, `AI 구간별 원문` 59행을 추가했습니다.','`AI 분석 초안` 18행, `AI 구간별 원문` 59행, `AI 점수판 분리대조` 18행을 추가했습니다.');report=report.replace('최종 공 결과와 별도로 대조하지 못한 주장은 확정하지 않았습니다.','최종 공 결과로 독립 확인하지 못한 주장은 확정하지 않았습니다.');report=report.replace('마지막 공의 이동·접촉·바운드와 플레이 종료를 먼저 확인한 뒤 점수 변화는 별도로 검증하세요.','마지막 공의 이동·접촉·바운드와 플레이 종료를 확인하고, 제공한 첫/끝 점수 표본 대조도 사람이 재검증하세요.')
section='''## 점수표시와 종료모습의 분리 대조

이 대화 AI가 18개 MP4의 원해상도 첫/끝 프레임을 별도로 추출하고 점수판 크롭 36장을 판독했습니다. 이는 Qwen의 점수 OCR 출력이 아니며 사람 검수도 아닙니다. 표시 행을 선수 신원/화면 가까운·먼쪽 인물과 임의 연결하지 않고 색상칸·오른쪽 칸의 표본값만 기록했습니다. 종료모습은 보조 시각 점검의 별도 열에 두었습니다.

- 숫자/표시 변화 관찰 5개: M01_P02, M02_P05, M03_P04, M04_P02, M04_P04. M04_P02 끝은 AD 표시 전환 중이므로 사람 확인이 필요합니다.
- 두 표본 사이 표시 변화 미관찰 12개.
- M02_P01은 점수 숫자가 표시되지 않아 수치 변화 판단불가입니다.

변화 미관찰은 득점/포인트 종료가 없었다는 뜻이 아니며 업데이트가 클립 밖에 있을 수 있습니다. 숫자 변화가 보인 5개도 마지막 공의 직접 결과와 득점자를 독립 확정하지 못했으므로 득점자는 모두 판단불가로 유지했습니다. scoreboard_comparison.csv, AI 점수판 분리대조 시트와 scoreboard_audit/에 실제 프레임·시각·상/하단 표본값을 보존했습니다.

'''
report=report.replace('## 사람이 수정·확인해야 할 사항',section+'## 사람이 수정·확인해야 할 사항');(O/'analysis_report.md').write_text(report)
readme=(O/'README.md').read_text().replace('AI 분석 초안/AI 구간별 원문이 추가됐습니다.','AI 분석 초안/AI 구간별 원문/AI 점수판 분리대조가 추가됐습니다.');(O/'README.md').write_text(readme)
# Rebuild only this turn's NEW bundle after adding the independent numeric audit.
archive=O/'match_review_AI_draft_bundle.zip';tmpzip=O/'match_review_AI_draft_bundle.finalizing.zip'
with zipfile.ZipFile(tmpzip,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(O.rglob('*')):
  if not p.is_file() or p in [archive,tmpzip]:continue
  rel=p.relative_to(O)
  if 'runtime_cache' in rel.parts or (p.suffix=='.png' and rel.parts[0]=='inference'):continue
  if rel.parts[0] in ['clips','frames','inference','inference_observations','crosscheck','scoreboard_audit'] or p.name in ['match_review_AI_draft.xlsx','match_review_AI_draft.csv','analysis_report.md','README.md','segment_analysis.csv','model_event_claims.csv','analysis_plan.json','analysis_diagnostics.json','excel_preservation_validation.json','preservation_validation.json','summary.json','supplementary_visual_notes.json','scoreboard_comparison.csv']:
   z.write(p,'match_review_AI_draft/'+rel.as_posix())
with zipfile.ZipFile(tmpzip) as z:assert z.testzip() is None;assert sum(n.endswith('.mp4') for n in z.namelist())==18;assert sum(n.endswith('input_sheet.jpg') for n in z.namelist())==59
tmpzip.replace(archive);delivery=json.loads((O/'delivery.json').read_text());delivery.update(zip_bytes=archive.stat().st_size,zip_MiB=archive.stat().st_size/2**20,zip_sha256=sha(archive),summary=summary);(O/'delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2));print('Finalized 18 score-display audits; scorer remains unknown in all rows.');print('ZIP bytes',delivery['zip_bytes'],'MiB',round(delivery['zip_MiB'],2))
