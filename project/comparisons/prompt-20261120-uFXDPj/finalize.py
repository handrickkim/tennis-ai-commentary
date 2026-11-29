_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import csv,json,re,hashlib,zipfile,shutil,html,statistics
from collections import Counter
from xml.sax.saxutils import escape
O=Path(__file__).resolve().parent;R=Path((_WS + '/tennis-commentary/rally-20261119-1uEd7X'))
b=json.loads((O/'baseline/results.json').read_text());n=json.loads((O/'inference/results.json').read_text());bb={x['id']:x for x in b['records']};nn={x['id']:x for x in n['records']};rallies=json.loads((O/'rally_review.json').read_text());rr={x['id']:x for x in rallies}
assert set(bb)==set(nn)=={'R002','R004','R006','R009','R011'} and n['status']=='completed' and not n['errors']
def csvout(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(rec):
 text=rec['output'];words=text.split();longest=1;run=1
 for a,c in zip(words,words[1:]):
  run=run+1 if a==c else 1;longest=max(longest,run)
 return dict(생성토큰=rec['generation_stats']['generated_tokens'],종료=rec['generation_stats']['finish_reason'],토큰한도_도달=rec['generation_stats']['reached_token_limit'],최대동일어절_연속=longest,대체문자_U_FFFD=text.count('\ufffd'),중국어한자_글자수=len(re.findall('[\u4e00-\u9fff]',text)),중계표식='중계:' in text,불확실표식='불확실:' in text,생성초=round(rec['generation_seconds'],4))
# Exact excerpts are verified against saved raw outputs. Absence of these phrases is not proof of factual correctness.
issues=[]
def issue(ident,version,kind,quote,judgment,evidence,remedy):
 raw=(bb if version=='기존' else nn)[ident]['output'];assert quote in raw,(ident,quote)
 issues.append(dict(id=ident,원본=Path(rr[ident]['원본_영상']).name,출력버전=version,분류=kind,실제출력_발췌=quote,전체원문_파일=str(O/('baseline' if version=='기존' else 'inference')/(ident+'.txt')),판정=judgment,영상근거_또는_발생조건=evidence,개선방안=remedy,최종사람검수='사람 검수 필요'))
issue('R002','기존','동일 어절 반복','빠르게 빠르게 빠르게 빠르게','확인: 동일 어절 폭주','384토큰까지 같은 어절 반복; 자동 연속어절 지표와 원문 대조','한두 문장, 같은/유사 설명 반복 금지, 관찰이 적으면 일찍 종료')
issue('R002','기존','문장 잘림/문자 깨짐',bb['R002']['output'][-32:],'확인: EOS 없이 토큰 한도 도달, 말끝 U+FFFD','generation_stats: reached_token_limit=true, ended_with_eos=false','출력 범위를 축소; 종료 토큰과 U+FFFD 검사를 별도 품질 게이트로 사용')
issue('R004','기존','선수 위치 오류','선수는 네트 앞에서 준비姿势를 취하고','영상과 불일치: 가까운 흰 상의 선수는 베이스라인 부근','R004_page1/2: 가까운 선수와 네트 사이에 넓은 코트 공간; 반복 준비/스윙','화면 가까운/먼쪽으로 지칭, 코트 선 근거 없으면 네트 앞/베이스라인 단정 금지')
issue('R004','기존','근거 부족: 공의 연속 이동','공이 네트를 넘어가며','사람 검수 필요: 모든 반환과 연속 궤적이 판독되지 않음','R004의 작은 공과 먼쪽 인물, 모델 입력 448x256에서 접촉/궤적 검증 한계','같은 공의 연속 이동을 확인하지 못하면 반환/접촉을 중계에서 제외')
issue('R004','기존','한국어 표현/문자 혼입','준비姿势','확인: 중국어 표현 혼입','원문에 姿势 포함','자연스러운 한국어 출력 지시; 후속 검수에서 준비 자세로 수정하되 원문 보존')
issue('R006','기존','선수 위치 오류','선수는 네트 앞에서 준비한 후','영상과 불일치: 가까운 선수는 베이스라인 부근','R006_page1/2: 검은 상의/모자 선수의 후방 준비와 스윙','가까운/먼쪽으로 지칭; 분명한 공간 근거 없는 위치 설명 생략')
issue('R006','기존','근거 부족: 반환/상대 역할','상대 선수는 공을 받아들이기 전에 빠르게 움직이며 공을 받아들이고, 다시 공을 반격합니다.','사람 검수 필요: 먼쪽 반환과 속도를 확정할 근거 부족','먼쪽 인물 작음; 불확실 표식도 누락','측정 없는 빠르다 평가 금지; 상대 역할과 반환을 단정하지 않고 불확실 줄 필수')
issue('R006','기존','유사 설명 반복','두 선수는 빠르게 움직이며 공을 반격하고, 공의 경로를 따라 움직입니다.','확인: 앞 문장과 반격/빠른 움직임 서술 중복; 동작 정확성은 별도 검수','앞 문장에서 이미 빠른 이동/반격을 서술','서로 다른 가시 동작만 한두 문장, 정보 부족 시 한 문장 종료')
issue('R009','기존','유사 설명 반복/근거 부족','한 선수는 라켓을 들어 올리고 공을 쳐내며, 다른 선수는 라켓을 들어 올리고 공을 쳐내는 동작을 반복합니다.','반복적 일반 설명; 먼쪽 선수의 개별 접촉/같은 공 교환은 사람 검수 필요','R009_page1/2: 먼쪽 노란 인물과 네트 옆 흰 상의 대기 인물 구분 필요','가까운 가시 동작 중심; 두 인물 존재만으로 반환 확정 금지')
issue('R011','기존','근거 부족: 먼쪽 동작','상대 선수는 라켓을 끌어당기며 공을 향해 달리고 있습니다.','사람 검수 필요: 작은 먼쪽 인물의 상세 동작/대상 공 확인 어려움','R011 광각, 먼쪽 인물 작음; 준비/이동과 달리기를 구분할 근거 부족','보이는 가까운 동작만 설명하고 먼쪽 세부 행동은 불확실로 이동')
issue('R011','기존','근거 부족: 라켓 접촉/공 낙하','공이 라켓에 맞아 떨어지는 모습이 보입니다.','사람 검수 필요: 관찰 프레임에서 접촉과 이후 궤적 직접 검증 불가','작은 공, 샘플 간격과 축소 해상도; 마지막 불확실 문장이 앞의 확언을 정당화하지 않음','접촉/바운드가 연속으로 보이지 않으면 중계에 쓰지 않음')
issue('R011','기존','한국어 표현/문자 혼입','준비姿势','확인: 중국어 표현 혼입','원문에 姿势 포함','자연스러운 한국어 지시와 검수 필요')
for ident in ['R004','R011']:
 issue(ident,'개선','한국어 표현/문자 혼입','준비姿势','지속: 프롬프트만으로 제거되지 않음','개선 출력에도 姿势 포함','최종 사용 전 사람 교정; 한국어 표현 품질 게이트 추가를 후속 작업으로 검토')
issue('R006','개선','새로운 동작 오인식','공을 차는 동작을 합니다.','근거 없는 발로 차기 해석: 관찰 프레임은 라켓 스윙; 최종 사람 검수 필요','R006_page1/2: 라켓을 이용한 준비/스윙, 발로 공을 찬다는 설명을 지지하는 증거 없음','관찰 동작과 도구를 함께 확인하는 후속 프롬프트 검토; 현재 원문은 수정하지 않음')
issue('R009','개선','불확실 설명의 불필요한 가설','먼쪽 인물은 공을 잡고 있는지, 또는 라켓을 들어 올리고 있는지 확인할 수 없습니다.','확언 오류는 아님; 공을 잡는다는 불필요한 가설을 제시','먼쪽 인물의 동작 판독 한계를 단순히 밝히면 충분','불확실 줄에는 확인 불가 항목만 쓰고 관찰하지 않은 행동의 대안을 나열하지 않도록 후속 수정')
csvout('error_analysis.csv',issues)
notes={
'R002':('반복/잘림/U+FFFD로 사용 불가','반복 폭주 해소; 몸 돌림/라켓 동작 중심이나 공을 준비한다는 표현은 모호함','형식 개선, 최종 사람 검수 필요'),
'R004':('네트 앞 위치 오류, 준비姿势, 공 궤적 확언 근거 부족','네트 앞 설명 제거, 준비姿势 혼입 지속, 상세 교환 서술 감소','위치 설명 개선, 언어 오류 지속'),
'R006':('네트 앞 오류, 반복 반격, 불확실 줄 누락','위치 단정/불확실 누락 해소, 공을 차는 동작이라는 새 오인식','정확성 개선으로 판정할 수 없음; 그대로 사용 부적합'),
'R009':('일반적 반복 표현; 상대/대기 인물 및 반환 검수 필요','서술 축소, 공을 잡는지라는 미관찰 가설이 불확실 줄에 남음','간결해졌으나 상호작용 정보 부족, 검수 필요'),
'R011':('준비姿势, 먼쪽 달리기와 라켓 접촉/낙하 확언 근거 부족','근거 부족 상세 동작 제거, 준비姿势 지속; 준비 자세 수준으로 정보 축소','근거 제한은 개선, 언어 오류와 정보 부족 지속')}
comparison=[]
for ident in bb:
 old=bb[ident];new=nn[ident];a=metrics(old);c=metrics(new)
 rec=dict(id=ident,원본=rr[ident]['원본_영상'],원본_시작초=rr[ident]['원본_시작초'],원본_종료초=rr[ident]['원본_종료초'],동일입력_검증=all(new['control_checks'].values()),기존출력=old['output'],개선출력=new['output'])
 for prefix,ms in [('기존',a),('개선',c)]:rec.update({prefix+'_'+k:v for k,v in ms.items()})
 rec.update(기존_시각분석=notes[ident][0],개선_시각분석=notes[ident][1],종합=notes[ident][2],사람_기존사실정확성='',사람_개선사실정확성='',사람_위치判定='',사람_상호작용判定='',사람_자연스러움='',사람_최종선택='',사람_검수의견='')
 rec['사람_위치_판정']=rec.pop('사람_위치判定');rec['사람_상호작용_판정']=rec.pop('사람_상호작용判定');comparison.append(rec)
csvout('comparison.csv',comparison)
(O/'comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2))
# Preserve baseline bytes and validate all protected files by the prior size/mtime manifest.
baseline_checks={str(p.relative_to(R/'inference')):hashlib.sha256(p.read_bytes()).hexdigest()==hashlib.sha256((O/'baseline'/p.name).read_bytes()).hexdigest() for p in (R/'inference').iterdir() if p.is_file() and p.suffix in ['.txt','.json','.csv','.md']}
protected=json.loads((O/'protected_before.json').read_text());changes=[]
for root,prior in protected.items():
 now={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in Path(root).rglob('*') if p.is_file()}
 for path in set(prior)|set(now):
  if prior.get(path)!=now.get(path):changes.append(dict(path=path,before=prior.get(path),after=now.get(path)))
inv=json.loads((R/'inventory_134.json').read_text());invby={x['path']:x for x in inv};sourcechecks=[]
for source in sorted(set(x['원본_영상'] for x in rallies)):
 h=hashlib.sha256(Path(source).read_bytes()).hexdigest();sourcechecks.append(dict(path=source,sha256=h,matches_prior_inventory=h==invby[source]['sha256']))
validation=dict(protected_roots=list(protected),protected_files_count=sum(len(x) for x in protected.values()),protected_metadata_changes=changes,baseline_byte_identical=baseline_checks,source_sha256_checks=sourcechecks,all_five_identical_input_checks=all(all(x['control_checks'].values()) for x in n['records']),network_blocked=True,new_training=False,new_download=False)
(O/'preservation_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2));assert not changes and all(baseline_checks.values()) and all(x['matches_prior_inventory'] for x in sourcechecks)
# Small spreadsheet writer, no installation or environment changes.
def workbook(path,sheets):
 ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
 def col(i):
  s=''
  while i:i,k=divmod(i-1,26);s=chr(65+k)+s
  return s
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
  z.writestr('[Content_Types].xml','<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'+''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,len(sheets)+1))+'</Types>')
  z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
  z.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'+''.join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i,(name,rows) in enumerate(sheets,1))+'</sheets></workbook>')
  z.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(sheets)+1))+'</Relationships>')
  for i,(name,rows) in enumerate(sheets,1):
   data=[list(rows[0])]+[[str(v) for v in row.values()] for row in rows];end=col(len(data[0]))+str(len(data))
   x=f'<worksheet xmlns="{ns}"><dimension ref="A1:{end}"/><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" state="frozen"/></sheetView></sheetViews><sheetData>'
   for ri,row in enumerate(data,1):
    x+=f'<row r="{ri}">'+''.join(f'<c r="{col(ci)}{ri}" t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>' for ci,v in enumerate(row,1))+'</row>'
   x+=f'</sheetData><autoFilter ref="A1:{end}"/></worksheet>';z.writestr(f'xl/worksheets/sheet{i}.xml',x)
workbook(O/'review_and_comparison.xlsx',[('랠리11개검수',rallies),('동일5개전후비교',comparison),('문장별오류',issues)])
with zipfile.ZipFile(O/'review_and_comparison.xlsx') as z:
 from xml.etree import ElementTree as ET
 assert z.testzip() is None
 for name in z.namelist():ET.fromstring(z.read(name))
# Readable, complete side-by-side text without rewriting either output.
text=['# 동일 5개 영상의 프롬프트 변경 전후 실제 출력','', '원문 그대로 보존했습니다. 아래 평가는 자동 지표 및 대표 프레임에 근거한 예비 검토이며 사람의 정답 판정이 아닙니다.','']
for row in comparison:
 ident=row['id'];text.extend([f'## {ident} — {Path(row["원본"]).name} ({row["원본_시작초"]:.3f}–{row["원본_종료초"]:.3f}초)','',f'[대표 프레임 1](review_frames/{ident}_page1.jpg) · [대표 프레임 2](review_frames/{ident}_page2.jpg)','', '기존 출력:','', '```text',row['기존출력'],'```','', '개선 출력:','', '```text',row['개선출력'],'```','',row['기존_시각분석']+' → '+row['개선_시각분석'], '',row['종합'],''])
(O/'comparison.md').write_text('\n'.join(text))
summary=dict(clips_reviewed=11,representative_sheets_reviewed=22,decoded_frames=3531,decode_failures=0,confirmed_competitive_match_rallies=0,independent_complete_practice_points='미확정',human_review_required=11,inference_completed=5,inference_failed=0,baseline_token_limit=sum(metrics(x)['토큰한도_도달'] for x in bb.values()),improved_token_limit=sum(metrics(x)['토큰한도_도달'] for x in nn.values()),baseline_repetition_bursts=sum(metrics(x)['최대동일어절_연속']>=3 for x in bb.values()),improved_repetition_bursts=sum(metrics(x)['최대동일어절_연속']>=3 for x in nn.values()),baseline_netfront_errors=2,improved_netfront_claims=0,baseline_chinese_mixed_outputs=sum(metrics(x)['중국어한자_글자수']>0 for x in bb.values()),improved_chinese_mixed_outputs=sum(metrics(x)['중국어한자_글자수']>0 for x in nn.values()),new_action_misinterpretation=['R006: 공을 차는 동작'],no_human_approval_assigned=True,split='미지정')
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
peak_alloc=max(x['memory']['peak_allocated_bytes'] for x in nn.values())/2**20;peak_reserved=max(x['memory']['peak_reserved_bytes'] for x in nn.values())/2**20
report=f'''# 테니스 AI 중계 — 랠리 재검토 및 기본 모델 오류 분석

작성일: 2026-11-20 (Asia/Seoul). 제출 기한: 2026-11-28 19:00 KST.
기존 결과: `{R}`
신규 결과: `{O}`

## 결과와 한계

11개 MP4를 OpenCV로 처음부터 끝까지 디코딩했습니다. 총 3,531프레임, 성공 11개/실패 0개이며 SHA-256은 기존 추출 기록과 일치합니다. 각 영상의 기존 대표 프레임 24장씩, 총 264개 시간 표본(22장 모음 이미지)을 육안 검토했습니다. MP4 전체 디코딩은 파일 재생 가능성 검사이며, 모든 프레임에서 공 궤적을 시각적으로 추적했다는 의미는 아닙니다. 오디오를 이용한 판정은 하지 않았습니다.

11개 모두 가까운 선수의 반복 스윙·이동과 코트 반대쪽 인물을 관찰할 수 있는 연습 구간 후보입니다. 먼쪽 인물은 작고 일부 구간은 가림/화면 이탈이 있습니다. 두 사람이 보인다는 사실만으로 같은 공의 연속 교환, 피딩 배제, 완결된 포인트를 확정하지 않았습니다. **동일 공 연속 교환·두 선수의 역할/지속 가시성·랠리 시작/종료는 11개 모두 사람 검수 필요**입니다. 대표 프레임에서 시작/종료가 특정되지 않는 것은 그 장면이 실제로 없다는 확정 판정과 다릅니다.

확인된 실제 경기 랠리는 여전히 **0개**입니다. 이 11개를 11개의 독립된 완결 랠리나 경기 정답 데이터로 세지 않습니다. 같은 원본/세션에서 나온 구간도 포함되어 있습니다. Alca/Alcaraz, Sinner/화면녹화 등의 기존 가능 세션 그룹을 유지했습니다. 현재 자료만으로 경기 중계용 다양하고 완결된 랠리 20~30개가 확보됐다고 말할 수 없습니다. 추가 다운로드는 하지 않았습니다.

## 영상별 조사

| ID | 원본 | 원본 구간(초) | 길이 | 경계/가시성 관찰 |
|---|---|---:|---:|---|
'''
for row in rallies:
 report+=f'| {row["id"]} | {Path(row["원본_영상"]).name} | {row["원본_시작초"]:.3f}–{row["원본_종료초"]:.3f} | {row["길이초"]:.1f}초 | {row["경계_관찰"]}; {row["관찰_한계"]} |\n'
report+=f'''
각 행의 양쪽 인물 가시성/연속성/시작·종료 판단과 빈 사람 검수란은 [rally_review.csv](rally_review.csv) 및 [Excel](review_and_comparison.xlsx)에 있습니다. 단순 무결성 정상과 랠리 적합성을 구분했습니다. 원본 시작·종료는 기존 추출 요청 구간을 보존했고, 재인코딩 때 실제 사용된 첫/마지막 원본 프레임 시각은 별도 열에 기록했습니다. 특히 R010은 가변 프레임 간격과 브라우저 UI 때문에 원본 프레임 시각과 명목 구간에 작은 차이가 있습니다. 기존 파일과 시간 정보를 수정하지 않았습니다.

## 기존 출력 오류와 개선 방향

- R002: “빠르게”가 반복되어 384토큰 한도까지 도달했고 EOS 없이 U+FFFD로 끝났습니다. 반복/잘림을 구분 기록했습니다.
- R004·R006: “네트 앞”이라는 위치 설명이 가까운 선수의 베이스라인 부근 자세와 맞지 않습니다. 가까운/먼쪽의 화면 기준 지칭, 위치 근거가 없으면 생략하도록 바꿨습니다.
- R004: “공이 네트를 넘어가며”, R006: 상대의 반복 반격, R011: 먼쪽의 달리기와 “공이 라켓에 맞아 떨어지는” 설명은 작은 공/먼 인물 때문에 근거가 충분하지 않습니다. 이는 확정된 거짓과 구분해 사람 검수 필요로 표시했습니다.
- R009: 양쪽 선수가 같은 공을 반환한다는 상세 설명의 근거가 부족하고 표현이 일반적·반복적입니다. 네트 옆 대기 인물을 먼쪽 인물과 구분해야 합니다.
- R004·R011: “준비姿势”처럼 한국어에 중국어 표현이 혼입됐습니다.

[문장별 오류표](error_analysis.csv)에 발생 영상, 정확한 원문 발췌, 전체 원문 경로, 근거와 대응 프롬프트를 기록했습니다. 기존 다섯 출력에 선수 이름·점수·승패를 직접 단정한 사례는 관찰되지 않았습니다. 없던 오류를 새로 계상하지 않았습니다.

새 프롬프트는 실제 가시 동작만 한두 문장, 불확실 정보 한 문장을 요구합니다. 선수 이름·점수·세트·승패·득점·인아웃·정확한 타구 수·속도·회전·전술 추측을 금지하며 자막/파일명도 근거로 사용하지 않도록 했습니다. 두 사람이 보이거나 스윙을 반복한다는 이유로 연속 랠리라고 확정하지 않게 했고, 측정 없는 “빠르다”, 공의 반환/접촉/바운드 확언과 동일·유사 설명 반복을 제한했습니다. 전문: [improved_prompt.txt](improved_prompt.txt). 이 지시는 안전한 출력의 보장이 아닙니다.

## 동일 5개 영상의 비교 실험

실제로 재실행한 ID는 R002, R004, R006, R009, R011입니다. Qwen/Qwen3-VL-4B-Instruct, revision `{n['revision']}`, 로컬 캐시와 기존 tennis-vlm-env를 사용했습니다. NF4 이중 양자화, vision BF16, SDPA, seed 42, greedy(do_sample=false), 최대 새 토큰 384를 유지했습니다. LoRA는 로드하지 않았습니다. 영상당 64프레임, 최대 변 448, 실제 448×256, video token 3,584이며, 5개 모두 원본과 같은 샘플 인덱스/시간·RGB SHA-256·비디오 격자를 검증했습니다. 프롬프트를 바꾸므로 텍스트 입력 토큰 수는 달라졌습니다. 다른 조건을 의도적으로 변경하거나 결과를 보고 재시험하지 않았습니다. 패키지 버전과 전체 매개변수는 [inference/results.json](inference/results.json)에 있습니다.

오프라인/다운로드 금지 설정과 네트워크 소켓 차단 하에서 추론했습니다. RTX 4070 12GB에서 5/5개 완료, 오류/OOM 0개, 프레임 축소 대체 실행 0개입니다. Torch 최대 allocated {peak_alloc:.1f}MiB, reserved {peak_reserved:.1f}MiB입니다. GPU 샘플 로그도 보존했습니다. 생성 시간은 참고 기록이며 반복 벤치마크가 아닙니다.

| 지표 | 기존 | 개선 | 해석 |
|---|---:|---:|---|
| EOS 정상 종료 | 4/5 | 5/5 | 토큰 한도 잘림 1→0 |
| 동일 어절 3회 이상 연속 반복 | 1/5 | 0/5 | R002 폭주 해소; 의미 반복을 모두 잡는 지표는 아님 |
| U+FFFD 포함 출력 | 1/5 | 0/5 | 기존 R002의 잘림과 동반된 깨짐 제거 |
| 명백한 “네트 앞” 위치 오류 | 2/5 | 0/5 | 위치 표현을 생략한 효과; 정확한 위치 인식 능력 입증은 아님 |
| 중국어 표현 혼입 출력 | 2/5 | 2/5 | R004/R011의 준비姿势 지속 |
| 불확실 표식 포함 | 3/5 | 5/5 | 형식 준수 향상; 사실 정확성의 보장은 아님 |

R006 개선 출력에는 **“공을 차는 동작을 합니다.”**라는 새로운 동작 오인식이 생겼습니다. 관찰 프레임은 라켓 스윙이며 발로 공을 찬다는 설명을 지지하지 않습니다. R009의 불확실 줄에는 “공을 잡고 있는지”라는 불필요한 행동 가설이 남았습니다. 확언은 아니지만 근거 없는 대안 나열을 줄여야 합니다. 다른 출력도 준비/라켓 동작에 치우쳐 구간별 시간 변화와 상호작용 설명이 빈약합니다. **전반적인 사실 정확성이 개선됐다고 확정하거나 바로 사용할 중계로 승인하지 않습니다.** 원문을 후처리하여 좋아 보이게 바꾸지 않았습니다.

5개 출력 전체는 [comparison.md](comparison.md), 자동 지표·예비 시각 분석·빈 사람 평가란은 [comparison.csv](comparison.csv)와 [review_and_comparison.xlsx](review_and_comparison.xlsx)에 있습니다. [baseline/](baseline/)의 기존 출력은 바이트가 같은 사본이고, 개선 원문은 [inference/](inference/)에 따로 있습니다. 점수나 정답률은 사람 정답 라벨이 없으므로 계산하지 않았습니다.

## 다음 작업과 보존 검증

1. 사람이 원속도/저속 재생으로 11개 후보의 같은 공 교환·피딩 여부·대기 인물·실제 경계를 확인하고, Excel 빈 검수란에 판정과 근거 시각을 작성해야 합니다. 낮은 품질의 R010, 가까운 선수 이탈이 있는 R001/R003, 대기 인물이 있는 R008/R009를 우선 확인하세요.
2. 다섯 전후 출력을 익명 순서로 평가하여 위치·동작·상호작용 정확성과 자연스러움을 구분해야 합니다. R006 개선본은 그대로 사용하지 않아야 하며 R004/R011 언어 혼입도 교정이 필요합니다.
3. 다음 프롬프트 실험에서는 미관찰 행동의 대안 나열 금지, 라켓/발 동작 구분 및 불필요한 공 행동 서술 생략을 검토할 수 있습니다. 출력 게이트(반복/잘림/문자 혼입)는 사실 검수를 대체할 수 없습니다. 이번 실행에서는 추가 실험이나 학습을 시작하지 않았습니다.
4. 실제 경기 영상 부족을 제출 자료의 제한점에 명시하고, 사람 검수로 사용 가능한 연습 구간 수를 먼저 확정하세요. 경기 데이터 추가 확보는 별도 사용자 결정 후 진행할 수 있습니다.

원본 6개 해시가 기존 inventory와 같고, 기존 결과·프로젝트·포핸드 검수 폴더 {validation['protected_files_count']}개 파일의 크기/수정시각 및 파일 목록 변화를 검사해 변경 0개를 확인했습니다. 기존 기본 출력 사본 SHA-256도 원본과 일치합니다. 세부 근거: [preservation_validation.json](preservation_validation.json). 기존 split 미지정 상태를 유지했고 원본·학습 데이터·LoRA·기존 결과를 변경하거나 삭제하지 않았습니다. 패키지 설치, 모델 다운로드, 추가 클립 추출, LoRA 학습은 하지 않았습니다.
'''
(O/'report.md').write_text(report)
print(json.dumps(summary,ensure_ascii=False,indent=2));print('protected files',validation['protected_files_count'],'changes',len(changes));print('artifacts',O)
