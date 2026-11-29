from pathlib import Path
import csv,json,hashlib,shutil,zipfile,itertools,re
from xml.sax.saxutils import escape
from xml.etree import ElementTree as ET
from urllib.parse import quote
import cv2
import workflow as w
O=Path(__file__).resolve().parent;D=O/'review_package';D.mkdir(exist_ok=True)
inv=w.readj(O/'source_inventory.json');selected={x['clip_id']:x for x in w.readj(O/'selected_candidates.json')};source_by={x['id']:x for x in inv}
rows=[];tech=[];clip_records=[];dups=[];decode=[];all_manifests=[]
for job in w.readj(O/'extraction_jobs.json'):
 sid=job['source_id'];batch=Path(job['batch']);manifest=w.readj(batch/'manifest.json');src=source_by[sid];all_manifests.append(manifest)
 for c in manifest['clips']:
  cid=c['clip_id'];sel=selected[cid];assert abs(sel['end_seconds']-c['end_seconds'])<1e-7;assert Path(c['path']).is_file() and w.sha(c['path'])==c['sha256']
  paths={}
  for kind,original in [('clips',Path(c['path'])),('frames',Path(c['representative_sheet'])),('source_pts',batch/'frames'/f'{cid}_source_pts.json')]:
   dest=D/kind/sid/original.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,dest);paths[kind]=dest.relative_to(D).as_posix()
  mapping=w.readj(batch/'frames'/f'{cid}_source_pts.json');assert len(mapping)==c['frames'];assert abs(mapping[0]['source_pts_seconds']-c['start_seconds'])<1e-6;assert abs(mapping[-1]['source_pts_seconds']-(c['end_seconds']-1/30))<1e-6
  cap=w.capture(c['path']);width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));fps=cap.get(cv2.CAP_PROP_FPS);n=0
  while True:
   ok,_=cap.read()
   if not ok:break
   n+=1
  cap.release();assert n==c['frames'] and fps==30 and (width,height)==(src['width'],src['height'])
  decode.append(dict(clip_id=cid,expected_frames=c['frames'],decoded_frames=n,fps=fps,width=width,height=height,sha256_verified=True,first_source_pts=mapping[0]['source_pts_seconds'],last_source_pts=mapping[-1]['source_pts_seconds'],max_resampling_error_seconds=c['max_timestamp_resampling_error_seconds'],status='success'))
  angle=cid in ['M02_P05','M03_P01'];camera='서브 측면 준비→전체 코트의 시점 전환 포함; 연속 동작으로 보이나 리플레이 여부 사람 확인' if angle else ('포인트 중 화각/줌 변화; 같은 포인트 여부 검수' if cid=='M02_P03' else '앞뒤 클로즈업·관중 화면·전환을 가능한 한 제외')
  limit='공과 먼 선수 작음. 모든 접촉·정확한 타구 수·승자/득점/인아웃은 사람 검수 필요. 오디오 없음.'
  if cid in ['M01_P01','M01_P03','M03_P04']:limit+=' 방송 컷으로 서브 전 준비 전체가 제한될 수 있음.'
  if cid=='M02_P01':limit+=' 초기 세트 그래픽 일부 중첩; 타구 직후 컷으로 종료 결과 특히 검수.'
  if c['duration_seconds']>15:limit+=' 긴 포인트를 자르지 않기 위해 15초 초과 보존.'
  row=dict(clip_id=cid,원본영상=Path(src['source']).name,원본시작초=round(c['start_seconds'],6),원본종료초_미포함=round(c['end_seconds'],6),길이초=round(c['duration_seconds'],6),상태='검수 필요',MP4_상대경로=paths['clips'],대표프레임_상대경로=paths['frames'],세션그룹=manifest['source']['session_group'],포인트그룹_잠정=cid,AI_관찰메모=sel['observation'],AI_타구교환='양쪽 인물의 대응 이동·반복 스윙 관찰. 같은 공의 모든 반환과 접촉은 사람 검수 필요',AI_서브포함='서브 동작 관찰. 시작 준비 전체 포함 여부는 검수 필요',AI_종료포함='마지막 플레이 후 이완/이동 또는 방송 컷까지. 정확한 종료와 결과는 검수 필요',화면전환_메모=camera,리플레이_예비판정='명확한 재방송 표식 미관찰; 시점 전환만으로 리플레이/실시간 확정하지 않음',내용중복_예비판정='표본에서 명백한 반복 미관찰; 사람 최종 확인 전',검수우선순위='높음: 시점 전환' if angle else ('높음: 종료 결과' if cid=='M02_P01' else '일반'),관찰한계=limit,사람_실제경기여부='',사람_같은공_연속교환='',사람_두선수가시성='',사람_시작포함='',사람_종료포함='',사람_관찰샷='',사람_선수위치='',사람_관찰결과='',사람_불확실정보='',사람_리플레이판정='',사람_중복대상ID='',사람_최종사용='미결정',검수자='',검수의견='',split='미지정')
  rows.append(row);dups.append(dict(clip_id=cid,원본영상=Path(src['source']).name,포인트그룹_잠정=cid,바이트중복='없음',동일원본_시간중첩='없음',내용중복_판정='표본 미관찰/사람 검수 필요',리플레이_판정='미확정: 명백한 재방송 표식 미관찰',검수우선='서브 시점 전환' if angle else '일반',사람_중복판정='',사람_중복대상ID='',사람_리플레이판정='',검수의견=''))
  clip_records.append(dict(**sel,engine_clip=c['path'],package_clip=paths['clips'],package_frames=paths['frames'],package_source_pts=paths['source_pts'],sha256=c['sha256'],fps=30,width=width,height=height,decoded_frames=n))
 for p in src['overview_sheets']:
  dest=D/'source_overviews'/sid/Path(p).name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 tech.append(dict(원본ID=sid,원본영상=Path(src['source']).name,서버원본경로=src['source'],길이초=round(src['duration_seconds'],6),해상도=f'{src["width"]}x{src["height"]}',FPS=src['fps'],예상프레임=src['expected_frames'],전체디코딩프레임=src['decoded_frames'],디코딩상태=src['decode_status'],PTS오류수=len(src['pts_errors']),파일크기_bytes=src['bytes'],sha256=src['sha256'],추출후보수=len(manifest['clips']),세션그룹=manifest['source']['session_group']))
assert len(rows)==18 and len(set(c['sha256'] for c in clip_records))==18 and len(set(s['sha256'] for s in inv))==4
pairs=[]
for a,b in itertools.combinations(clip_records,2):
 overlap=a['source']==b['source'] and max(a['start_seconds'],b['start_seconds'])<min(a['end_seconds'],b['end_seconds'])-1e-7
 pairs.append(dict(clip_a=a['clip_id'],clip_b=b['clip_id'],exact_bytes_duplicate=a['sha256']==b['sha256'],same_source_time_overlap=overlap,semantic_same_point='사람 검수 전: 바이트/시간 검사는 내용 중복을 증명하지 않음'))
assert not any(x['exact_bytes_duplicate'] or x['same_source_time_overlap'] for x in pairs)
# Report only observed non-play examples; other unselected footage is not declared non-play.
scenes=[]
def scene(sid,a,b,kind,note):scenes.append(dict(원본ID=sid,원본영상=Path(source_by[sid]['source']).name,참고시작초=a,참고종료초=b,분류=kind,관찰=note,시각정밀도='0.5초 표본 또는 경계 탐색 참고값; 최종 샷 라벨 아님',리플레이여부='사람 검수 필요'))
scene('M01',7.5,9.066667,'선수 클로즈업','초반 포인트 후 선수 얼굴/상체. 최종 후보 미포함')
scene('M01',28.733333,29.3,'전환/리시버 클로즈업','수신자의 손·라켓 클로즈업과 디졸브. 최종 후보 사이에서 제외')
scene('M01',48.233333,48.366667,'디졸브 전환','코트 교대 후 새 포인트로 이어지는 겹침 화면. 후보 사이 제외')
scene('M01',58.033333,59,'관중 화면','앞 후보 종료 후 관중 컷. 다음 미선정 포인트와 구분')
scene('M01',84.333333,84.6,'디졸브 전환','다음 포인트로 넘어가는 디졸브. 최종 M01_P04 끝 0.2초 제외')
scene('M01',104.466667,106.5,'관중 화면','포인트 뒤 관중/관계자 컷. 최종 후보 미포함')
scene('M02',0,2.8,'타이틀/전환 그래픽','세트 제목 화면. 경기 시작 전 제외; 첫 후보 초반에는 작은 세트 그래픽 일부 남음')
scene('M02',15.233333,16.5,'선수 클로즈업','포인트 뒤 선수 이동. 최종 첫 후보에서 제외')
scene('M02',71.566667,76.5,'선수/관계자/관중 화면','다음 경기 장면 전 선수와 관중/벤치 컷. 후보 미포함')
scene('M02',97.133333,99.8,'선수 클로즈업','포인트 뒤 제스처 및 다음 포인트 전 얼굴/상체. 두 후보 사이 제외')
scene('M02',122.366667,124.2,'선수 클로즈업','포인트 뒤 제스처. 다음 서브 장면과 분리')
scene('M02',124.2,125.4,'서브 시점 전환 포함','측면 준비/토스부터 전체 코트 서브로 전환. M02_P05에 보존, 리플레이 단정 안 함')
scene('M03',8.166667,8.733333,'서브 시점 전환 포함','측면 준비·토스에서 전체 코트 시점. M03_P01에 보존, 리플레이 단정 안 함')
scene('M03',35.433333,36.5,'선수 클로즈업','긴 교환 뒤 얼굴/상체. 선택한 첫 후보 종료 뒤')
scene('M03',73.033333,74.5,'선수 클로즈업','플레이 중단 뒤 상체. 최종 후보에서 제외')
scene('M03',93.766667,97,'관계자/벤치 화면','관계자 박수 화면. 후보 미포함')
scene('M03',129.266667,129.8,'선수 클로즈업','땀 닦는 장면. 다음 서브 후보 시작 전 제외')
scene('M03',142.1,142.5,'선수 클로즈업','마지막 교환 후 얼굴. 다음 새 서브 장면과 구분')
scene('M04',12,14.6,'선수 클로즈업','다음 포인트 준비 전 걷는 장면. 최종 후보 미포함')
scene('M04',47.3,50.5,'선수 클로즈업','긴 포인트 뒤 이동. 다음 미선정 포인트와 구분')
scene('M04',78.166667,79.266667,'선수 클로즈업','앞 포인트 뒤 상체. 다음 서브와 분리')
scene('M04',87.166667,92.5,'선수 클로즈업','플레이 후 이동/준비. 후보 미포함')
scene('M04',124.233333,126,'선수 클로즈업','포인트 후 이동. 후보 미포함')
unused=[]
for src in inv:
 ranges=sorted((c['start_seconds'],c['end_seconds']) for c in clip_records if c['source_id']==src['id']);cursor=0
 for a,b in ranges+[(src['duration_seconds'],src['duration_seconds'])]:
  if a>cursor+1e-8:unused.append(dict(source_id=src['id'],source=src['source'],start_seconds=cursor,end_seconds=a,status='미선정',note='실제 경기·짧은 포인트·클로즈업·전환이 혼재할 수 있음. 이 구간 전체가 비경기/리플레이라는 뜻은 아님'))
  cursor=b
merge=[dict(원본='조코메뎁.mp4',후보='M03_P01',정리='인접 탐색 창 2개가 같은 긴 교환이어서 하나로 통합. 별도 포인트로 중복 계수하지 않음'),dict(원본='조코비치.mp4',후보='M04_P01',정리='15~29.5초와 30~47.5초 탐색 창을 같은 포인트로 보고 하나로 통합')]
for name,data in [('candidate_review.csv',rows),('source_inventory.csv',tech),('duplicate_review.csv',dups),('duplicate_pair_checks.csv',pairs),('scene_review.csv',scenes),('unselected_ranges.csv',unused),('point_boundary_decisions.csv',merge)]:w.csvwrite(D/name,list(data[0]),data)
(D/'manifest.json').write_text(json.dumps(dict(schema_version='1.0',status='검수 필요',split=None,sources=tech,candidates=clip_records,observed_nonplay_and_camera_notes=scenes,duplicate_summary=dict(source_exact_duplicates=0,clip_exact_duplicates=0,same_source_time_overlaps=0,semantic_duplicates='미확정: 사람 검수 필요',confirmed_replays=0,confirmed_replays_note='확정된 리플레이가 0개라는 뜻. 리플레이가 절대 없다는 증명이 아님',camera_switch_priority=['M02_P05','M03_P01']),merged_context_windows=merge),ensure_ascii=False,indent=2))
(O/'clip_validation.json').write_text(json.dumps(decode,ensure_ascii=False,indent=2))
# Excel: portable hyperlinks, editable human columns and dropdowns; no package installation.
def xlsx(path,sheets):
 ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main';rel='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
 def col(i):
  s=''
  while i:i,k=divmod(i-1,26);s=chr(65+k)+s
  return s
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
  z.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'+''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,len(sheets)+1))+'</Types>')
  z.writestr('_rels/.rels',f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
  z.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>'+''.join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i,(name,data) in enumerate(sheets,1))+'</sheets></workbook>')
  z.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(sheets)+1))+f'<Relationship Id="rIdStyles" Type="{rel}/styles" Target="styles.xml"/></Relationships>')
  z.writestr('xl/styles.xml',f'<styleSheet xmlns="{ns}"><fonts count="3"><font><sz val="11"/><name val="맑은 고딕"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="맑은 고딕"/></font><font><color rgb="FF0563C1"/><u/><sz val="11"/><name val="맑은 고딕"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF24486A"/></patternFill></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="4"><xf fontId="0" fillId="0" borderId="0"/><xf fontId="1" fillId="2" borderId="0" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf><xf fontId="0" fillId="0" borderId="0" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf><xf fontId="2" fillId="0" borderId="0" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
  for si,(name,data) in enumerate(sheets,1):
   fields=list(data[0]);end=col(len(fields))+str(len(data)+1);xml=f'<worksheet xmlns="{ns}" xmlns:r="{rel}"><dimension ref="A1:{end}"/><sheetViews><sheetView workbookViewId="0"><pane xSplit="2" ySplit="1" topLeftCell="C2" state="frozen"/></sheetView></sheetViews><cols>'
   for ci,key in enumerate(fields,1):
    width=16 if ci==1 else (24 if key in ['原본영상','원본영상','세션그룹'] else (48 if '메모' in key or '한계' in key or '관찰' in key or key in ['관찰','내용','meaning'] else 22));xml+=f'<col min="{ci}" max="{ci}" width="{width}" customWidth="1"/>'
   xml+='</cols><sheetData>';links=[]
   for ri,values in enumerate([fields]+[[r[k] for k in fields] for r in data],1):
    xml+=f'<row r="{ri}" ht="66" customHeight="1">'
    for ci,val in enumerate(values,1):
     cell=col(ci)+str(ri);style=1 if ri==1 else 2
     if ri>1 and fields[ci-1] in ['MP4_상대경로','대표프레임_상대경로']:
      links.append((cell,str(val)));val='영상 열기' if fields[ci-1]=='MP4_상대경로' else '12프레임 열기';style=3
     if isinstance(val,(int,float)) and not isinstance(val,bool):xml+=f'<c r="{cell}" s="{style}" t="n"><v>{val}</v></c>'
     else:xml+=f'<c r="{cell}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(str(val))}</t></is></c>'
    xml+='</row>'
   xml+=f'</sheetData><autoFilter ref="A1:{end}"/>';valid=[]
   for ci,key in enumerate(fields,1):
    options=None
    if key=='상태':options='검수 필요,검수 완료,제외'
    elif key in ['사람_실제경기여부','사람_같은공_연속교환','사람_두선수가시성','사람_시작포함','사람_종료포함']:options='확인,아님,미확인'
    elif key=='사람_리플레이판정':options='실제 진행,리플레이,미확인'
    elif key=='사람_최종사용':options='미결정,사용 가능,사용 제외,재검수'
    if options:valid.append(f'<dataValidation type="list" allowBlank="1" showErrorMessage="1" errorTitle="선택값 확인" error="목록에서 선택하세요" sqref="{col(ci)}2:{col(ci)}{len(data)+1}"><formula1>"{options}"</formula1></dataValidation>')
   if valid:xml+=f'<dataValidations count="{len(valid)}">'+''.join(valid)+'</dataValidations>'
   if links:xml+='<hyperlinks>'+''.join(f'<hyperlink ref="{cell}" r:id="rId{i}"/>' for i,(cell,_) in enumerate(links,1))+'</hyperlinks>'
   xml+='</worksheet>';z.writestr(f'xl/worksheets/sheet{si}.xml',xml)
   if links:z.writestr(f'xl/worksheets/_rels/sheet{si}.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="rId{i}" Type="{rel}/hyperlink" Target="{escape(quote(target,safe="/._-"))}" TargetMode="External"/>' for i,(_,target) in enumerate(links,1))+'</Relationships>')
 guide=[dict(항목='사용 순서',설명='ZIP 전체를 한 폴더에 풀고 candidate_review.xlsx를 여세요. 폴더 구조를 유지해야 영상/프레임 링크가 연결됩니다.'),dict(항목='현재 상태',설명='18개 모두 검수 필요. AI의 예비 관찰은 사람 검수 완료 라벨이 아닙니다.'),dict(항목='시각 단위',설명='원본시작/종료는 원본 기준 초, 종료 미포함입니다. 실제 원본 프레임 PTS는 source_pts 폴더에 있습니다.'),dict(항목='원본 보존',설명='ZIP에는 원본 전체를 넣지 않았습니다. 원본 파일명/경로/해시는 원본정보 시트에 기록했습니다.'),dict(항목='사람 검수',설명='MP4를 원속도/저속으로 확인해 사람_ 열과 검수자/의견을 작성하세요. 미확인 항목을 추측해 채우지 마세요.'),dict(항목='관찰 사실',설명='직접 보이는 샷, 화면 가까운/먼쪽 선수 위치, 플레이 종료와 확인 가능한 결과를 기록하세요.'),dict(항목='불확실 정보',설명='점수, 신원, 득점/승자, 인아웃, 접촉/바운드가 불명확하면 사람_불확실정보에 남기세요.'),dict(항목='중복/리플레이',설명='같은 포인트 재방송이면 사람_리플레이판정과 중복대상ID를 기록하고 독립 포인트로 중복 사용하지 마세요.'),dict(항목='시점 전환 우선 확인',설명='M02_P05/M03_P01에는 서브 측면→전체 코트 전환이 있습니다. 시점 전환만으로 재방송이라고 확정하지 않았습니다.'),dict(항목='긴 클립',설명='긴 교환을 보존하여 최대 32.7초입니다. 같은 포인트를 짧게 나눠 후보 수를 늘리지 않았습니다.'),dict(항목='재생',설명='MP4 코덱은 기존 도구의 mp4v, 30fps이며 오디오 없습니다. 실제 Windows 노트북에서의 재생은 이번 서버 검사와 별도입니다.'),dict(항목='데이터 상태',설명='split 미지정. 사람 검수 전 정답 해설 생성/학습/기존 데이터 편입은 하지 않았습니다.')]
 xlsx_sheets=[('후보18개검수',rows),('원본4개정보',tech),('중복리플레이검수',dups),('전환및제외참고',scenes),('포인트경계정리',merge),('검수안내',guide)]
 return xlsx_sheets
# A small wrapper keeps the workbook writer's sheet input explicit.
guide_sheets=None
# The helper returns its locally assembled sheets after writing passed-in sheets.
initial_guide=[dict(항목='안내',설명='ZIP 전체를 풀고 상대 경로 구조를 유지하세요. 나머지 상세 안내는 README.md를 참조하세요.')]
sheets=[('후보18개검수',rows),('원본4개정보',tech),('중복리플레이검수',dups),('전환및제외참고',scenes),('포인트경계정리',merge),('검수안내',initial_guide)]
# Obtain detailed guidance with a temporary workbook in the NEW output only, then write final workbook.
full_sheets=xlsx(D/'candidate_review.xlsx',sheets)
xlsx(D/'candidate_review.xlsx',full_sheets)
with zipfile.ZipFile(D/'candidate_review.xlsx') as z:
 assert z.testzip() is None
 for name in z.namelist():ET.fromstring(z.read(name))
 ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'};assert len(ET.fromstring(z.read('xl/worksheets/sheet1.xml')).find('s:sheetData',ns))==19
 for relname in [x for x in z.namelist() if x.endswith('.rels') and 'worksheets' in x]:
  from urllib.parse import unquote
  for rel in ET.fromstring(z.read(relname)):
   target=unquote(rel.attrib['Target']);assert (D/target).is_file(),target
# Preserve all previously existing research files and hash-check four new originals.
before=w.readj(O/'protected_before.json');changes=[];entries=0
for root,old in before.items():
 current={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in Path(root).rglob('*') if p.is_file()};entries+=len(old)
 for path in old.keys()|current.keys():
  if old.get(path)!=current.get(path):changes.append(dict(path=path,before=old.get(path),after=current.get(path)))
source_hashes=[dict(source=s['source'],sha256_before=s['sha256'],sha256_after=w.sha(s['source'])) for s in inv];assert not changes;assert all(x['sha256_before']==x['sha256_after'] for x in source_hashes)
preservation=dict(protected_roots=list(before),protected_file_entries=entries,metadata_changes=changes,new_original_source_hashes=source_hashes,source_hashes_unchanged=True)
(O/'preservation_validation.json').write_text(json.dumps(preservation,ensure_ascii=False,indent=2));shutil.copy2(O/'preservation_validation.json',D/'preservation_validation.json');shutil.copy2(O/'clip_validation.json',D/'clip_validation.json');shutil.copy2(O/'workflow_reuse.json',D/'workflow_reuse.json')
summary=dict(source_count=4,source_decode_success=4,source_decode_failure=0,source_decoded_frames=sum(s['decoded_frames'] for s in inv),candidate_count=18,by_source={r['원본영상']:r['추출후보수'] for r in tech},candidate_decode_success=18,candidate_decode_failure=0,candidate_decoded_frames=sum(x['decoded_frames'] for x in decode),candidate_total_seconds=sum(c['duration_seconds'] for c in clip_records),candidate_min_seconds=min(c['duration_seconds'] for c in clip_records),candidate_max_seconds=max(c['duration_seconds'] for c in clip_records),over_15_seconds=sum(c['duration_seconds']>15 for c in clip_records),status='검수 필요',human_approved=0,source_exact_duplicate_count=0,candidate_exact_duplicate_count=0,same_source_time_overlap_count=0,confirmed_replay_count=0,semantic_duplicate_status='사람 검수 필요',priority_camera_switches=['M02_P05','M03_P01'],merged_long_point_contexts=2,representative_images=18,source_overview_images=12,split=None,new_training=False,new_model_inference=False,downloads=False)
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));(D/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
report=f'''# 실제 경기 포인트 후보 추출 결과

작업일: 2026-11-20 (Asia/Seoul). 제출 기한: 2026-11-28 19:00 KST.
새 원본: $TENNIS_WORKSPACE/tennis-commentary/match-videos/
신규 결과: {O}

## 확보 결과

경기 진행 후보 **18개**를 추출했습니다. 모두 **검수 필요**, 사람 최종 승인 **0개**, split 미지정입니다. 타구 교환과 두 선수의 대응 움직임이 보이는 방송 경기 구간을 선택했지만 모든 공의 접촉·정확한 포인트 경계·득점 결과를 자동 정답으로 확정하지 않았습니다. 기존 11개 연습 후보/모델 비교 결과와 별도로 보관했습니다.

| 원본 | 길이 | 해상도 | FPS | 전체 디코딩 | 후보 수 |
|---|---:|---|---:|---|---:|
'''
for r in tech:report+=f'| {r["원본영상"]} | {r["길이초"]:.3f}초 | {r["해상도"]} | {r["FPS"]:.0f} | {r["전체디코딩프레임"]}/{r["예상프레임"]} 성공 | {r["추출후보수"]} |\n'
report+=f'''
원본 4개 총 {summary['source_decoded_frames']:,}프레임 디코딩 성공, 실패 0개, 비단조 PTS 오류 0건입니다. 파일 해시는 원본정보 시트/CSV에 있습니다. 출력 18개도 처음부터 끝까지 디코딩하여 총 {summary['candidate_decoded_frames']:,}프레임 성공, 실패 0개와 원본 해상도/30fps를 확인했습니다. 전체 후보 길이 {summary['candidate_total_seconds']:.3f}초, 범위 {summary['candidate_min_seconds']:.3f}~{summary['candidate_max_seconds']:.3f}초입니다. MP4와 각 12프레임 모음 18장, 원본 개요 12장, 실제 원본 프레임 PTS를 포함했습니다.

## 선정과 경계

새 원본만 전체 디코딩하면서 0.5초 간격 표본을 저장하고, 2초 간격 개요·각 후보 전후 문맥·장면 경계 주변의 실제 프레임을 확인했습니다. 장면 변화 수치는 탐색 보조이며 자동 포인트/리플레이 판정이 아닙니다. 서브·리턴과 교환 이후 중단/이동을 가능한 한 포함했고 방송이 이미 준비 장면을 잘랐거나 결과 전에 컷이 바뀐 경우 그 한계를 검수표에 기록했습니다. 모든 프레임의 공 궤적을 완전히 추적한 것은 아닙니다.

15초를 넘는 후보가 {summary['over_15_seconds']}개입니다. 같은 긴 포인트를 자르거나 여러 포인트로 계수하지 않았습니다. 특히 M03_P01과 M04_P01은 인접 탐색 창이 하나의 긴 교환이어서 통합했습니다. 탐색 초안 2개가 합쳐졌다는 뜻이며 이미 추출한 중복 클립 2개를 삭제했다는 뜻이 아닙니다. 마지막 출력 가장자리 검토에서 M01_P04의 끝 디졸브 0.2초도 제외했습니다.

| 후보 ID | 원본 | 원본 시작~종료(초, 종료 미포함) | 길이 |
|---|---|---:|---:|
'''
for r in rows:report+=f'| {r["clip_id"]} | {r["원본영상"]} | {r["원본시작초"]:.3f}–{r["원본종료초_미포함"]:.3f} | {r["길이초"]:.3f}초 |\n'
report+='''
원본명과 시간 구간을 MP4 파일명 및 검수표에 보존했습니다. 실제 사용된 원본 PTS는 source_pts/에 있으며 이번 출력의 요청 시각과 PTS는 0.00001초 이내로 일치합니다. 원본 종료 시각은 미포함이므로 마지막 프레임 시각은 종료보다 1/30초 작습니다.

## 화면 전환·리플레이·중복

원본 SHA-256 4개와 출력 SHA-256 18개는 각각 모두 다르며, 같은 원본 내 추출 시간 중첩은 0개입니다. 153개 후보 쌍의 바이트/시간 비교를 duplicate_pair_checks.csv에 기록했습니다. 이 검사는 재인코딩·다른 각도 리플레이 같은 내용 중복을 완전히 판별하지 못합니다.

선택 구간의 시각 표본에서 확정할 명백한 리플레이/동일 포인트 반복은 찾지 못했습니다. **확정 리플레이 0개는 리플레이가 절대 없다는 증명이 아닙니다.** 모든 후보의 내용 중복과 리플레이 최종 판정은 사람 검수 항목입니다. M02_P05와 M03_P01의 서브 측면→전체 코트 전환은 관찰상 연속 서브 동작으로 보이지만 별도 검수 우선 표시했습니다. M02_P03에는 화각 변화가 있으므로 같은 포인트가 연속되는지도 확인해야 합니다.

타이틀, 선수 클로즈업, 관중/벤치, 디졸브는 scene_review.csv와 Excel 전환및제외참고 시트에 분리했습니다. 이 참고표는 관찰한 사례이며 전체 영상을 프레임 단위로 분류한 완전한 장면 정답이 아닙니다. 미선정 구간에는 실제 경기/짧은 포인트도 남아 있으며 unselected_ranges.csv에 기록했습니다. 모든 미선정 구간을 비경기나 리플레이라고 분류하지 않았습니다. 독립 삽입 광고 영상은 표본에서 확인하지 못했습니다. 코트의 광고판/스폰서 그래픽은 보이며, 첫 M02_P01에는 작은 세트 그래픽 일부가 중첩되어 있습니다.

## Windows 검수

ZIP 전체를 풀고 candidate_review.xlsx를 여세요. clips/, frames/, source_pts/, source_overviews/ 상대 폴더 구조를 유지하면 영상 열기/12프레임 열기 링크를 사용할 수 있습니다. MP4는 기존 OpenCV 방식인 mp4v, 30fps, 오디오 없는 영상입니다. 이번 검사는 Linux 디코딩이며 실제 Windows 노트북에서의 재생과 Office 동작은 직접 확인하지 못했습니다. XLSX의 XML, 행 수, 상대 링크 대상과 ZIP CRC는 검사했습니다.

Excel의 사람_ 열에 실제 경기 여부, 같은 공 교환, 두 선수 가시성, 서브/리턴 시작·종료 포함 여부, 관찰 샷·선수 위치·결과, 불확실성, 리플레이·중복 ID, 최종 사용 여부와 검수 의견을 작성하세요. AI 예비 관찰은 사람이 승인한 라벨이 아닙니다. 불명확한 점수·실명·승자·득점·인아웃은 추측하지 마세요. M02_P01의 타구 직후 컷과 각 영상의 서브 전 준비/마지막 결과, 2개 서브 시점 전환을 우선 확인하세요. 검수표는 정답 해설이나 학습용 JSONL로 자동 변환하지 않았습니다.

## 재사용·보존

기존 match-data-prep 도구를 새 폴더로 복사해 원본 등록, SHA-256, OpenCV 추출, 12프레임 및 PTS 매핑을 재사용했습니다. 복사본에만 정확한 PTS 일치 시 현재 프레임을 선택하도록 한 줄을 수정해 기존의 한 프레임 지연을 방지했습니다. 원본 도구와 수정 내역 해시는 workflow_reuse.json에 있습니다. 최종 출력 PTS 검사로 결과를 확인했습니다.

새 원본 4개 SHA-256은 전후 동일합니다. 기존 준비 도구·원본·tennis-datasets·프로젝트·이전 실험 결과의 파일 목록/크기/수정시각 비교에서도 변경 0개입니다. 보존 근거: preservation_validation.json. 기존 학습 데이터·포핸드 검수표·LoRA·모델/학습 결과를 수정하거나 삭제하지 않았습니다. 라이브러리 설치, 새 영상/모델 다운로드, 모델 추론, 학습 및 분할 배정도 하지 않았습니다.
'''
(D/'report.md').write_text(report);(O/'report.md').write_text(report)
(D/'README.md').write_text('''# Windows 검수 자료

1. ZIP 전체를 같은 폴더에 풀어 주세요.
2. candidate_review.xlsx의 후보18개검수 시트를 여세요. 영상 열기와 12프레임 열기는 상대 경로 링크입니다.
3. MP4를 원속도/저속으로 재생하고 사람_ 항목, 검수자, 의견, 상태를 수정하세요. 모든 초기 상태는 검수 필요입니다.
4. 리플레이면 중복 대상 ID를 기록하고 독립 포인트로 중복 계수하지 마세요. 모르는 정보는 미확인으로 남겨 주세요.
5. 검수한 Excel을 새 파일명으로 저장해 서버에 올리면 원본 검수표를 보존하며 다음 정리가 가능합니다.

MP4 18개, 각 12프레임 모음 18장, 원본 개요 12장, CSV 및 실제 원본 PTS를 포함합니다. 전체 원본 영상은 서버의 match-videos/에 보존했습니다. 실제 노트북 재생/Office 실행은 서버 검사와 별도입니다. 영상은 기존 OpenCV mp4v/30fps, 오디오 없음입니다. 상세 범위와 한계는 report.md에 있습니다.

학습/모델 추론은 실행하지 않았으며 split은 미지정입니다. AI 예비 판단을 정답으로 사용하지 않았습니다.
''')
# Portable file index and hashes cover all deliverables except this checksum file itself.
files=sorted(p for p in D.rglob('*') if p.is_file());w.csvwrite(D/'checksums.csv',['relative_path','bytes','sha256'],[dict(relative_path=p.relative_to(D).as_posix(),bytes=p.stat().st_size,sha256=w.sha(p)) for p in files])
archive=O/'tennis_match_review_18_20261120.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(D.rglob('*')):
  if p.is_file():z.write(p,'tennis_match_review_18/'+p.relative_to(D).as_posix())
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert len([x for x in z.namelist() if x.endswith('.mp4')])==18
 assert len([x for x in z.namelist() if '/frames/' in x and x.endswith('.jpg')])==18
 assert len([x for x in z.namelist() if '/source_overviews/' in x and x.endswith('.jpg')])==12
ziphash=w.sha(archive);(O/(archive.name+'.sha256')).write_text(ziphash+'  '+archive.name+'\n');delivery=dict(zip_path=str(archive),bytes=archive.stat().st_size,MiB=archive.stat().st_size/2**20,sha256=ziphash,package_path=str(D),excel_path=str(D/'candidate_review.xlsx'),zip_crc_ok=True,excel_xml_and_links_ok=True,summary=summary);(O/'delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2));print(json.dumps(delivery,ensure_ascii=False,indent=2))
