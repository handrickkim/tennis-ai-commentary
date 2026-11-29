_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import json,hashlib,csv,shutil
import cv2
O=Path(__file__).resolve().parent;R=Path((_WS + '/tennis-commentary/rally-20261119-1uEd7X'))
(O/'baseline').mkdir(exist_ok=True);(O/'review_frames').mkdir(exist_ok=True)
for p in (R/'inference').iterdir():
 if p.is_file() and p.suffix in ['.txt','.json','.csv','.md']:shutil.copy2(p,O/'baseline'/p.name)
observations={
'R001':('준비와 반복 스윙, 좌우 이동; 9.3~9.9초 부근 가까운 선수 화면 이탈','준비 자세로 시작; 후반 이동/회복. 첫 교환과 마지막 교환을 특정할 수 없음','가까운 선수 일부 이탈; 먼쪽 인물과 공 작음'),
'R002':('가까운 선수 반복 스윙과 준비 복귀, 먼쪽 인물 관찰','준비 자세 시작/종료; 마지막에도 다음 동작 가능. 포인트 경계 증거 부족','중간의 낮은 라켓 동작이 반환인지 피딩인지 미확정; 공 작음'),
'R003':('반복 스윙; 시작 및 약 6~8.5초 가까운 선수 일부 잘림','시작 이미 이동 중, 끝 스윙 후 회복; 완결된 포인트로 확정 불가','가까운 선수 화면 가장자리 잘림; 먼 인물 작음'),
'R004':('베이스라인 부근 가까운 흰 상의 선수의 준비, 좌우 이동과 반복 스윙','준비/회복으로 시작과 종료; 서비스 또는 최종 반환 여부 미확정','먼쪽 인물과 공 작음; 네트 앞이라는 기존 설명과 불일치'),
'R005':('흰 상의 선수의 반복 스윙과 좌우 이동, 먼쪽 인물 관찰','반복 동작 중 잘린 구간으로 보임; 종료 준비/회복만으로 랠리 종료 확정 불가','먼쪽 타구 시점과 공 궤적 확인 어려움'),
'R006':('가까운 모자 쓴 선수의 반복 스윙과 준비 복귀; 베이스라인 부근','시작과 끝 모두 활동 중; 완결된 포인트 경계 증거 부족','먼쪽 선수 매우 작음; 네트 앞이라는 기존 설명과 불일치'),
'R007':('반복 스윙 후 약 6.5초부터 라켓을 낮추고 자세 이완','준비 중 시작, 끝 자세 이완 단서는 있으나 공의 최종 결과/정확한 종료 미확정','먼쪽 인물 작음; 이완이 포인트 종료인지 쉬는 동작인지 검수 필요'),
'R008':('가까운 연두 상의 선수의 스윙과 준비 복귀, 먼쪽 노란 인물','시작은 스윙 후 회복, 끝 자세 이완. 시작 타구 포함 여부 미확정','네트 옆 흰 상의 대기 인물과 먼쪽 인물을 구분해야 함'),
'R009':('연두 상의 선수 반복 스윙과 준비, 먼쪽 노란 인물 위치 변화','준비 중 시작/종료, 연속 구간 일부; 첫/마지막 타구 경계 미확정','대기 인물을 상대 선수로 혼동할 위험; 먼쪽 공/라켓 매우 작음'),
'R010':('브라우저 내 작은 영상의 가까운 검은 상의 선수 반복 스윙','준비 중 시작, 스윙 후 회복 종료; 첫/마지막 교환 확정 불가','브라우저 UI와 검은 여백, 매우 작은 상대; 피딩/연속 교환 구분 특히 어려움'),
'R011':('광각 영상의 가까운 선수 좌우 이동과 반복 스윙','준비 중 시작, 스윙 후 회복 종료; 포인트의 실제 시작/끝 미확정','먼쪽 인물과 공 매우 작음, 하단 자막과 마지막 전경 인물. 자막 신원은 근거로 사용하지 않음')}
rows=[];failures=[]
for row in json.loads((R/'rally_candidates.json').read_text()):
 p=Path(row['clip']);h=hashlib.sha256(p.read_bytes()).hexdigest();cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2]);fps=cap.get(cv2.CAP_PROP_FPS);reported=cap.get(cv2.CAP_PROP_FRAME_COUNT);n=0;dims=set()
 while True:
  ok,f=cap.read()
  if not ok:break
  n+=1;dims.add((f.shape[1],f.shape[0]))
 cap.release();passed=n==row['output_frames'] and h==row['sha256'] and len(dims)==1
 if not passed:failures.append(dict(id=row['id'],decoded=n,expected=row['output_frames'],sha256_matches=h==row['sha256']))
 ident=row['id'];obs,bound,limits=observations[ident];sheets=[]
 for sheet in row['representative_sheets']:
  dest=O/'review_frames'/Path(sheet).name;shutil.copy2(sheet,dest);sheets.append(str(dest))
 mapping=json.loads((R/'frames'/f'{ident}_source_frame_map.json').read_text())
 r=dict(id=ident,원본_영상=row['source'],MP4=row['clip'],원본_시작초=row['start_seconds'],원본_종료초=row['end_seconds'],길이초=round(row['duration_seconds'],3),FPS=fps,해상도=str(sorted(dims)),디코딩_프레임=n,예상_프레임=row['output_frames'],파일_무결성='정상' if passed else '오류',sha256=h,대표프레임='; '.join(sheets),반복스윙_관찰=obs,두명_가시성='코트 양쪽 인물 관찰; 먼 인물의 선수 역할 및 지속 가시성은 사람 검수 필요',동일공_연속교환='사람 검수 필요',랠리시작_포함='사람 검수 필요',랠리종료_포함='사람 검수 필요',경계_관찰=bound,관찰_한계=limits,실제경기_확정='아니오: 확인되지 않음',완결_독립포인트_확정='아니오: 확인되지 않음',상태='사람 검수 필요',split='미지정',세션그룹=row['session_group'],기초추론_대상=row['representative'],최초프레임_실제원본초=mapping[0][2],마지막프레임_실제원본초=mapping[-1][2],사람_연속교환判定='',사람_두선수_판정='',사람_시작포함='',사람_종료포함='',사람_피딩여부='',사람_사용가능='',사람_검수의견='')
 # Korean header spelling only, no judgments filled in for human review.
 r['사람_연속교환_판정']=r.pop('사람_연속교환判定');rows.append(r);print(ident,'decoded',n,'PASS' if passed else 'FAIL',flush=True)
(O/'rally_review.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));(O/'decode_validation.json').write_text(json.dumps(dict(clips=len(rows),passed=len(rows)-len(failures),failed=len(failures),decoded_frames=sum(r['디코딩_프레임'] for r in rows),failures=failures),ensure_ascii=False,indent=2))
with (O/'rally_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert not failures
