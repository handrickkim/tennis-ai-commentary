_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
import collections
import datetime
import json

out = Path(__file__).resolve().parent
s = json.loads((out / 'summary.json').read_text())
s['started_kst'] = datetime.datetime.fromtimestamp((out / 'project_snapshot_before.json').stat().st_mtime,
                    datetime.timezone(datetime.timedelta(hours=9))).isoformat()
(out / 'summary.json').write_text(json.dumps(s, ensure_ascii=False, indent=2) + '\n')
inventory = json.loads((out / 'inventory.json').read_text())
results = [json.loads(line) for line in (out / 'decode_results.jsonl').read_text().splitlines()]
by_path = {r['path']: r for r in results}
lines = [
    '# 서버 영상 접근·디코딩 검사 보고서', '',
    f"검사 시간(KST): {s['started_kst']} ~ {s['finished_kst']}", '',
    f"실행 환경: `{s['python']}` / OpenCV {s['opencv']} / FFmpeg 백엔드. PyAV는 설치되어 있지 않음. 패키지 설치 및 기존 환경 설정 변경 없음.", '',
    'SSH 재인증 없이 현재 서버에서 직접 검사했다. 모든 MP4를 시작부터 EOF까지 순차적으로 `VideoCapture.read()`하여 프레임을 실제 디코딩했고, 디코딩 프레임 수를 컨테이너의 프레임 수와 대조했다. 파일마다 별도 프로세스로 실행해 표준 오류를 수집했다. 디코더 스레드는 파일당 2개로 제한했고, 남은 파일은 최대 3개씩 병렬 처리했다. 영상이나 프레임을 새로 저장하지 않았다.', '',
    '| 폴더 경로 | 실제 MP4 수 | 디코딩 성공 | 실패 |',
    '| --- | ---: | ---: | ---: |',
]
for r in s['counts'].values():
    lines.append(f"| `{r['path']}` | {r['files']} | {r['success']} | {r['failure']} |")
lines += [f"| 합계 | {s['total_files']} | {s['success']} | {s['failure']} |", '',
          f"전체 {s['decoded_frames']:,}프레임을 디코딩했다. 파일 수는 하위 디렉터리를 포함한 재귀 집계이며 MP4 이외의 일반 파일은 해당 네 폴더에 없었다.", '',
          '## 접근 권한', '',
          f"모든 파일의 실제 읽기 열기(open)가 성공했다. 모든 하위 폴더의 읽기·탐색 권한 확인 결과: {s['all_directories_accessible']}.", '',
          '현재 실행 계정은 UID/GID 1003(<account>), 파일 소유자는 <account>다. 이전한 영상 131개는 모드 0600, 기존 Test 3개는 0660이며 소유자 권한으로 접근 가능하다. 폴더에는 ACL이 있으며 전체 내용은 `permissions_acl.txt`에 보존했다. 이 결과는 현재 계정의 접근 권한 검사이며 다른 계정의 접근 가능 여부를 의미하지 않는다.', '',
          '## 하위 폴더별 실제 파일 수', '', '| 경로 | MP4 수 |', '| --- | ---: |']
for folder, n in sorted(collections.Counter(str(Path(r['path']).parent) for r in inventory).items()):
    lines.append(f'| `{folder}` | {n} |')
lines += ['', '## 선수 원본 검사', '', '| 파일 전체 경로 | 해상도 | FPS | 디코딩 프레임 | 결과 |', '| --- | --- | ---: | ---: | --- |']
for name in ['Alca','Alcaraz','Rune','Sinner','Zverev']:
    path = f'{_WS}/tennis-datasets/player_videos/Captures/{name}.mp4'
    r = by_path[path]
    lines.append(f"| `{path}` | {r.get('width')}×{r.get('height')} | {r.get('fps', 0):.6f} | {r['decoded_frames']} | {r['status']} |")
lines += ['', '## 기존 데이터 분할 및 Test 위치', '',
          '기존 `data/forehand_labels_20.json`과 `sft_data/train.jsonl`, `val.jsonl`, `test.jsonl`을 읽기만 하여 대조했다. 라벨과 각 JSONL의 파일명·순서가 일치하는지는 `summary.json`에 기록했다. 아래 C01~C20 표기는 라벨 20개 레코드의 기존 순서(1부터)에 따른 표기다.', '',
          '| 기존 분할 | 수 | 원본 영상 | 실제 클립 폴더 |', '| --- | ---: | --- | --- |',
          '| Train(C01~C12) | 12 | #1.mp4, #2.mp4, #3.mp4 | `$TENNIS_WORKSPACE/tennis-datasets/legacy/source_a/클립 영상/` |',
          '| Validation(C13~C17) | 5 | #4.mp4 | `$TENNIS_WORKSPACE/tennis-datasets/legacy/source_a/클립 영상/` |',
          '| Test(C18~C20) | 3 | #5.mp4 | `$TENNIS_WORKSPACE/LLM/Tennis_VLM_Final/videos/` |', '',
          '| ID | 분할 | 파일명 | 실제 경로 | 디코딩 결과 |', '| --- | --- | --- | --- | --- |']
for r in s['splits']:
    lines.append(f"| {r['ordered_clip_id']} | {r['split']} | `{r['video']}` | {'; '.join('`'+p+'`' for p in r['matches'])} | {', '.join(r['decode_status'])} |")
lines += ['', 'Train 12개·Validation 5개·Test 3개 모두를 디코딩했으며 파일을 이동·복사하거나 분할 정보를 변경하지 않았다. 기존 `videos/`에는 Test 3개만 있으므로 전체 20개가 그 폴더에 있다고 가정하면 안 된다.', '',
          '## 실패 및 디코더 진단', '',
          f"실패: {s['failure']}개. 디코더 표준 오류가 발생한 파일: {len(s['stderr_files'])}개.", '',
          '파일명과 오류는 `failures.json`, `failures.txt`에 기록했다. 모든 파일의 전체 경로, 코덱, 해상도, FPS, 메타데이터 프레임 수, 디코딩 프레임 수, 결과 및 표준 오류는 `decode_results.csv`와 `decode_results.jsonl`에 있다.', '',
          '## 무결성 및 보존 확인', '',
          f"이전 매니페스트 레코드 {s['manifest_records_checked']}개의 SHA-256·크기를 실제 영상과 대조했다. 불일치: {len(s['manifest_mismatches'])}개.", '',
          f"검사 전후 전체 134개 영상의 SHA-256·수정 시각 변경: {len(s['changed_videos'])}개. 프로젝트 전체 파일의 크기·수정 시각·모드·inode 변경: {len(s['changed_project_files'])}개. 프로젝트 코드·라벨·JSONL·결과 JSON 등 텍스트 파일 SHA-256 변경: {len(s['changed_project_text_hashes'])}개.", '',
          '프로젝트 코드, 모델, LoRA 어댑터, 기존 학습 결과는 수정하지 않았다. 클립 추출 및 모델 학습은 실행하지 않았다. 이번 검사 스크립트와 결과만 프로젝트 밖의 현재 보고서 디렉터리에 생성했다.', '',
          '## 향후 영상 분석 권장 경로', '',
          '- 선수 원본: `$TENNIS_WORKSPACE/tennis-datasets/player_videos/Captures/` (Alca·Alcaraz·Rune·Sinner·Zverev 및 Zverev_Indian_wells).',
          '- 기존 실험 Train/Validation 클립: `$TENNIS_WORKSPACE/tennis-datasets/legacy/source_a/클립 영상/`. 각 파일의 기존 라벨 분할을 따라 해석한다.',
          '- 기존 실험 Test(C18~C20): `$TENNIS_WORKSPACE/LLM/Tennis_VLM_Final/videos/`. 현재 위치와 Test 역할을 유지한다.',
          '- 기존 실험 원본 #1~#5: `$TENNIS_WORKSPACE/tennis-datasets/legacy/source_a/영상/`. #5 원본은 기존 Test의 원본이다.',
          '- 추가 원본: `$TENNIS_WORKSPACE/tennis-datasets/other/Tennis/input/` 및 `$TENNIS_WORKSPACE/tennis-datasets/other/source_a/영상/`.',
          '- 기존 추가 클립: `$TENNIS_WORKSPACE/tennis-datasets/other/source_a/클립 영상/`. 기존 20개 분할과 별도 데이터로 식별한다.',
          '- `other/Tennis/output/`, `other/Tennis/notebooks/output*`는 기존 처리 영상이므로 향후 원본 기반 분석에는 위 원본 경로를 우선한다.', '',
          '한 개의 폴더 경로로 전체 데이터 분할을 대체하지 말고 이번 `summary.json`의 파일별 실제 경로·기존 split 대응을 참고한다. 경로 변경이나 JSONL 재생성은 이번에 수행하지 않았다.', '',
          '검사 범위는 비디오 프레임 디코딩이다. 오디오, 동작·선수 식별, 분석 품질은 평가하지 않았다. OpenCV 디코더의 오류 은폐까지 모두 검출함을 보장하지는 않는다.', '']
(out / 'report.md').write_text('\n'.join(lines))
print(out / 'report.md')
