"""Local semi-automatic commentary app. Python standard library only.
Source dataset stays read-only; user edits/reviews/issue reports go to review_data/ (see review_store.py)."""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote,urlsplit
import argparse,json,mimetypes,os,re,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from domain import Repository
from review_store import ReviewStore,ValidationError,ConflictError
from additional_store import AdditionalStore
from match_store import MatchStore,POINT_ID_RE,SET_ID_RE
from lastshot_store import LastshotStore,POINT_ID_RE as LASTSHOT_ID_RE
from af_label_store import AFLabelStore,POINT_ID_RE as AF_ID_RE,SET_KEY_RE as AF_SET_RE
PROJECT=ROOT.parent
DEFAULT_DATASET=PROJECT/'datasets/gold-final-20261121-b49eab7142/tennis_commentary_gold_final.jsonl'
DEFAULT_ORACLE=PROJECT/'experiments/oracle-events-20261121-c0ea871615'
DEFAULT_STATE=ROOT/'review_data'
DEFAULT_EXPORT_ROOT=PROJECT/'datasets'
DEFAULT_ADDITIONAL_VIDEOS=PROJECT/'additional-videos-20261121'
DEFAULT_ADDITIONAL_STATE=ROOT/'additional_review_data'
DEFAULT_MATCH_ANALYSIS=PROJECT/'experiments/fullmatch-zverev-alcaraz-20261123'
DEFAULT_MATCH_VIDEOS=PROJECT/'full-match-videos/zverev-alcaraz'
DEFAULT_MATCH_STATE=ROOT/'match_review_data/zverev_alcaraz_match_01'
DEFAULT_LASTSHOT_DIR=PROJECT/'experiments/lastshot-feasibility-20261124'
DEFAULT_LASTSHOT_STATE=ROOT/'lastshot_review_data'
DEFAULT_AF_DIR=PROJECT/'experiments/af-independent-eval-20261125'
DEFAULT_FFMPEG=DEFAULT_LASTSHOT_DIR/'audio-20261124/tools/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
ADD_ID=r'(ADD_\d{2})'
MAX_BODY=32*1024
LOCAL_HOSTS={'localhost','127.0.0.1'}

class RangeError(ValueError):pass

def byte_range(value,size):
    if value is None:return 0,size-1,False
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',value.strip())
    if not match or not any(match.groups()) or size<=0:raise RangeError('Unsupported range')
    first,last=match.groups()
    if not first:
        suffix=int(last)
        if suffix<=0:raise RangeError('Empty suffix')
        start=max(0,size-suffix);end=size-1
    else:
        start=int(first);end=min(int(last),size-1) if last else size-1
        if start>=size or start>end:raise RangeError('Unsatisfiable range')
    return start,end,True

class LocalServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,repo,port=8765,store=None,additional=None,match=None,lastshot=None,af=None):
        self.af=af  # af: 알카라스–프리츠 독립 평가 정답 라벨 저장소(없으면 관련 경로 404). 모델 예측은 다루지 않는다
        self.repo=repo;self.additional=additional  # additional: 추가 영상 검수 저장소(없으면 관련 경로 404)
        self.match=match  # match: 원본 경기 자동 분할 포인트 검수 저장소(없으면 관련 경로 404)
        self.lastshot=lastshot  # lastshot: 마지막 타구 사람 검수 저장소(없으면 관련 경로 404). 자동 탐지값은 다루지 않는다
        # store 미지정(기존 테스트 호환) 시 실제 review_data가 아닌 임시 폴더를 사용한다
        if store is None:
            tmp=Path(tempfile.mkdtemp(prefix='semiauto-test-state-'));store=ReviewStore(repo,tmp/'state',tmp/'exports')
        self.store=store
        super().__init__(('127.0.0.1',port),Handler)

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    server_version='TennisSemiAuto/1.0'
    def end_headers(self):
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'")
        self.send_header('Referrer-Policy','no-referrer')
        # 응답 후 연결을 닫을 때는 반드시 알린다(HTTP/1.1). 없으면 FFmpeg 등이 닫힌 연결을 재사용하려다 EOF로 끊긴다
        # (moov가 파일 끝에 있는 추가 MP4에서 뒤로 탐색할 때 발생).
        if self.close_connection:self.send_header('Connection','close')
        super().end_headers()
    def blob(self,body,kind,status=200,head=False):
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers()
        if not head:self.wfile.write(body)
    def json(self,value,status=200,head=False):self.blob(json.dumps(value,ensure_ascii=False).encode(),'application/json; charset=utf-8',status,head)
    def do_GET(self):self.serve(False)
    def do_HEAD(self):self.serve(True)
    def local_path(self,head=False):
        """Host/절대URL이 로컬이 아니면 403을 보내고 None을 반환한다."""
        host=urlsplit('http://'+self.headers.get('Host','')).hostname
        if host not in LOCAL_HOSTS:self.json({'error':'로컬 접속만 허용합니다.'},403,head);return None
        parsed=urlsplit(self.path)
        if parsed.netloc and parsed.hostname not in LOCAL_HOSTS:self.json({'error':'허용되지 않은 주소입니다.'},403,head);return None
        return unquote(parsed.path)
    def do_POST(self):
        path=self.local_path()
        if path is None:return
        store=self.server.store
        routes=[(r'/api/clips/(M\d+_P\d+)/commentary',lambda m,b:store.save_commentary(m[1],b)),
                (r'/api/clips/(M\d+_P\d+)/commentary/reset',lambda m,b:store.reset_commentary(m[1],b)),
                (r'/api/clips/(M\d+_P\d+)/review',lambda m,b:store.update_review(m[1],b)),
                (r'/api/clips/(M\d+_P\d+)/issues',lambda m,b:store.add_issue(m[1],b)),
                (r'/api/clips/(M\d+_P\d+)/issues/([0-9a-f]{12})/resolve',lambda m,b:store.resolve_issue(m[1],m[2],b)),
                (r'/api/clips/(M\d+_P\d+)/events/preview',lambda m,b:store.preview_events(m[1],b)),
                (r'/api/clips/(M\d+_P\d+)/events/apply',lambda m,b:store.apply_events(m[1],b)),
                (r'/api/export',lambda m,b:store.export_request(b))]
        add=self.server.additional
        if add is not None:
            routes+=[(r'/api/additional/clips/'+ADD_ID+r'/preview',lambda m,b:add.preview(m[1],b)),
                     (r'/api/additional/clips/'+ADD_ID+r'/save',lambda m,b:add.save(m[1],b)),
                     (r'/api/additional/export',lambda m,b:add.export_request(b))]
        mat=self.server.match
        if mat is not None:
            routes+=[(r'/api/match/points/('+POINT_ID_RE+r')/preview',lambda m,b:mat.preview(m[1],b)),
                     (r'/api/match/points/('+POINT_ID_RE+r')/save',lambda m,b:mat.save(m[1],b)),
                     (r'/api/match/export',lambda m,b:mat.export_request(b))]
        ls=self.server.lastshot
        if ls is not None:
            routes+=[(r'/api/lastshot/points/('+LASTSHOT_ID_RE+r')/save',lambda m,b:ls.save(m[1],b))]
        af=self.server.af
        if af is not None:
            routes+=[(r'/api/af/points/('+AF_ID_RE+r')/save',lambda m,b:af.save(m[1],b)),
                     (r'/api/af/segments/('+AF_ID_RE+r')/(adjust|split|merge|status)',lambda m,b:af.segment_op(m[2],m[1],b))]
        for pattern,handler in routes:
            match=re.fullmatch(pattern,path)
            if match:break
        else:
            self.json({'error':'허용되지 않는 쓰기 요청입니다.'},405);return
        if self.client_address[0] not in {'127.0.0.1','::1'}:self.json({'error':'로컬 접속만 저장할 수 있습니다.'},403);return
        origin=self.headers.get('Origin')
        if origin is not None and origin!='http://'+self.headers.get('Host',''):self.json({'error':'다른 사이트에서 보낸 저장 요청은 거부합니다.'},403);return
        if self.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':self.json({'error':'Content-Type은 application/json이어야 합니다.'},415);return
        try:length=int(self.headers.get('Content-Length',''))
        except ValueError:self.json({'error':'Content-Length가 필요합니다.'},411);return
        if length<0 or length>MAX_BODY:self.json({'error':'요청 본문이 너무 큽니다.'},413);return
        try:body=json.loads(self.rfile.read(length).decode('utf-8'))
        except (UnicodeDecodeError,ValueError):self.json({'error':'JSON 형식이 올바르지 않습니다.'},400);return
        try:self.json(handler(match,body))
        except ValidationError as error:self.json({'error':str(error)},400)
        except ConflictError as error:self.json({'error':str(error)},409)
        except KeyError:self.json({'error':'등록되지 않은 포인트 또는 기록입니다.'},404)
        except (BrokenPipeError,ConnectionResetError):pass
        except OSError as error:self.json({'error':f'저장 중 오류가 발생했습니다: {error.strerror or error}'},500)
    def serve(self,head):
        path=self.local_path(head)
        if path is None:return
        try:
            if path in {'/','/index.html'}:self.blob((ROOT/'static/index.html').read_bytes(),'text/html; charset=utf-8',head=head);return
            add=self.server.additional
            if path in {'/additional','/additional.html'} and add is not None:self.blob((ROOT/'static/additional.html').read_bytes(),'text/html; charset=utf-8',head=head);return
            mat=self.server.match
            if path in {'/match','/match.html'} and mat is not None:self.blob((ROOT/'static/match.html').read_bytes(),'text/html; charset=utf-8',head=head);return
            ls=self.server.lastshot
            if path in {'/lastshot','/lastshot.html'} and ls is not None:self.blob((ROOT/'static/lastshot.html').read_bytes(),'text/html; charset=utf-8',head=head);return
            af=self.server.af
            if path in {'/label-af','/label-af.html'} and af is not None:self.blob((ROOT/'static/label_af.html').read_bytes(),'text/html; charset=utf-8',head=head);return
            assets={'/assets/app.js':('app.js','text/javascript; charset=utf-8'),'/assets/style.css':('style.css','text/css; charset=utf-8'),'/assets/additional.js':('additional.js','text/javascript; charset=utf-8')}
            if mat is not None:assets['/assets/match.js']=('match.js','text/javascript; charset=utf-8')
            if ls is not None:assets['/assets/lastshot.js']=('lastshot.js','text/javascript; charset=utf-8')
            if af is not None:assets['/assets/label_af.js']=('label_af.js','text/javascript; charset=utf-8')
            if af is not None:assets['/assets/label_af.css']=('label_af.css','text/css; charset=utf-8')
            if path in assets:
                name,kind=assets[path];self.blob((ROOT/'static'/name).read_bytes(),kind,head=head);return
            repo=self.server.repo;store=self.server.store
            extra={'additional_progress':add.progress()} if add is not None else {}
            if mat is not None:extra['match_progress']=mat.progress()
            if mat is not None:
                if path=='/api/match/points':self.json(mat.list_points(),head=head);return
                if path=='/api/match/exports':self.json(mat.list_exports(),head=head);return
                match=re.fullmatch(r'/api/match/points/('+POINT_ID_RE+r')',path)
                if match:
                    try:self.json(mat.detail(match.group(1)),head=head)
                    except KeyError:self.json({'error':'등록되지 않은 포인트입니다.'},404,head)
                    return
                match=re.fullmatch(r'/match-video/('+SET_ID_RE+r')',path)
                if match:
                    try:file=mat.video_path(match.group(1))
                    except KeyError:self.json({'error':'등록되지 않은 영상입니다.'},404,head);return
                    self.video(file,'zverev_alcaraz_'+match.group(1),head);return
            if ls is not None:
                extra['lastshot_progress']=ls.progress()
                if path=='/api/lastshot/points':self.json({'points':ls.list_points(),'progress':ls.progress()},head=head);return
                match=re.fullmatch(r'/api/lastshot/points/('+LASTSHOT_ID_RE+r')',path)
                if match:
                    try:self.json(ls.detail(match.group(1)),head=head)
                    except KeyError:self.json({'error':'검수 대상이 아닌 포인트입니다.'},404,head)
                    return
                match=re.fullmatch(r'/lastshot-video/('+LASTSHOT_ID_RE+r')',path)
                if match:
                    try:file=ls.mp4_path(match.group(1))
                    except KeyError:self.json({'error':'검수 대상이 아닌 영상입니다.'},404,head);return
                    except (OSError,subprocess.SubprocessError) as error:self.json({'error':f'재생용 MP4를 만들지 못했습니다: {error}'},500,head);return
                    self.video(file,'lastshot_'+match.group(1),head);return
            if af is not None:
                extra['af_progress']=af.progress()
                if path=='/api/af/points':self.json({'points':af.list_points(),'progress':af.progress()},head=head);return
                match=re.fullmatch(r'/api/af/points/('+AF_ID_RE+r')',path)
                if match:
                    try:self.json(af.detail(match.group(1)),head=head)
                    except KeyError:self.json({'error':'등록되지 않은 포인트입니다.'},404,head)
                    return
                match=re.fullmatch(r'/af-video/('+AF_SET_RE+r')',path)
                if match:
                    try:file=af.video_path(match.group(1))
                    except KeyError:self.json({'error':'등록되지 않은 영상입니다.'},404,head);return
                    self.video(file,'alcaraz_fritz_'+match.group(1),head);return
            if path=='/api/health':self.json({'status':'ok','binding':'127.0.0.1','read_only':False,'source_dataset_read_only':True,'GPU_inference':False,**repo.summary(),'review_progress':store.progress(),**extra},head=head);return
            if path=='/api/summary':self.json({**repo.summary(),'review_progress':store.progress(),**extra},head=head);return
            if add is not None:
                if path=='/api/additional/clips':self.json(add.list_clips(),head=head);return
                match=re.fullmatch(r'/api/additional/clips/'+ADD_ID,path)
                if match:
                    try:self.json(add.detail(match.group(1)),head=head)
                    except KeyError:self.json({'error':'등록되지 않은 추가 영상입니다.'},404,head)
                    return
                match=re.fullmatch(r'/(video|original)/'+ADD_ID,path)
                if match:
                    try:file=add.video_path(match.group(2))
                    except KeyError:self.json({'error':'등록되지 않은 영상입니다.'},404,head);return
                    self.video(file,match.group(2),head,download=match.group(1)=='original');return
            if path=='/api/clips':self.json(store.list_clips(),head=head);return
            match=re.fullmatch(r'/api/clips/(M\d+_P\d+)',path)
            if match:
                cid=match.group(1)
                if cid not in repo.records:self.json({'error':'등록되지 않은 포인트입니다.'},404,head);return
                self.json(store.detail(cid),head=head);return
            match=re.fullmatch(r'/api/exports/([^/]+)/([^/]+)',path)
            if match:
                try:
                    if mat is not None and match.group(1).startswith('gold-match-'):file=mat.export_file(match.group(1),match.group(2))
                    else:file=add.export_file(match.group(1),match.group(2)) if add is not None and match.group(1).startswith('gold-combined-') else store.export_file(match.group(1),match.group(2))
                except KeyError:self.json({'error':'내보내기 파일을 찾을 수 없습니다.'},404,head);return
                kinds={'.jsonl':'application/x-ndjson; charset=utf-8','.csv':'text/csv; charset=utf-8','.json':'application/json; charset=utf-8','.xlsx':'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'}
                body=file.read_bytes();self.send_response(200);self.send_header('Content-Type',kinds[file.suffix]);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
                self.send_header('Content-Disposition',f'attachment; filename="{match.group(1)}_{file.name}"');self.end_headers()
                if not head:self.wfile.write(body)
                return
            match=re.fullmatch(r'/video/(M\d+_P\d+)',path)
            if match:
                cid=match.group(1)
                if cid not in repo.records:self.json({'error':'등록되지 않은 영상입니다.'},404,head);return
                self.video(repo.playback_path(cid),cid,head);return
            match=re.fullmatch(r'/original/(M\d+_P\d+)',path)
            if match:
                cid=match.group(1)
                if cid not in repo.records:self.json({'error':'등록되지 않은 영상입니다.'},404,head);return
                self.video(repo.video_path(cid),cid,head,download=True);return
            self.json({'error':'요청한 경로를 찾을 수 없습니다.'},404,head)
        except (BrokenPipeError,ConnectionResetError):pass
        except FileNotFoundError:self.json({'error':'등록 파일을 찾을 수 없습니다.'},404,head)
    def video(self,path,cid,head,download=False):
        size=path.stat().st_size
        try:start,end,partial=byte_range(self.headers.get('Range'),size)
        except RangeError:
            self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.send_header('Content-Length','0');self.end_headers();return
        self.send_response(206 if partial else 200);self.send_header('Content-Type','video/webm' if path.suffix=='.webm' else 'video/mp4');self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1));self.send_header('Cache-Control','private, max-age=3600');self.send_header('Content-Disposition',f'{"attachment" if download else "inline"}; filename="{cid}{path.suffix}"')
        if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        if head:return
        with path.open('rb') as f:
            f.seek(start);remaining=end-start+1
            while remaining>0:
                block=f.read(min(128*1024,remaining))
                if not block:break
                self.wfile.write(block);remaining-=len(block)

def main():
    p=argparse.ArgumentParser(description='로컬 전용 이벤트 기반 반자동 테니스 중계');p.add_argument('--port',type=int,default=8765);p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET);p.add_argument('--oracle',type=Path,default=DEFAULT_ORACLE);p.add_argument('--state-dir',type=Path,default=DEFAULT_STATE,help='수정 해설·검수·불일치 JSON 저장 폴더');p.add_argument('--export-root',type=Path,default=DEFAULT_EXPORT_ROOT,help='새 버전 데이터셋을 만들 상위 폴더');p.add_argument('--additional-videos',type=Path,default=DEFAULT_ADDITIONAL_VIDEOS,help='추가 영상 폴더(읽기 전용)');p.add_argument('--additional-state',type=Path,default=DEFAULT_ADDITIONAL_STATE,help='추가 영상 검수 JSON 저장 폴더');p.add_argument('--match-analysis',type=Path,default=DEFAULT_MATCH_ANALYSIS,help='원본 경기 자동 분할 분석 폴더(읽기 전용)');p.add_argument('--match-videos',type=Path,default=DEFAULT_MATCH_VIDEOS,help='원본 경기 세트 영상 폴더(읽기 전용)');p.add_argument('--match-state',type=Path,default=DEFAULT_MATCH_STATE,help='원본 경기 포인트 검수 JSON 저장 폴더');p.add_argument('--lastshot-dir',type=Path,default=DEFAULT_LASTSHOT_DIR,help='마지막 타구 검수 실험 폴더(review/ 영상·양식, labels_human.csv 저장 위치)');p.add_argument('--lastshot-state',type=Path,default=DEFAULT_LASTSHOT_STATE,help='마지막 타구 검수 재생용 MP4·백업·이력 폴더');p.add_argument('--ffmpeg',type=Path,default=DEFAULT_FFMPEG,help='AVI→MP4 변환용 ffmpeg 실행 파일');p.add_argument('--lastshot-labels',type=Path,default=None,help='검수 결과 CSV 경로(기본: <lastshot-dir>/labels_human.csv, 점검용)');p.add_argument('--af-dir',type=Path,default=DEFAULT_AF_DIR,help='알카라스–프리츠 독립 평가 실험 폴더(results/points_af.json 읽기 전용)');p.add_argument('--af-labels',type=Path,default=None,help='AF 라벨 CSV 경로(기본: <af-dir>/labels/labels_af.csv, 시험용 임시 경로 지정 가능)');p.add_argument('--af-state',type=Path,default=None,help='AF 라벨 백업·이력 폴더(기본: <af-dir>/label_state)');p.add_argument('--af-points',type=Path,default=None,help='AF 기준 구간 JSON 직접 지정(기본: results/base_points.json 이 가리키는 파일, 시험용)');p.add_argument('--af-segments',type=Path,default=None,help='AF 구간 수정 메타데이터 JSON(기본: <af-dir>/segments/segments_af.json, 시험용 임시 경로 지정 가능)');args=p.parse_args()
    repo=Repository(args.dataset,args.oracle,PROJECT)
    store=ReviewStore(repo,args.state_dir,args.export_root)
    if len(repo.preview_records)!=len(repo.records):raise SystemExit('브라우저용 미리보기가 준비되지 않았습니다. 같은 환경에서 prepare_previews.py를 먼저 실행하세요.')
    additional=None
    if args.additional_videos.is_dir():
        try:additional=AdditionalStore(args.additional_videos,args.additional_state,args.export_root,store)
        except ValueError as error:raise SystemExit(f'추가 영상 등록 확인 실패: {error}')
    else:print(f'추가 영상 폴더가 없어 추가 영상 검수 화면 없이 시작합니다: {args.additional_videos}',flush=True)
    match=None
    if args.match_analysis.is_dir() and args.match_videos.is_dir():
        try:match=MatchStore(args.match_analysis,args.match_videos,args.match_state,args.export_root)
        except ValueError as error:raise SystemExit(f'원본 경기 포인트 등록 확인 실패: {error}')
    else:print('원본 경기 분석 폴더 또는 영상 폴더가 없어 경기 포인트 검수 화면 없이 시작합니다.',flush=True)
    lastshot=None
    if (args.lastshot_dir/'review').is_dir():
        try:lastshot=LastshotStore(args.lastshot_dir,args.lastshot_state,args.ffmpeg,args.lastshot_labels)
        except ValueError as error:print(f'마지막 타구 검수 화면 없이 시작합니다: {error}',flush=True)
    af=None
    if (args.af_dir/'results/points_af.json').is_file():
        try:af=AFLabelStore(args.af_dir,args.af_labels,args.af_state,segments_path=args.af_segments,points_file=args.af_points)
        except ValueError as error:print(f'AF 독립 평가 라벨 화면 없이 시작합니다: {error}',flush=True)
    try:server=LocalServer(repo,args.port,store,additional,match,lastshot,af)
    except OSError as error:raise SystemExit(f'서버 시작 실패: {error}. 이미 실행 중인지 또는 포트를 확인하세요.')
    print(f'이벤트 기반 반자동 테니스 중계: http://127.0.0.1:{server.server_port}/ (PID {os.getpid()})',flush=True)
    progress=store.progress()
    if additional is not None:
        ap=additional.progress();print(f'추가 영상 {ap["total"]}개: 검수 완료 {ap["completed"]} · 입력 중 {ap["in_progress"]} · 미입력 {ap["not_started"]} (http://127.0.0.1:{server.server_port}/additional, 저장 폴더 {additional.state_dir})',flush=True)
    if match is not None:
        mp=match.progress();print(f'원본 경기 포인트 {mp["total"]}개(검수 필요 구간 {mp["needs_segment_review"]}개 별도): 검수 완료 {mp["completed"]} · 입력 중 {mp["in_progress"]} · 미입력 {mp["not_started"]} (http://127.0.0.1:{server.server_port}/match, 저장 폴더 {match.state_dir})',flush=True)
    if lastshot is not None:
        lp=lastshot.progress();print(f'마지막 타구 검수 {lp["reviewed"]}/{lp["total"]} (http://127.0.0.1:{server.server_port}/lastshot, 저장 파일 {lastshot.labels_path})',flush=True)
    if af is not None:
        fp=af.progress();print(f'AF 독립 평가 라벨 {fp["reviewed"]}/{fp["total"]} (기준 구간 {af.points_path.name}, 제외 {fp["auto_excluded"]}개 별도, 구간 수정 revision {fp["segment_revision"]}, 분리 의심 {fp["split_suspect"]} · 병합 의심 {fp["merge_suspect"]}) (http://127.0.0.1:{server.server_port}/label-af, 저장 파일 {af.labels_path})',flush=True)
    print(f'원본 검수 {progress["original_reviewed"]} + 앱 검수 {progress["review_completed"]}/{progress["review_targets"]}; 원본 JSONL 읽기 전용; 저장 폴더 {store.state_dir}; 새 GPU 추론 없음. Ctrl+C로 종료.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
