"""Local read-only semi-automatic commentary app. Python standard library only."""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote,urlsplit
import argparse,json,mimetypes,os,re,sys
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from domain import Repository
PROJECT=ROOT.parent
DEFAULT_DATASET=PROJECT/'datasets/gold-final-20261121-b49eab7142/tennis_commentary_gold_final.jsonl'
DEFAULT_ORACLE=PROJECT/'experiments/oracle-events-20261121-c0ea871615'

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
    def __init__(self,repo,port=8765):
        self.repo=repo
        super().__init__(('127.0.0.1',port),Handler)

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    server_version='TennisSemiAuto/1.0'
    def end_headers(self):
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'")
        self.send_header('Referrer-Policy','no-referrer')
        super().end_headers()
    def blob(self,body,kind,status=200,head=False):
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers()
        if not head:self.wfile.write(body)
    def json(self,value,status=200,head=False):self.blob(json.dumps(value,ensure_ascii=False).encode(),'application/json; charset=utf-8',status,head)
    def do_GET(self):self.serve(False)
    def do_HEAD(self):self.serve(True)
    def do_POST(self):self.json({'error':'읽기 전용 앱입니다.'},405)
    def serve(self,head):
        host=urlsplit('http://'+self.headers.get('Host','')).hostname
        if host not in {'localhost','127.0.0.1'}:self.json({'error':'로컬 접속만 허용합니다.'},403,head);return
        parsed=urlsplit(self.path)
        if parsed.netloc and parsed.hostname not in {'localhost','127.0.0.1'}:self.json({'error':'허용되지 않은 주소입니다.'},403,head);return
        path=unquote(parsed.path)
        try:
            if path in {'/','/index.html'}:self.blob((ROOT/'static/index.html').read_bytes(),'text/html; charset=utf-8',head=head);return
            assets={'/assets/app.js':('app.js','text/javascript; charset=utf-8'),'/assets/style.css':('style.css','text/css; charset=utf-8')}
            if path in assets:
                name,kind=assets[path];self.blob((ROOT/'static'/name).read_bytes(),kind,head=head);return
            repo=self.server.repo
            if path=='/api/health':self.json({'status':'ok','binding':'127.0.0.1','read_only':True,'GPU_inference':False,**repo.summary()},head=head);return
            if path=='/api/summary':self.json(repo.summary(),head=head);return
            if path=='/api/clips':self.json(repo.list_clips(),head=head);return
            match=re.fullmatch(r'/api/clips/(M\d+_P\d+)',path)
            if match:
                cid=match.group(1)
                if cid not in repo.records:self.json({'error':'등록되지 않은 포인트입니다.'},404,head);return
                self.json(repo.detail(cid),head=head);return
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
    p=argparse.ArgumentParser(description='로컬 전용 이벤트 기반 반자동 테니스 중계');p.add_argument('--port',type=int,default=8765);p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET);p.add_argument('--oracle',type=Path,default=DEFAULT_ORACLE);args=p.parse_args()
    repo=Repository(args.dataset,args.oracle,PROJECT)
    if len(repo.preview_records)!=len(repo.records):raise SystemExit('브라우저용 미리보기가 준비되지 않았습니다. 같은 환경에서 prepare_previews.py를 먼저 실행하세요.')
    try:server=LocalServer(repo,args.port)
    except OSError as error:raise SystemExit(f'서버 시작 실패: {error}. 이미 실행 중인지 또는 포트를 확인하세요.')
    print(f'이벤트 기반 반자동 테니스 중계: http://127.0.0.1:{server.server_port}/ (PID {os.getpid()})',flush=True)
    print(f'검수 {repo.summary()["reviewed"]} / 미검수 {repo.summary()["draft"]}; 읽기 전용; 새 GPU 추론 없음. Ctrl+C로 종료.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
