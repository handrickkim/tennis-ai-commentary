"""Read-only event loading and deterministic Korean tennis commentary; no model imports."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from pathlib import Path
import hashlib,json,re

POSITIONS={'위쪽','아래쪽'}
FINISH_TYPES={'위너','아웃','네트 실수','더블폴트'}

def position(value):return value if isinstance(value,str) and value in POSITIONS else None

def normalized_shot(value):
    if not isinstance(value,str):return None
    value=re.sub(r'\s+',' ',value).strip()
    if not value or value in {'판단불가','확인 불가','미상'}:return None
    return value.replace('다운 더 라인','다운더라인').replace('역방향으로','역방향')

def base_shot(value):
    value=normalized_shot(value)
    return re.sub(r'\s*위너\s*',' ',value).strip() if value else None

def particle(value,kind):
    last=value[-1] if value else ''
    jong=(ord(last)-0xAC00)%28 if last and 0xAC00<=ord(last)<=0xD7A3 else 0
    return {'로':'로' if jong in (0,8) else '으로','가':'가' if jong==0 else '이','와':'와' if jong==0 else '과'}[kind]

def positive_int(value):return type(value) is int and value>0

def validate_events(record):
    errors=[];warnings=[];seq=record.get('shot_sequence')
    if not isinstance(seq,list) or not seq:return {'errors':['타구 순서가 비어 있거나 올바른 목록이 아닙니다.'],'warnings':[]}
    if not all(isinstance(s,dict) for s in seq):return {'errors':['타구 항목 형식을 확인해 주세요.'],'warnings':[]}
    server=position(record.get('server_position'));winner=position(record.get('point_winner'));finish=record.get('finish_type')
    if not server:warnings.append('서브 선수 위치가 확인되지 않았습니다.')
    if not winner:warnings.append('득점 선수 위치가 확인되지 않았습니다.')
    if finish not in FINISH_TYPES:warnings.append('종료 유형이 확인되지 않았습니다.')
    for index,s in enumerate(seq,1):
        if not position(s.get('player_position')):warnings.append(f'{index}번째 타구 주체가 확인되지 않았습니다.')
        if not normalized_shot(s.get('shot')):warnings.append(f'{index}번째 타구 종류가 확인되지 않았습니다.')
    first=position(seq[0].get('player_position'));last=position(seq[-1].get('player_position'))
    if server and first and server!=first:errors.append('서브 선수와 첫 이벤트 주체가 다릅니다.')
    if normalized_shot(seq[0].get('shot')) not in (None,'서브'):errors.append('첫 이벤트가 서브가 아닙니다.')
    if finish=='더블폴트':
        if len(seq)!=2 or [s.get('attempt') for s in seq]!=[1,2]:errors.append('더블폴트의 두 서브 시도 순서를 확인해 주세요.')
        if any(s.get('shot')!='서브' or s.get('result')!='폴트' for s in seq):errors.append('더블폴트는 두 번의 서브 폴트가 확인되어야 합니다.')
        actors={position(s.get('player_position')) for s in seq}
        if len(actors-{None})>1:errors.append('두 서브 시도의 선수가 다릅니다.')
        if record.get('rally_shot_count') not in (0,None):errors.append('더블폴트에 랠리 타구가 기록되어 있습니다.')
        if record.get('serve_attempts') not in (2,None):errors.append('더블폴트의 서브 시도 횟수가 맞지 않습니다.')
        if record.get('shot_count') not in (0,None):errors.append('더블폴트의 서브 시도를 정상 랠리 타구로 세면 안 됩니다.')
        if server and winner and server==winner:errors.append('더블폴트를 한 선수와 득점 선수가 같습니다.')
    else:
        if [s.get('order') for s in seq]!=list(range(1,len(seq)+1)):errors.append('타구 번호가 1부터 순서대로 이어지지 않습니다.')
        count=record.get('shot_count')
        if count is None:warnings.append('확인된 전체 타구 수가 없어 긴 랠리 표현을 적용하지 않습니다.')
        elif not positive_int(count) or count!=len(seq):errors.append('타구 수와 기록된 순서의 길이가 다릅니다.')
        if finish=='위너' and winner and last and winner!=last:errors.append('위너의 마지막 타구 선수와 득점 선수가 다릅니다.')
        if finish in {'아웃','네트 실수'} and winner and last and winner==last:errors.append('실수한 선수와 득점 선수가 같습니다.')
    return {'errors':list(dict.fromkeys(errors)),'warnings':list(dict.fromkeys(warnings))}

def opening_statement(record):
    seq=record['shot_sequence'];first=seq[0];server=position(record.get('server_position'))
    if not server:return ('서브 선수의 위치는 확인되지 않았습니다.',[first.get('order')])
    start=f'{server} 선수가 서브합니다.'
    if len(seq)<2:return start,[first.get('order')]
    second=seq[1];actor=position(second.get('player_position'));shot=normalized_shot(second.get('shot'))
    if not actor or not shot:return start,[first.get('order')]
    if '리턴' in shot:
        tech=re.sub(r'\s*리턴$','',shot).strip() or '타구'
        tail=f"{actor} 선수가 {tech}{particle(tech,'로')} 리턴합니다."
    else:tail=f"{actor} 선수가 {shot}{particle(shot,'로')} 받아냅니다."
    return f'{server} 선수가 서브하고, '+tail,[first.get('order'),second.get('order')]

def middle_statement(record):
    seq=record['shot_sequence'];special=[]
    for index,s in enumerate(seq[2:-1],2):
        actor=position(s.get('player_position'));shot=normalized_shot(s.get('shot'))
        if actor and shot and any(t in shot for t in ('드롭','드랍','발리','로브','스매시','스매쉬')):special.append((index,actor,shot))
    phrases=[];orders=[];i=0
    while i<len(special) and len(phrases)<4:
        index,actor,shot=special[i]
        if i+1<len(special):
            ni,na,ns=special[i+1]
            if ni==index+1 and ns==shot and {actor,na}==POSITIONS:
                phrases.append('양쪽 선수의 '+shot);orders.extend([seq[index].get('order'),seq[ni].get('order')]);i+=2;continue
        phrases.append(actor+' 선수의 '+shot);orders.append(seq[index].get('order'));i+=1
    if phrases:
        if len(phrases)==1:joined=phrases[0]
        elif len(phrases)==2:joined=phrases[0]+particle(phrases[0],'와')+' '+phrases[1]
        else:joined=', '.join(phrases)
        return joined+particle(phrases[-1],'가')+' 이어집니다.',orders
    if len(seq)>5:
        found=[]
        for token in ('포핸드','백핸드','슬라이스'):
            if any(token in (s.get('shot') or '') for s in seq[2:-1]):found.append(token)
        if found:
            joined=found[0] if len(found)==1 else found[0]+particle(found[0],'와')+' '+', '.join(found[1:])
            return joined+' 타구가 이어집니다.',[s.get('order') for s in seq[2:-1]]
    return None,[]

def ending_statement(record,long_rally):
    seq=record['shot_sequence'];last=seq[-1];actor=position(last.get('player_position'));winner=position(record.get('point_winner'));finish=record.get('finish_type');shot=base_shot(last.get('shot'));prefix='긴 랠리 끝에 ' if long_rally else ''
    winner_text=f'{winner} 선수가 득점합니다.' if winner else '득점 선수는 확인되지 않았습니다.'
    if finish=='위너':
        if winner and actor and shot:
            count=record.get('shot_count');ordinal=f'{count}구째 ' if positive_int(count) else ''
            return f'{prefix}{actor} 선수가 {ordinal}{shot} 위너로 득점합니다.'
        return prefix+'종료 유형은 위너로 기록되어 있습니다. '+winner_text
    if finish in {'아웃','네트 실수'}:
        action='네트에 걸리' if finish=='네트 실수' else '아웃되'
        if actor and shot:return f"{prefix}{actor} 선수의 {shot}{particle(shot,'가')} {action}면서 "+winner_text
        label='네트 실수' if finish=='네트 실수' else '아웃'
        return prefix+f'종료 유형은 {label}로 기록되어 있습니다. 실수한 선수 또는 타구는 확인되지 않았습니다. '+winner_text
    return '포인트 종료 방식은 확인되지 않았습니다. '+winner_text

def generate_template(record):
    """Uses events only; never reads record['commentary'] or a model caption."""
    validation=validate_events(record);reviewed=record.get('commentary_reviewed') is True;statements=[]
    long_rally=not validation['errors'] and record.get('finish_type')!='더블폴트' and positive_int(record.get('shot_count')) and record['shot_count']>=10
    if validation['errors']:
        body='입력 이벤트의 사실관계 확인이 필요합니다. 검수 후 해설을 생성해 주세요.';status='blocked'
    elif record.get('finish_type')=='더블폴트':
        server=position(record.get('server_position'));winner=position(record.get('point_winner'))
        first=f'{server} 선수의 첫 번째 서브에 이어 두 번째 서브도 폴트가 됩니다.' if server else '두 차례 서브가 모두 폴트로 기록되어 있습니다. 서브 선수 위치는 확인되지 않았습니다.'
        second='랠리 없이 더블폴트로 '+(f'{winner} 선수가 득점합니다.' if winner else '포인트가 끝나며 득점 선수는 확인되지 않았습니다.')
        statements=[{'kind':'serve_attempts','text':first,'source_attempts':[1,2]},{'kind':'double_fault_ending','text':second,'source_attempts':[1,2]}];body=' '.join(s['text'] for s in statements);status='needs_confirmation' if validation['warnings'] else ('reviewed_events' if reviewed else 'draft')
    else:
        first,orders=opening_statement(record);statements.append({'kind':'opening','text':first,'source_orders':orders})
        middle,orders=middle_statement(record)
        if middle:statements.append({'kind':'key_flow','text':middle,'source_orders':orders})
        end=ending_statement(record,long_rally);statements.append({'kind':'ending','text':end,'source_orders':[record['shot_sequence'][-1].get('order')]});body=' '.join(s['text'] for s in statements);status='needs_confirmation' if validation['warnings'] else ('reviewed_events' if reviewed else 'draft')
    prefix='[이벤트 확인 필요] ' if status=='blocked' else ('[미검수 초안] ' if not reviewed else ('[확인 필요] ' if validation['warnings'] else ''))
    return {'text':body,'copy_text':prefix+body,'status':status,'source':'rule_template','qwen_auto_adopted':False,'commentary_reviewed':reviewed,'original_review_status_unchanged':True,'template_human_reviewed':False,'confirmed_data_eligible':reviewed and record.get('evaluation_eligible') is True and not validation['errors'] and not validation['warnings'],'long_rally':long_rally,'validation':validation,'statements':statements}

class Repository:
    def __init__(self,dataset:Path,oracle:Path,project:Path):
        self.dataset=dataset.resolve();self.oracle=oracle.resolve();self.project=project.resolve();raw=self.dataset.read_bytes();self.dataset_sha256=hashlib.sha256(raw).hexdigest();self.records={};self.oracle_outputs={};self.oracle_assessment={}
        for line in raw.decode('utf-8-sig').splitlines():
            if not line.strip():continue
            r=json.loads(line);cid=r.get('clip_id')
            if not isinstance(cid,str) or not re.fullmatch(r'M\d+_P\d+',cid) or cid in self.records:raise ValueError('clip_id 형식 또는 중복 확인 필요')
            if type(r.get('commentary_reviewed')) is not bool or type(r.get('evaluation_eligible')) is not bool:raise ValueError(cid+': 검수 플래그 형식 오류')
            if r['commentary_reviewed'] is not r['evaluation_eligible']:raise ValueError(cid+': 검수 플래그 불일치')
            path=Path(r['video_path']).resolve()
            if self.project not in path.parents or path.suffix.lower()!='.mp4' or not path.is_file():raise ValueError(cid+': 허용된 프로젝트 영상 경로가 아님')
            self.records[cid]=r
        if len(self.records)!=18:raise ValueError('최종 데이터는18개 포인트여야 합니다.')
        if self.oracle.exists():
            for line in (self.oracle/'predictions.jsonl').read_text().splitlines():
                r=json.loads(line);key=(r['clip_id'],r['condition']);self.oracle_outputs[key]=r
            assessment=self.oracle/'text_event_assessment.json'
            if assessment.exists():
                for r in json.loads(assessment.read_text())['reviews']:self.oracle_assessment[r['clip_id'],r['condition']]=r
        self.preview_records={}
        preview_manifest=Path(__file__).resolve().parent/'previews/manifest.json'
        if preview_manifest.is_file():
            for meta in json.loads(preview_manifest.read_text()).get('records',[]):
                cid=meta.get('clip_id')
                if cid not in self.records:continue
                preview=preview_manifest.parent/(cid+'.webm');source=Path(self.records[cid]['video_path']);st=source.stat()
                if not preview.is_file() or preview.stat().st_size!=meta.get('preview_bytes'):raise ValueError(cid+': 미리보기 파일 확인 필요')
                if st.st_size!=meta.get('source_size') or st.st_mtime_ns!=meta.get('source_mtime_ns'):raise ValueError(cid+': 원본 영상이 바뀌어 미리보기 재확인 필요')
                if hashlib.sha256(preview.read_bytes()).hexdigest()!=meta.get('preview_sha256'):raise ValueError(cid+': 미리보기 해시 확인 필요')
                self.preview_records[cid]=meta
        self.templates={cid:generate_template(r) for cid,r in self.records.items()}
    def summary(self):
        reviewed=sum(r['commentary_reviewed'] for r in self.records.values())
        return {'system_type':'event_based_semiautomatic','title':'이벤트 기반 반자동 테니스 중계','total':len(self.records),'reviewed':reviewed,'draft':len(self.records)-reviewed,'Qwen':'기존 Oracle 결과만 재사용 · 새 GPU 추론 없음','final_policy':'최종 해설은 규칙 템플릿 · Qwen 자동 반영 없음','preview_videos':len(self.preview_records),'template_version':'1.0','validation_errors':sum(bool(t['validation']['errors']) for t in self.templates.values())}
    def list_clips(self):
        return [{'clip_id':cid,'commentary_reviewed':r['commentary_reviewed'],'review_label':'검수 완료 데이터' if r['commentary_reviewed'] else '미검수 · 초안','server_position':r.get('server_position'),'point_winner':r.get('point_winner'),'finish_type':r.get('finish_type'),'shot_count':r.get('shot_count'),'serve_attempts':r.get('serve_attempts'),'has_qwen':any(k[0]==cid for k in self.oracle_outputs),'template_status':self.templates[cid]['status']} for cid,r in self.records.items()]
    def detail(self,cid):return self.detail_for(cid,self.records[cid],self.templates[cid])
    def detail_for(self,cid,r,template):
        """r/template: 원본 또는 사람이 승인한 이벤트 오버라이드를 반영한 레코드와 그 템플릿."""
        qwen=[]
        for condition,label in [('A_events_text','A · 정답 이벤트 텍스트'),('B_events_video','B · 정답 이벤트 + 영상')]:
            o=self.oracle_outputs.get((cid,condition))
            if o is None:continue
            a=self.oracle_assessment.get((cid,condition));conflict=bool(a and (a.get('winner_correct') is False or a.get('ending_description_faithful') is False or a.get('shot_flow','').startswith('incorrect')))
            qwen.append({'condition':condition,'label':label,'output':o['output'],'verified_for_final':False,'human_caption_reviewed':False,'auto_adopted':False,'oracle_events_provided':True,'known_reference_conflict':conflict,'existing_analysis_note':a.get('overall') if a else None,'existing_analysis_ai_assisted':a is not None,'generation_stats':o.get('generation_stats',{})})
        return {'clip_id':cid,'commentary_reviewed':r['commentary_reviewed'],'evaluation_eligible':r['evaluation_eligible'],'dataset_status':r.get('dataset_status'),'review_label':'검수 완료 데이터' if r['commentary_reviewed'] else '미검수 · 초안','server_position':r.get('server_position'),'receiver_position':r.get('receiver_position'),'point_winner':r.get('point_winner'),'finish_type':r.get('finish_type'),'error_position':(r.get('server_position') if r.get('finish_type')=='더블폴트' else r['shot_sequence'][-1].get('player_position')) if r.get('finish_type') in {'더블폴트','아웃','네트 실수'} else None,'shot_count':r.get('shot_count'),'rally_shot_count':r.get('rally_shot_count'),'serve_attempts':r.get('serve_attempts'),'shot_sequence':deepcopy(r['shot_sequence']),'video_url':'/video/'+cid,'original_video_url':'/original/'+cid,'video_is_preview':cid in self.preview_records,'playback_format':'VP8/WebM' if cid in self.preview_records else 'original MP4','template':deepcopy(template),'qwen':qwen,'final_source':'rule_template','read_only':True}
    def video_path(self,cid):return Path(self.records[cid]['video_path']).resolve()
    def playback_path(self,cid):return Path(__file__).resolve().parent/'previews'/(cid+'.webm') if cid in self.preview_records else self.video_path(cid)
