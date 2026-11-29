"""Build a portable, ungraded human-review packet from existing model outputs."""
_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
from collections import Counter
import csv,hashlib,json,re,shutil,struct
from xlsx_utils import create_workbook

ROOT=Path(__file__).resolve().parent
SOURCE=Path((_WS + "/tennis-vlm-experiments/qwen3-vl-4b-input-sweep/20261117-233222"))
PROJECT=Path((_WS + "/LLM/Tennis_VLM_Final"))
RATINGS=["정확","부분 정확","부정확","확인 불가"]
REQUIRED=["라켓","상체","스탠스","발 이동·배치","무릎","골반","임팩트"]
PHASE_KEYS=["ready","turn_takeback","forward_drop","impact","follow_finish"]
CLAIMS={
"02":[
 [(0,"라켓","라켓을 오른손에 들고 있다."),(0,"발 이동·배치","발을 약간 띄우고 있다."),(0,"발 이동·배치","발을 앞쪽으로 펴고 있다."),(0,"상체","몸을 약간 앞으로 기울이고 있다."),
  (1,"발 이동·배치","발끝이 코트 방향을 향한다."),(1,"무릎","무릎이 약간 굴곡된 상태다."),(1,"몸중심·균형","몸의 중심이 라켓을 향해 있다."),
  (2,"스탠스","스탠스가 라켓을 향해 약간 앞으로 기울어진 상태라고 서술한다."),(2,"스탠스","오픈 스탠스로 보인다.")],
 [(0,"상체","몸을 약간 왼쪽으로 돌린다."),(0,"상체","타격 팔을 뒤로 뻗는다."),(0,"라켓","라켓이 뒤로 빠져나가는 경로를 따라 움직인다."),
  (1,"발 이동·배치","발이 약간 뒤로 밀린다."),(1,"무릎","무릎이 약간 굴곡된 상태다."),(1,"골반","골반이 약간 왼쪽으로 기울어져 있다."),
  (2,"상체;발 이동·배치;무릎","발의 재배치와 무릎 굴곡이 몸을 약간 왼쪽으로 돌리는 동작을 보여준다고 해석한다.","연결 해석")],
 [(0,"라켓","라켓 헤드가 낮아진다."),(0,"상체","타격 팔이 라켓을 따라 앞으로 이동한다."),
  (1,"발 이동·배치","오른쪽 발이 먼저 지면에 닿는다."),(1,"무릎","무릎이 약간 펴진 상태다."),(1,"몸중심·균형","몸의 중심이 약간 앞으로 이동한다."),
  (2,"몸중심·균형","체중 이동 방향은 영상만으로 확인하기 어렵다고 서술한다.")],
 [(0,"임팩트","공과 라켓의 상대적 위치가 명확하지 않다고 서술한다."),(0,"발 이동·배치","임팩트 단계에서 발의 상태가 보이지 않는다고 서술한다."),(0,"무릎","임팩트 단계에서 무릎의 상태가 보이지 않는다고 서술한다."),
  (1,"임팩트","스트링과 공이 맞닿는 장면이 명확하지 않아 직접 접촉을 확인할 수 없다고 서술한다."),(2,"임팩트","접촉이 흐려 확인하기 어렵다고 서술한다.")],
 [(0,"라켓","라켓이 약간 오른쪽으로 지나간다."),(0,"상체","몸통이 약간 오른쪽으로 기울어져 있다."),(0,"골반","골반이 약간 오른쪽으로 기울어져 있다."),(0,"발 이동·배치","발이 약간 오른쪽으로 디디고 있다."),
  (1,"몸중심·균형","하체가 약간 오른쪽으로 기울어져 있다."),(1,"몸중심·균형","균형을 회복하는 움직임이 보인다고 서술한다.")]
],
"04":[
 [(0,"라켓","라켓을 오른손에 들고 있다."),(0,"발 이동·배치","발을 약간 띄워 준비 자세를 취한다."),
  (1,"발 이동·배치","발끝이 코트 방향을 향한다."),(1,"무릎","무릎이 약간 굴곡된 상태다."),
  (2,"스탠스","뉴트럴 스탠스라고 서술한다."),(2,"상체","몸을 약간 앞으로 기울인다."),(2,"라켓","라켓이 몸의 왼쪽에서 오른쪽으로 향한다.")],
 [(0,"상체","몸을 왼쪽으로 향해 돌린다."),(0,"상체","타격 팔을 뒤로 뻗는다."),(0,"라켓","라켓이 뒤로 빠져나가는 경로를 따라 움직인다."),
  (1,"발 이동·배치","오른쪽 발이 앞으로 나아간다."),(1,"골반","골반이 약간 왼쪽으로 기울어져 있다."),(2,"무릎","무릎이 약간 굴곡된 상태로 유지된다.")],
 [(0,"라켓","라켓 헤드가 낮아진다."),(0,"상체","타격 팔이 라켓을 따라 앞으로 이동한다."),
  (1,"발 이동·배치","오른쪽 발이 지면에 닿는다."),(1,"발 이동·배치","왼쪽 발이 약간 '들어간다'고 표현한다."),(1,"무릎","무릎이 펴지는 모습이 보인다고 서술한다."),
  (2,"몸중심·균형","체중 이동 방향은 영상만으로 확인하기 어렵다고 서술한다.")],
 [(0,"임팩트","공과 라켓의 상대적 위치가 명확하지 않다고 서술한다."),(0,"발 이동·배치","임팩트 단계에서 발의 상태가 보이지 않는다고 서술한다."),(0,"무릎","임팩트 단계에서 무릎의 상태가 보이지 않는다고 서술한다."),
  (1,"임팩트","스트링과 공이 맞닿는 장면이 명확하지 않아 직접 접촉을 확인할 수 없다고 서술한다.")],
 [(0,"라켓","라켓이 오른쪽으로 지나간다."),(0,"상체","몸통이 약간 오른쪽으로 기울어져 있다."),(0,"골반","골반이 약간 오른쪽으로 기울어져 있다."),
  (1,"발 이동·배치","오른쪽 발이 지면에 닿는다."),(1,"발 이동·배치","왼쪽 발이 약간 '들어간다'고 표현한다."),(1,"몸중심·균형","균형을 회복하는 움직임이 보인다고 서술한다.")]
],
"05":[
 [(0,"라켓","라켓을 오른손에 들고 있다."),(0,"발 이동·배치","발을 약간 띄워 준비 자세를 취한다."),
  (1,"발 이동·배치","발끝이 코트 방향을 향한다."),(1,"무릎","무릎이 약간 굴곡된 상태다."),
  (2,"스탠스","뉴트럴 스탠스로 보인다."),(2,"상체","몸을 약간 앞으로 기울인다.")],
 [(0,"상체","몸을 왼쪽으로 향해 턴한다."),(0,"상체","타격 팔을 뒤로 뻗는다."),(0,"라켓","라켓이 뒤로 빠져나가는 경로를 따라 움직인다."),
  (1,"발 이동·배치","오른쪽 발이 앞으로 나아간다."),(1,"골반","골반이 약간 왼쪽으로 기울어져 있다.")],
 [(0,"라켓","라켓 헤드가 낮아진다."),(0,"상체","타격 팔을 앞으로 뻗고 있다."),(0,"라켓","라켓이 타격 팔과 함께 앞으로 이동한다."),
  (1,"발 이동·배치","오른쪽 발이 지면에 닿고 있다."),(1,"무릎","무릎이 펴지는 모습이 보인다고 서술한다.")],
 [(0,"임팩트","공과 라켓의 상대적 위치가 명확하지 않다고 서술한다."),(0,"임팩트","접촉이 흐릿해 확인하기 어렵다고 서술한다."),
  (1,"발 이동·배치","임팩트 단계에서 발의 상태가 보이지 않는다고 서술한다."),(1,"무릎","임팩트 단계에서 무릎의 상태가 보이지 않는다고 서술한다."),(1,"임팩트","스트링과 공이 맞닿는 장면이 명확하지 않다고 서술한다.")],
 [(0,"라켓","라켓이 오른쪽으로 지나간다."),(0,"상체","몸통이 오른쪽으로 기울어져 있다."),(0,"골반","골반이 오른쪽으로 기울어져 있다."),
  (1,"발 이동·배치","오른쪽 발이 지면에 닿고 있다."),(1,"몸중심·균형","균형을 회복하는 움직임이 보인다고 서술한다.")]
]}
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(name,value):
    if (ROOT/name).exists():
        assert json.loads((ROOT/name).read_text())==value, "Existing packet data differs; refusing overwrite"
        return
    with (ROOT/name).open("x",encoding="utf-8") as f:json.dump(value,f,ensure_ascii=False,indent=2)
def write_csv(name,rows):
    if (ROOT/name).exists():
        with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
            assert list(csv.DictReader(f))==rows, "Existing review CSV differs; refusing overwrite"
        return
    with (ROOT/name).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def copy_asset(src,relative):
    dst=ROOT/relative
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src,dst)
    assert digest(src)==digest(dst)
    return {"source":str(src),"relative_path":relative,"sha256":digest(dst),"bytes":dst.stat().st_size}
def link(text,target):return {"text":text,"link":target}

source_file=SOURCE/"f8_s448/test_generations.json"
raw=json.loads(source_file.read_text())
assert raw["settings"]["condition"]=="f8_s448" and raw["settings"]["frames"]==8 and raw["settings"]["max_side"]==448
pre=json.loads((SOURCE/"preflight.json").read_text())
claims=[];stages=[];assets=[];frames=[];responses=[];label_drafts=[]
for pair in raw["pairs"]:
    video=pair["video"];cid=video.split("_FH_")[1].split("_")[0];answer=pair["base"]
    meta=next(v for v in pre["videos"] if v["video"]==video)
    src=PROJECT/"videos"/video
    assert digest(src)==meta["sha256"]
    vlink=f"media/videos/{cid}.mp4";clink=f"media/contact_sheets/{cid}.png"
    assets.append(copy_asset(src,vlink))
    assets.append(copy_asset(SOURCE/pair["media"]["contact_sheet"],clink))
    for index,seconds,path in zip(pair["media"]["source_indices"],pair["media"]["source_times_seconds"],pair["media"]["input_frame_files"]):
        target=f"media/frames/{cid}/frame-{index:06d}.png"
        assets.append(copy_asset(SOURCE/path,target))
        head=(ROOT/target).read_bytes()[:24]
        assert head[:8]==b"\x89PNG\r\n\x1a\n" and struct.unpack(">II",head[16:24])==(448,256)
        frames.append({"video_id":cid,"original_video":video,"frame_index":index,"time_seconds":seconds,"width":448,"height":256,"relative_path":target,"video_link":vlink,"contact_sheet":clink})
    response_dir=ROOT/"model_responses";response_dir.mkdir(exist_ok=True)
    if (response_dir/f"{cid}.txt").exists():
        assert (response_dir/f"{cid}.txt").read_text()==answer
    else:
        with (response_dir/f"{cid}.txt").open("x",encoding="utf-8") as f:f.write(answer)
    responses.append({"video_id":cid,"video":video,"response":answer,"response_utf8_sha256":hashlib.sha256(answer.encode()).hexdigest(),"media":pair["media"],"generation_stats":pair["generation_stats"]["base"]})
    matches=list(re.finditer(r"(?m)^[ \t]*[1-5]\.[^\n]+$",answer))
    assert len(matches)==5 and len(CLAIMS[cid])==5
    video_draft={"video":video,"source_video":"#5.mp4","split":"test","review_status":"미검수","is_training_ready":False,"phases":{}}
    for phase,(match,specs) in enumerate(zip(matches,CLAIMS[cid]),1):
        body_start=match.end();body_end=matches[phase].start() if phase<5 else len(answer)
        body=answer[body_start:body_end]
        sentence_records=[]
        for sm in re.finditer(r"[^.!?\n]+[.!?]+",body):
            text=sm.group().strip()
            if not text:continue
            start=body_start+sm.start()+len(sm.group())-len(sm.group().lstrip())
            end=body_start+sm.end()-len(sm.group())+len(sm.group().rstrip())
            assert answer[start:end]==text
            sentence_records.append((text,start,end))
        assert set(s[0] for s in specs)==set(range(len(sentence_records))),("Uncovered sentence",cid,phase)
        phase_claims=[]
        for index,spec in enumerate(specs,1):
            sentence_idx,categories,claim_text=spec[:3]
            quote,start,end=sentence_records[sentence_idx]
            cats=categories.split(";")
            claim_type=spec[3] if len(spec)>3 else ("가시성·불확실성 주장" if re.search("확인.{0,8}(?:어렵|없)|보이지|명확하지|흐릿|흐려",claim_text) else ("분류·추론 주장" if "스탠스" in categories else "관찰 주장"))
            claim_id=f"{cid}-P{phase}-C{index:02d}"
            record={"claim_id":claim_id,"video_id":cid,"video":video,"phase_index":phase,"phase_key":PHASE_KEYS[phase-1],"phase_title":match.group().strip(),
              "categories":cats,"claim_text":claim_text,"claim_type":claim_type,"source_sentence":quote,"source_sentence_index":sentence_idx+1,
              "source_span_start":start,"source_span_end":end,"source_response_sha256":hashlib.sha256(answer.encode()).hexdigest(),
              "review_status":"미검수","verdict":None,"evidence_start_seconds":None,"evidence_end_seconds":None,"evidence_frame_indices":[],
              "coordinate_basis":None,"evidence_reason":"","corrected_claim":"","original_video_visibility":None,"input_frames_visibility":None,
              "reviewer":"","video_link":vlink,"contact_sheet_link":clink}
            claims.append(record);phase_claims.append(record)
        coverage={category:[r["claim_id"] for r in phase_claims if category in r["categories"]] for category in REQUIRED}
        stage={"stage_id":f"{cid}-P{phase}","video_id":cid,"video":video,"phase_index":phase,"phase_key":PHASE_KEYS[phase-1],
               "phase_title":match.group().strip(),"model_stage_text":body.strip(),"claim_ids":[r["claim_id"] for r in phase_claims],
               "category_coverage":coverage,"model_unmentioned_categories":[k for k,v in coverage.items() if not v],"review_status":"미검수",
               "video_link":vlink,"contact_sheet_link":clink}
        stages.append(stage)
        video_draft["phases"][PHASE_KEYS[phase-1]]={"review_status":"미검수","approved_commentary":"","evidence_start_seconds":None,
           "evidence_end_seconds":None,"evidence_frame_indices":[],"visibility_limits":"","coordinate_basis":"","reviewer":"",
           "source_claim_ids":stage["claim_ids"],"model_suggestion":stage["model_stage_text"],"source_stage_id":stage["stage_id"]}
    label_drafts.append(video_draft)

write_json("claims.json",{"schema":"tennis-human-review-v1","source_model_id":raw["settings"]["model"],"source_revision":raw["settings"]["revision"],"allowed_verdicts":RATINGS,"claims":claims})
write_json("stages.json",stages);write_json("frames.json",frames)
write_json("model_responses/source_output.json",{"settings":raw["settings"],"responses":responses,"note":"Model outputs only; previous reference labels and existing evaluation scores are not included."})
write_json("five_stage_label_template.json",{"schema":"human-reviewed-five-stage-label-draft-v1","is_training_ready":False,"review_status":"미검수","labels":label_drafts})
flat=[]
for r in claims:
    flat.append({"claim_id":r["claim_id"],"video_id":r["video_id"],"phase":r["phase_title"],"categories":";".join(r["categories"]),"model_claim":r["claim_text"],
      "original_sentence":r["source_sentence"],"claim_type":r["claim_type"],"verdict":"","evidence_start_seconds":"","evidence_end_seconds":"",
      "frame_indices":"","coordinate_basis":"","evidence_reason":"","corrected_claim":"","original_video_visibility":"","input_frames_visibility":"","reviewer":"","review_status":"미검수"})
write_csv("claims_review.csv",flat)
stage_rows=[{"stage_id":s["stage_id"],"video_id":s["video_id"],"phase":s["phase_title"],"source_claim_ids":";".join(s["claim_ids"]),
  "approved_commentary":"","evidence_start_seconds":"","evidence_end_seconds":"","frame_indices":"","visibility_limits":"","coordinate_basis":"","reviewer":"","review_status":"미검수"} for s in stages]
write_csv("five_stage_labels_review.csv",stage_rows)

intro=[
 ["항목","내용"],
 ["자료 목적","02·04·05 영상의 8프레임·448px 모델 주장을 사람이 검수하는 자료. 모델 문구는 실제 정답이 아니다."],
 ["기본 상태",f"주장 {len(claims)}개와 단계 15개는 모두 미검수. 판정은 빈칸이며 자동 점수를 넣지 않았다."],
 ["사용 순서","영상 및 프레임 시트의 링크로 MP4와 프레임을 열고, 각 영상 주장검수 시트의 노란 입력 칸을 작성한다."],
 ["정확","주장 전체가 실제 영상에서 확인되는 관찰과 일치할 때 선택한다. 근거 시각/프레임과 이유를 남긴다."],
 ["부분 정확","일부 내용·정도·방향·시점만 맞는 경우. 맞는 부분과 바꿀 부분을 수정 문장에 구분한다."],
 ["부정확","영상에서 확인되는 관찰과 명백히 다른 경우. 단순히 잘 안 보인다는 이유로 선택하지 않는다."],
 ["확인 불가","가림·흐림·샘플 간격·기준 불명확 등으로 충분한 근거가 없는 경우. 확인 불가 이유를 적는다."],
 ["기준","판정은 원본 영상 기준. 모델 입력 8프레임에서의 가시성은 별도 칸에 남긴다. 둘의 가시성 차이를 메모한다."],
 ["시각","초 단위 시간은 각 클립 시작=0초 기준. 프레임 번호는 0부터 시작한다. 단계의 실제 시간 구간은 사람이 정하며 미리 배정하지 않았다."],
 ["좌우/임팩트","화면/선수/코트 기준을 명시한다. 접촉 확인 불가는 접촉이 없었다는 뜻이 아니다. 발 이동만으로 체중 분포를 확정하지 않는다."],
 ["미언급","원문에서 언급하지 않은 범주는 모델 미언급이다. 이것은 사람의 확인 불가 판정과 다르다."],
 ["입력 상태","판정을 고르면 검수 중. 이유·검수자와 근거 시각/프레임을 채우면 검수 입력 완료로 표시된다. 확인 불가는 이유·검수자로 표시 가능하다. 이 표시는 정답 승인과 별개다."],
 ["라벨 작성","5단계 라벨 초안 시트의 승인 해설은 비어 있다. 검수 근거와 수정 문장만 참고해 사람이 작성하고, 별도 승인한 뒤 사용한다."],
 ["매체 링크","ZIP 전체를 압축 해제해야 상대 링크가 유지된다. 링크가 열리지 않으면 media/videos 및 media/frames 폴더에서 직접 연다."],
 ["원문 추적","각 주장에 원문 문장과 ID가 있다. JSON에는 원문 문자 위치와 해시도 있다. 주장 요약이 애매하면 원문을 우선 확인한다."],
 ["CSV/JSON","Excel과 CSV/JSON은 자동 동기화되지 않는다. 한 가지를 검수 원본으로 정하고 완료본을 별도 이름으로 저장한다."],
]
sheets=[{"name":"검수 안내","rows":intro,"widths":[20,130],"filter":False,"row_height":52}]
frame_rows=[["영상","원래 파일명","프레임 번호","클립 시각(초)","입력 크기","영상","프레임","8장 모음"]]
for r in frames:
    frame_rows.append([r["video_id"],r["original_video"],r["frame_index"],r["time_seconds"],"448×256",
       link("영상 열기",r["video_link"]),link("프레임 열기",r["relative_path"]),link("8장 모음",r["contact_sheet"])])
sheets.append({"name":"영상 및 프레임","rows":frame_rows,"widths":[9,43,14,18,16,16,16,16],"row_height":30,"freeze_cols":2})
headers=["주장 ID","영상","단계","범주","모델 주장(요약)","모델 원문 문장","영상 열기","8프레임 모음","주장 종류","판정","근거 시작(초)","근거 끝(초)","근거 프레임 번호","좌우/공간 기준","판정 근거·이유","수정/보완 문장","원본 영상 가시성","입력 8프레임 가시성","검수자","검수 상태"]
for cid in ("02","04","05"):
    selected=[r for r in claims if r["video_id"]==cid];rows=[headers]
    for number,r in enumerate(selected,2):
        formula=f'IF(J{number}="","미검수",IF(AND(O{number}<>"",S{number}<>"",OR(J{number}="확인 불가",K{number}<>"",M{number}<>"")),"검수 입력 완료","검수 중"))'
        rows.append([r["claim_id"],cid,r["phase_title"]," / ".join(r["categories"]),r["claim_text"],r["source_sentence"],
          link("영상 열기",r["video_link"]),link("8장 모음",r["contact_sheet_link"]),r["claim_type"]]+[""]*10+
          [{"formula":formula,"value":"미검수"}])
    last=len(rows);duration=next(v["duration_frame_count_over_fps_seconds"] for v in pre["videos"] if f"_FH_{cid}_" in v["video"])
    sheets.append({"name":cid+"_주장검수","rows":rows,"widths":[16,8,32,22,48,65,14,14,22,18,16,16,23,20,48,48,22,24,18,24],"row_height":92,"freeze_cols":4,
      "editable_cols":set(range(10,20)),"validations":[{"range":f"J2:J{last}","values":RATINGS},{"range":f"K2:L{last}","type":"decimal","min":0,"max":duration+1/60},
        {"range":f"N2:N{last}","values":["화면 기준","선수 기준","코트 기준","불명확","해당 없음"]},
        {"range":f"Q2:R{last}","values":["명확","일부만 보임","불분명/가림","판단 불가","해당 없음"]}]})
original_rows=[["단계 ID","영상","단계","모델 원문(이 단계)","라켓 주장 ID","상체 주장 ID","스탠스 주장 ID","발 주장 ID","무릎 주장 ID","골반 주장 ID","임팩트 주장 ID","영상","프레임 모음"]]
draft_rows=[["단계 ID","영상","단계","참고 주장 ID","모델 원문(참고만)","승인 해설(사람 작성)","근거 시작(초)","근거 끝(초)","근거 프레임/주장 ID","가시성 한계·기준","검수자","승인 상태","영상","프레임 모음"]]
for s in stages:
    original_rows.append([s["stage_id"],s["video_id"],s["phase_title"],s["model_stage_text"]]+["; ".join(s["category_coverage"][cat]) or "모델 미언급" for cat in REQUIRED]+[link("영상 열기",s["video_link"]),link("8장 모음",s["contact_sheet_link"])])
    draft_rows.append([s["stage_id"],s["video_id"],s["phase_title"],"; ".join(s["claim_ids"]),s["model_stage_text"],"","","","","","","미검수",link("영상 열기",s["video_link"]),link("8장 모음",s["contact_sheet_link"])])
sheets.append({"name":"5단계 응답 원문","rows":original_rows,"widths":[15,8,36,100,24,24,24,24,24,24,24,16,16],"row_height":160,"freeze_cols":3})
sheets.append({"name":"5단계 라벨 초안","rows":draft_rows,"widths":[15,8,36,42,85,85,18,18,30,50,18,22,16,16],"row_height":160,"freeze_cols":3,
  "editable_cols":set(range(6,13)),"validations":[{"range":"L2:L16","values":["미검수","작성 중","검수 완료"]},{"range":"G2:H16","type":"decimal","min":0,"max":2.25}]})
create_workbook(ROOT/"검수표.xlsx",sheets)
write_json("packet_manifest.json",{"client_date":"2026-11-18","source_result":str(source_file),"source_result_sha256":digest(source_file),
 "model_id":raw["settings"]["model"],"model_revision":raw["settings"]["revision"],"condition":"f8_s448","frames":8,"actual_width":448,"actual_height":256,
 "claims":len(claims),"stages":len(stages),"frame_images":len(frames),"videos":3,"allowed_verdicts":RATINGS,"all_initial_status":"미검수",
 "all_initial_verdicts":None,"approved_commentary_prefilled":False,"assets":assets,"workbook_sheets":[s["name"] for s in sheets],
 "note":"No motion accuracy was judged. Summaries are manually decomposed model claims, not reference answers; full source sentences and character spans are retained."})
print(json.dumps({"review_dir":str(ROOT),"claims":len(claims),"stages":len(stages),"frame_images":len(frames),"workbook_sheets":len(sheets),"claims_by_video":dict(Counter(r["video_id"] for r in claims))},ensure_ascii=False))

