_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
from statistics import mean
import csv,hashlib,json,re,subprocess

ROOT=Path((_WS + "/tennis-vlm-experiments/qwen3-vl-4b-input-sweep/20261117-233222"))
BASE=Path((_WS + "/tennis-vlm-experiments/qwen3-vl-4b-video/20261117-231353"))
LABELS={"f8_s320":"8프레임·320px","f8_s448":"8프레임·448px","f16_s320":"16프레임·320px","f16_s448":"16프레임·448px"}
sources={"f8_s320":BASE/"test_generations.json",**{tag:ROOT/tag/"test_generations.json" for tag in ("f8_s448","f16_s320","f16_s448")}}
data={tag:json.loads(path.read_text()) for tag,path in sources.items()}
assert all(r["status"]=="completed" and len(r["pairs"])==3 for r in data.values())
control_keys=("model","revision","compute_dtype","attention_implementation","seed","prompt_sha256","do_sample","sampling","max_new_tokens","adapter")
control_diff={tag:{k:{"baseline":data["f8_s320"]["settings"].get(k),"condition":r["settings"].get(k)} for k in control_keys if data["f8_s320"]["settings"].get(k)!=r["settings"].get(k)} for tag,r in data.items()}
controlled=not any(control_diff.values())
assert all(r["packages"]==data["f8_s320"]["packages"] for r in data.values())
terms={
 "스탠스":r"스탠스", "테이크백/백스윙":r"테이크\s*백|백스윙",
 "포워드/전진 스윙":r"포워드\s*스윙|전진\s*스윙",
 "라켓 드랍/드롭":r"라켓\s*드[랍롭]", "팔로우스루":r"팔로[우]?\s*스루",
 "피니시":r"피니시", "타격 팔":r"타격\s*팔", "비타격 팔":r"비타격\s*팔",
 "체중 이동":r"체중\s*이동", "지지 발/접지":r"지지\s*발|접지",
 "무릎 굴곡":r"무릎.{0,20}(?:굴곡|굽|굽혀)", "골반":r"골반",
}
notes={
 ("f8_s320","02"):("발은 약간 빌려진 형태","'빌려진 형태'는 의미가 불명확한 표현 후보. 마지막 문장도 잘림."),
 ("f8_s320","04"):("왼쪽 발은 땅에서 들어가며","발의 동작을 뜻하는 '땅에서 들어가며'가 불명확함. 영상에서 무엇을 지칭하는지 검수 필요."),
 ("f8_s320","05"):("발은 약간 굴곡되며","어느 관절/동작을 지칭하는지 불명확. 동작 오류라고 확정하지 않음."),
 ("f8_s448","02"):("스탠스는 라켓을 향해 약간 앞으로 기울어진 상태","스탠스 근거가 라켓/몸 기울기 중심으로 서술됨. 다른 조건의 뉴트럴/구분 불가와 분류가 달라 발 배치 검수 필요."),
 ("f8_s448","04"):("왼쪽 발은 약간 들어가며","발이 들리는지 이동하는지 어휘가 모호함. 형식 완성을 동작 정확성으로 간주하지 않음."),
 ("f8_s448","05"):("스탠스는 뉴트럴 스탠스로 보이며","기존 8·320의 스탠스 구분 불가와 달라짐. 정보가 늘어 정확해진 것인지 단정할 수 없음."),
 ("f16_s320","02"):("타격 팔은 뒤로 이동하면서 라켓을 앞으로 뻗습니다","전진 단계에 뒤/앞 방향이 섞여 표현됨. 좌표 기준과 실제 팔·라켓 궤적 검수 필요."),
 ("f16_s320","04"):("발은 오른쪽 발이 앞으로 이동하면서 왼쪽 발은 뒤로 이동하는 모습을 보입니다","동일 문장이 스윙/피니시에 반복됨. 스탠스는 다른 조건과 분류가 달라짐."),
 ("f16_s320","05"):("발은 오른쪽 발이 먼저 지면에 닿고, 무릎은 펴지는 형태로 유지된다","동일 문장 반복과 640토큰 잘림. 실제 지지 발과 무릎 변화는 미검수."),
 ("f16_s448","02"):("상체·라켓과 하체가 모두 보이는 단계는 두 영역을 함께 설명하지만","피니시에서 실제 동작 대신 지시문을 설명하는 메타 서술이 섞임."),
 ("f16_s448","04"):("발은 다시 디디거나 균형을 회복하는 움직임을 보이지 않습니다","다른 세 조건은 균형 회복을 보인다고 서술. 상반된 주장이므로 사람이 영상 확인 전 어느 쪽도 정답 처리하지 않음."),
 ("f16_s448","05"):("타격 팔은 앞으로 이동하면서 라켓이 뒤로 빠져나가는 경로","앞/뒤 방향이 혼재한 서술과 발·중심 이동 문장 반복. 실제 궤적 정확성은 미검수."),
}
def write_json(name,value):
    with (ROOT/name).open("x",encoding="utf-8") as f: json.dump(value,f,ensure_ascii=False,indent=2)
def csv_file(name,rows):
    with (ROOT/name).open("x",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def clip_id(name): return name.split("_FH_")[1].split("_")[0]
def text_parts(answer):
    matches=list(re.finditer(r"(?m)^[ \t]*\*{0,2}[1-5]\.[ \t]*[^\n]+$",answer))
    return [answer[m.end():matches[i+1].start() if i+1<len(matches) else len(answer)].strip() for i,m in enumerate(matches)]
def sentences(text):
    return [s.strip() for s in re.findall(r"[^.!?\n]+[.!?]+",text)]
def short(value,n=105):
    return value if len(value)<=n else value[:n]+"…"
def cell(value):
    return str(value).replace("|","/").replace("\n","<br>")

rows=[];ledgers=[];frames=[];all_responses=[];human=[]
for tag,r in data.items():
    for p in r["pairs"]:
        cid=clip_id(p["video"]); m=p["measurements"]["base"]; stats=p["generation_stats"]["base"]; check=p["format_checks"]["base"]
        parts=text_parts(p["base"]);body="\n".join(parts);ss=sentences(body)
        complete=check["all_headings_in_order_once"] and len(check["sections"])==5 and all(s["nonempty"] and s["complete_sentence_count"]>0 and s["ends_with_sentence_punctuation"] for s in check["sections"]) and not stats["reached_token_limit"]
        term_list=[term for term,pattern in terms.items() if re.search(pattern,body)]
        quote,note=notes[(tag,cid)]
        assert quote in p["base"],(tag,cid,quote)
        stance_types=list(dict.fromkeys(re.findall(r"세미\s*오픈|클로즈드|뉴트럴|오픈",body)))
        stance_unknown=bool(re.search(r"스탠스\s*구분.{0,12}어렵|스탠스.{0,12}확인\s*불가",body))
        ledger={
          "condition":tag,"video":p["video"],"automatic_five_stage_text_completion":complete,
          "automatic_1_to_3_sentence_rule":check["one_to_three_complete_sentences_per_stage"],
          "tennis_terms_in_body":term_list,"term_scan_note":"Headings excluded; word presence is not accuracy and synonym absence is not a missing concept.",
          "racket_motion_model_text":parts[2] if len(parts)>2 else "",
          "stance_types_claimed":stance_types,"stance_uncertain_phrase_present":stance_unknown,
          "foot_model_sentences":[s for s in ss if re.search(r"발|디디|접지",s)],
          "knee_model_sentences":[s for s in ss if "무릎" in s],
          "hip_model_sentences":[s for s in ss if "골반" in s],
          "impact_model_text":parts[3] if len(parts)>3 else "",
          "contact_assertion_text_flags":check["contact_warnings"],
          "contact_evidence_status":"Not judged from video; zero text flags is not a finding of accuracy.",
          "exact_duplicate_sentences":check["exact_duplicate_sentences"],
          "extra_exact_duplicate_count":check["extra_duplicate_count"],
          "text_review_example":quote,"text_review_note":note,
          "truncated":stats["reached_token_limit"],"ended_with_eos":stats["ended_with_eos"],
          "human_motion_accuracy":{"racket":None,"stance_and_feet":None,"knees_and_hips":None,"impact_evidence":None},
          "human_review_status":"미검수 — 실제 영상에 대한 사람 검수 필요"
        }
        ledgers.append(ledger)
        med=p["media"];times=med.get("source_times_seconds",[i/med["source_fps"] for i in med["source_indices"]])
        rows.append({
         "condition":tag,"video":p["video"],"frames":r["settings"]["frames"],"max_side":r["settings"]["max_side"],
         "actual_width":med["width"],"actual_height":med["height"],"video_tokens":med["video_tokens"],
         "input_tokens":p["input_tokens"],"generated_tokens":stats["generated_tokens"],"eos":stats["ended_with_eos"],
         "token_limit_reached":stats["reached_token_limit"],"finish_reason":stats["finish_reason"],
         "generation_seconds":m["generation_seconds"],"preprocess_seconds":m["preprocess_and_transfer_seconds"],
         "tokens_per_second":m["tokens_per_second"],"torch_peak_allocated_gib":m["peak_allocated_bytes"]/1024**3,
         "torch_peak_reserved_gib":m["peak_reserved_bytes"]/1024**3,"device_peak_mib":m["nvidia_smi_sampled_peak_used_mib"],
         "sampled_min_free_mib":m["nvidia_smi_sampled_min_free_mib"],"max_sampling_gap_seconds":max(b-a for a,b in zip(times,times[1:])),
         "five_stage_text_complete":complete,"one_to_three_sentence_rule":check["one_to_three_complete_sentences_per_stage"],
         "extra_exact_duplicates":check["extra_duplicate_count"],"contact_text_warning_types":len(check["contact_warnings"]),
         "tennis_terms_body":", ".join(term_list),"human_motion_accuracy":"not_reviewed",
         "frame_indices":json.dumps(med["source_indices"]),"input_rgb_sha256":med["sampled_rgb_sha256"],
         "generation_settings_controlled":controlled,
        })
        source_root=BASE if tag=="f8_s320" else ROOT
        frame_entry={"condition":tag,"video":p["video"],"frames":r["settings"]["frames"],"width":med["width"],"height":med["height"],
                     "indices":med["source_indices"],"times_seconds":times,"sampled_rgb_sha256":med["sampled_rgb_sha256"],
                     "input_frame_files":[str(source_root/path) for path in med["input_frame_files"]],
                     "contact_sheet":str(source_root/med["contact_sheet"])}
        frames.append(frame_entry)
        all_responses.append((tag,p))
        human.append({"condition":tag,"video":p["video"],"source_video":str(Path((_WS + "/LLM/Tennis_VLM_Final/videos"))/p["video"]),
                      "input_contact_sheet":frame_entry["contact_sheet"],"racket_accuracy":"","stance_foot_accuracy":"","knee_hip_accuracy":"",
                      "impact_claim_supported":"","evidence_time_seconds":"","rater":"","notes":"","status":"미검수"})
summaries=[]
for tag in data:
    selected=[r for r in rows if r["condition"]==tag]
    summaries.append({
      "condition":tag,"frames":selected[0]["frames"],"max_side":selected[0]["max_side"],
      "actual_size":f'{selected[0]["actual_width"]}x{selected[0]["actual_height"]}',
      "video_tokens":selected[0]["video_tokens"],"input_tokens":selected[0]["input_tokens"],
      "device_peak_mib":max(r["device_peak_mib"] for r in selected),
      "torch_peak_allocated_gib":max(r["torch_peak_allocated_gib"] for r in selected),
      "torch_peak_reserved_gib":max(r["torch_peak_reserved_gib"] for r in selected),
      "mean_generation_seconds":mean(r["generation_seconds"] for r in selected),
      "generated_tokens_02_04_05":"/".join(str(r["generated_tokens"]) for r in selected),
      "eos_count":sum(r["eos"] for r in selected),"truncated_count":sum(r["token_limit_reached"] for r in selected),
      "five_stage_text_complete_count":sum(r["five_stage_text_complete"] for r in selected),
      "one_to_three_sentence_rule_count":sum(r["one_to_three_sentence_rule"] for r in selected),
      "extra_exact_duplicates_total":sum(r["extra_exact_duplicates"] for r in selected),
      "contact_text_warning_types_total":sum(r["contact_text_warning_types"] for r in selected),
      "human_motion_accuracy":"미검수",
    })
write_json("control-check.json",{"generation_settings_matched":controlled,"compared_keys":control_keys,"differences":control_diff,
 "packages_identical":True,"baseline_reexecuted":False,"new_gpu_inferences":9,"caveat":"Same generation policy, but latency is single-run with different output lengths and warmup/order effects."})
write_json("comparison.json",{"conditions":summaries,"per_video_metrics":rows,"text_quality_ledgers":ledgers,
 "classification":"Exploratory; all motion accuracy scores unassigned pending human video review","generation_settings_matched":controlled})
csv_file("condition_summary.csv",summaries);csv_file("per_video_metrics.csv",rows);csv_file("human_review_template.csv",human)
write_json("frame_manifest.json",frames)
with (ROOT/"responses.md").open("x",encoding="utf-8") as f:
    f.write("# 네 입력 조건의 모델 응답 전문\n\n모델 원문을 편집하지 않았다. 실제 동작 정확성은 미검수이며 최종 독립 평가가 아니다. 모든 출력 상한은 640이다.\n")
    for tag,p in all_responses:
        s=p["generation_stats"]["base"]
        f.write(f'\n## {LABELS[tag]} / {p["video"]}\n\n생성 {s["generated_tokens"]}토큰, 종료 {s["finish_reason"]}\n\n')
        if s["reached_token_limit"]: f.write("**토큰 상한에서 잘린 원문이다.**\n\n")
        f.write(p["base"]+"\n")
with (ROOT/"quality_comparison.md").open("x",encoding="utf-8") as f:
    f.write("# 영상별 해설 품질 비교 — 자동/텍스트 검사와 사람 검수 구분\n\n")
    f.write("아래 '완결'은 제목·문장 부호·출력 종료에 대한 자동 판정이다. 용어, 라켓·발·무릎·골반 문구는 모델이 쓴 주장이지 검증된 동작이 아니다. 모든 실제 동작 정확성은 사람 영상 검수가 필요하며 점수는 부여하지 않았다. 접촉 경고 0도 영상 근거가 충분하다는 뜻이 아니다. 전문 용어는 제목을 제외한 본문에서만 찾았으며 동의어/일반어로 설명한 개념을 누락으로 단정하지 않는다.\n")
    for cid in ("02","04","05"):
        ls=[next(x for x in ledgers if x["condition"]==tag and clip_id(x["video"])==cid) for tag in data]
        f.write(f"\n## 영상 {cid}\n\n| 항목 | "+" | ".join(LABELS[tag] for tag in data)+" |\n|---|"+"---|"*4+"\n")
        aspects=[
         ("5단계 텍스트 완결 / 1~3문장 규칙",[(("완결" if l["automatic_five_stage_text_completion"] else "미완결")+" / "+("준수" if l["automatic_1_to_3_sentence_rule"] else "미준수")) for l in ls]),
         ("본문 테니스 용어(존재만)",[", ".join(l["tennis_terms_in_body"]) or "검출 없음" for l in ls]),
         ("라켓 움직임(모델 주장, 미검수)",[short(l["racket_motion_model_text"]) for l in ls]),
         ("스탠스·발(모델 주장, 미검수)",[("분류: "+(", ".join(l["stance_types_claimed"]) or "없음")+("; 구분 어려움 표현 있음" if l["stance_uncertain_phrase_present"] else "")+" / "+short(l["foot_model_sentences"][0] if l["foot_model_sentences"] else "없음",85)) for l in ls]),
         ("무릎·골반(모델 주장, 미검수)",[short(l["knee_model_sentences"][0] if l["knee_model_sentences"] else "무릎 문구 없음",75)+" / "+short(l["hip_model_sentences"][0] if l["hip_model_sentences"] else "골반 문구 없음",75) for l in ls]),
         ("근거 없는 접촉 단정 위험",[f'규칙 경고 {len(l["contact_assertion_text_flags"])}종류; 영상 근거 미검수' for l in ls]),
         ("반복·어색한 표현/검수 후보",[f'정확 문장 추가 반복 {l["extra_exact_duplicate_count"]}회. '+l["text_review_note"]+' 예: “'+short(l["text_review_example"],85)+'”' for l in ls]),
         ("출력 잘림 / EOS",[(("잘림" if l["truncated"] else "잘림 없음")+" / "+str(l["ended_with_eos"])) for l in ls]),
        ]
        for label,values in aspects: f.write("| "+label+" | "+" | ".join(cell(v) for v in values)+" |\n")
    f.write("\n## 해석\n\n8·448은 이 세 영상에서 5단계 텍스트 완결 3/3, 잘림 0, 정확 문장 반복 0이었다. 16·448도 텍스트 완결 3/3이지만 05번 문장 반복과 전후 방향 서술 혼재, 02번 지시문 메타 서술, 04번 균형 회복에 대한 다른 조건과의 상반된 주장이 남았다. 스탠스 분류도 조건에 따라 바뀐다. 이것은 8·448의 동작 정확성 우위나 16·448의 실제 오답을 증명하지 않는다. 사람 검수 전에는 어느 조건도 정확성 정답으로 채택하지 않는다.\n")
    f.write("\nhuman_review_template.csv에서 원본 영상과 입력 프레임을 함께 보고 근거 시각을 남겨야 한다. 보이지 않거나 불확실한 동작은 정확하다고 채점하지 않는다. 테스트 재사용에 따른 탐색적 선택이므로 새 보류 영상에서 별도로 확인해야 한다.\n")
before=json.loads((ROOT/"protected-before.json").read_text())
after={}
for root in (Path((_WS + "/LLM/Tennis_VLM_Final")),Path((_WS + "/tennis-vlm-experiments/qwen3-vl-4b")),Path((_WS + "/tennis-vlm-experiments/qwen3-vl-4b-video"))):
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st=p.stat();after[str(p)]={"size":st.st_size,"mtime_ns":st.st_mtime_ns,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
diff=[key for key in sorted(set(before)|set(after)) if before.get(key)!=after.get(key)]
write_json("preservation-check.json",{"protected_files":len(before),"unchanged":not diff,"differences":diff})
(ROOT/"gpu-after.txt").write_text(subprocess.check_output(["nvidia-smi"],text=True))
write_json("summary.json",{"status":"completed","conditions":summaries,"new_inferences":9,"baseline_inferences_reused":3,
 "generation_settings_controlled":controlled,"protected_files_unchanged":not diff,"oom_count":0,"lora_training_executed":False,
 "human_motion_accuracy":"not_reviewed","initial_lora_candidate":"f8_s448",
 "candidate_basis":"Observed formatting completion 3/3, no truncation or exact within-response repeats, 448 video tokens and low measured inference memory. This is not a demonstrated motion-accuracy win or a guarantee of training memory fit.",
 "secondary_candidate":"f16_s320 if human video review shows a useful temporal-detail benefit; training VRAM must be smoke-tested separately."})
print(json.dumps({"conditions":summaries,"controlled":controlled,"protected_unchanged":not diff},ensure_ascii=False))
assert not diff

