"""Reference evaluation only. Never imported by GPU inference."""
from pathlib import Path
from collections import Counter
import argparse,csv,json,re,unicodedata
ROOT=Path(__file__).resolve().parent
def validated_parse(text):
    start=text.find("{")
    if start<0:return None
    try:
        value,end=json.JSONDecoder().raw_decode(text[start:])
        return value if isinstance(value,dict) else None
    except json.JSONDecodeError:return None
def norm(value):
    return re.sub(r"\s+","",unicodedata.normalize("NFKC",value)).strip().lower() if isinstance(value,str) else ""
WINNER={k:v for v,keys in {"위쪽":["위쪽","위쪽 선수","화면 위쪽","화면 위쪽 선수","상단","상단 선수","top"],"아래쪽":["아래쪽","아래쪽 선수","화면 아래쪽","화면 아래쪽 선수","하단","하단 선수","bottom"]}.items() for k in map(norm,keys)}
FINISH={k:v for v,keys in {"위너":["위너","위너 샷","winner"],"아웃":["아웃","아웃 실수","out"],"네트 실수":["네트 실수","네트","네트 에러","네트에 걸림","net error"],"더블폴트":["더블폴트","더블 폴트","double fault"],"기타":["기타"]}.items() for k in map(norm,keys)}
FAMILIES={"서브":r"서브|서비스|serve","포핸드":r"포핸드|forehand","백핸드":r"백핸드|backhand","발리":r"발리|volley","스매시":r"스매시|스매쉬|smash","슬라이스":r"슬라이스|slice","로브":r"로브|lob","드롭샷":r"드롭\s*샷|드랍\s*샷|drop\s*shot"}
def types(text,prediction=False):
    if not isinstance(text,str):return set()
    if prediction and re.search(r"불가|불명확|불확실|모르|추정|가능성|또는",text):return set()
    found={k for k,pattern in FAMILIES.items() if re.search(pattern,text,re.I)}
    if prediction and "/" in text and len(found)>1:return set()
    return found
def primary(text):
    found=types(text,True)
    return next((f for f in ("스매시","발리","서브","포핸드","백핸드") if f in found),None)
def lcs(a,b):
    line=[0]*(len(b)+1)
    for x in a:
        previous=0
        for j,y in enumerate(b,1):
            old=line[j];line[j]=previous+1 if x==y else max(line[j],line[j-1]);previous=old
    return line[-1]
def evaluate(mode):
    gold=[json.loads(x) for x in (ROOT/"dataset-snapshot.jsonl").read_text().splitlines() if x.strip()]
    result=json.loads((ROOT/mode/"results.json").read_text())
    assert len(result["records"])==18,"Inference is not complete"
    pred={r["clip_id"]:r for r in result["records"]}
    eligible=[r for r in gold if r["commentary_reviewed"] is True]
    assert len(eligible)==11
    evaluated=[];pending=[]
    for g in gold:
        cid=g["clip_id"];r=pred[cid]
        if g["commentary_reviewed"] is not True:
            pending.append({"clip_id":cid,"evaluation_status":"deferred_unreviewed","objective_scores":None,"subjective_scores":None})
            continue
        p=validated_parse(r.get("output","")) or {}
        gw=WINNER.get(norm(g.get("point_winner")));gf=FINISH.get(norm(g.get("finish_type")))
        pw=WINNER.get(norm(p.get("point_winner")));pf=FINISH.get(norm(p.get("finish_type")))
        reference_types=set().union(*(types(s.get("shot","")) for s in g.get("shot_sequence",[])))
        events=p.get("observed_shots",[])
        if not isinstance(events,list):events=[]
        predicted_types=set()
        for event in events:
            predicted_types|=types(event.get("shot","") if isinstance(event,dict) else event,True)
        tp=len(reference_types&predicted_types);fp=len(predicted_types-reference_types);fn=len(reference_types-predicted_types)
        precision=tp/(tp+fp) if tp+fp else 0.0;recall=tp/(tp+fn) if tp+fn else None
        f1=2*precision*recall/(precision+recall) if recall is not None and precision+recall else 0.0
        gt_order=[primary(s.get("shot","")) for s in g.get("shot_sequence",[])]
        gt_order=[x for x in gt_order if x]
        pr_order=[primary(e.get("shot","") if isinstance(e,dict) else e) for e in events]
        pr_order=[x for x in pr_order if x]
        overlap=lcs(gt_order,pr_order)
        commentary=p.get("commentary","") if isinstance(p.get("commentary",""),str) else ""
        candidate=[]
        if pw and gw and pw!=gw:candidate.append("structured_winner_contradicts_reviewed_gold")
        if pf and gf and pf!=gf:candidate.append("structured_finish_contradicts_reviewed_gold")
        if predicted_types-reference_types:candidate.append("shot_types_absent_from_reference_need_video_review")
        if re.search(r"km/?h|킬로미터|시속|[0-9]+\s*(?:대|:)\s*[0-9]+|조코비치|메드베데프|알카라스|미노르",commentary):
            candidate.append("extra_names_scores_speed_need_video_review")
        item={"clip_id":cid,"mode":mode,"evaluation_status":"eligible_reviewed_gold","inference_status":r["status"],"json_parse_success":validated_parse(r.get("output","")) is not None,
          "gold_point_winner":gw,"predicted_point_winner":pw,"raw_predicted_point_winner":p.get("point_winner"),
          "winner_status":"unscorable_gold" if gw is None else ("abstained_or_unparsed" if pw is None else ("correct" if pw==gw else "incorrect")),
          "winner_correct":None if gw is None else bool(pw is not None and pw==gw),
          "gold_finish_type":gf,"predicted_finish_type":pf,"raw_predicted_finish_type":p.get("finish_type"),
          "finish_status":"unscorable_gold" if gf is None else ("abstained_or_unparsed" if pf is None else ("correct" if pf==gf else "incorrect")),
          "finish_correct":None if gf is None else bool(pf is not None and pf==gf),
          "reference_shot_types":sorted(reference_types),"predicted_shot_types":sorted(predicted_types),"type_tp":tp,"type_fp":fp,"type_fn":fn,
          "type_precision":precision,"type_recall":recall,"type_f1":f1,"extra_reference_absent_types":sorted(predicted_types-reference_types),
          "sequence_overlap_lcs":overlap,"sequence_reference_length":len(gt_order),"sequence_predicted_length":len(pr_order),
          "sequence_overlap_note":"Type-order text overlap only; not frame-aligned event accuracy or a rally-flow correctness score",
          "reference_commentary":g["commentary"],"predicted_commentary":commentary,"result_evidence":p.get("result_evidence"),
          "reference_contradiction_and_unverified_candidates":candidate,
          "rally_flow_subjective_score":None,"naturalness_subjective_score":None,"human_subjective_review_status":"not_reviewed"}
        evaluated.append(item)
    summary={"mode":mode,"eligible_count":11,"deferred_count":7,"inference_success":sum(r["status"]=="success" for r in result["records"]),"inference_failed":sum(r["status"]=="failed" for r in result["records"]),
      "inference_not_attempted":sum(r["status"]=="not_attempted" for r in result["records"]),"json_valid":sum(validated_parse(r.get("output","")) is not None for r in result["records"]),
      "eos":sum(r.get("generation_stats",{}).get("ended_with_eos",False) for r in result["records"]),
      "token_limit":sum(r.get("generation_stats",{}).get("reached_token_limit",False) for r in result["records"])}
    for prefix in ("winner","finish"):
        known=[r for r in evaluated if r[prefix+"_correct"] is not None]
        answered=[r for r in known if r["predicted_point_winner" if prefix=="winner" else "predicted_finish_type"] is not None]
        correct=sum(r[prefix+"_correct"] is True for r in known)
        summary[prefix]={"correct":correct,"denominator":len(known),"accuracy":correct/len(known) if known else None,
          "answered":len(answered),"abstained":len(known)-len(answered),"coverage":len(answered)/len(known) if known else None,
          "accuracy_when_answered":correct/len(answered) if answered else None,
          "confusion_counts":dict(Counter(str(r["gold_point_winner" if prefix=="winner" else "gold_finish_type"])+" -> "+str(r["predicted_point_winner" if prefix=="winner" else "predicted_finish_type"]) for r in known))}
    tp=sum(r["type_tp"] for r in evaluated);fp=sum(r["type_fp"] for r in evaluated);fn=sum(r["type_fn"] for r in evaluated)
    pre=tp/(tp+fp) if tp+fp else 0;rec=tp/(tp+fn) if tp+fn else 0
    summary["shot_type_set"]={"tp":tp,"fp":fp,"fn":fn,"micro_precision":pre,"micro_recall":rec,"micro_f1":2*pre*rec/(pre+rec) if pre+rec else 0,
      "macro_f1":sum(r["type_f1"] for r in evaluated)/11,"note":"Vocabulary/type-set agreement with reviewed reference, not event recognition accuracy"}
    summary["reference_contradiction_clips"]=sum(any(c.startswith("structured_") for c in r["reference_contradiction_and_unverified_candidates"]) for r in evaluated)
    summary["additional_unverified_claim_clips"]=sum(any(not c.startswith("structured_") for c in r["reference_contradiction_and_unverified_candidates"]) for r in evaluated)
    with (ROOT/mode/"evaluation_objective.jsonl").open("x") as f:
        for r in evaluated:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    (ROOT/mode/"evaluation_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (ROOT/mode/"evaluation_deferred.json").write_text(json.dumps(pending,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
    return summary
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("baseline","stage1","stage2"))
    evaluate(parser.parse_args().mode)

