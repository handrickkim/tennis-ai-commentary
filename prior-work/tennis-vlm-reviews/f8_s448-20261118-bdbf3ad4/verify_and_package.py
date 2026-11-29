_WS = __import__('os').environ.get('TENNIS_WORKSPACE', '/path/to/workspace')  # public copy: was a server absolute path
from pathlib import Path
from collections import Counter
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,json,xml.etree.ElementTree as ET
root=Path((_WS + "/tennis-vlm-reviews/f8_s448-20261118-bdbf3ad4"))
def h(path):return hashlib.sha256(path.read_bytes()).hexdigest()
manifest=json.loads((root/"packet_manifest.json").read_text())
claims=json.loads((root/"claims.json").read_text())["claims"]
stages=json.loads((root/"stages.json").read_text())
responses={r["video_id"]:r for r in json.loads((root/"model_responses/source_output.json").read_text())["responses"]}
assert len(claims)==88 and len({r["claim_id"] for r in claims})==88
assert len(stages)==15
assert all(c["review_status"]=="미검수" and c["verdict"] is None and not c["corrected_claim"] and not c["reviewer"] for c in claims)
for c in claims:
    answer=responses[c["video_id"]]["response"]
    assert answer[c["source_span_start"]:c["source_span_end"]]==c["source_sentence"]
    assert hashlib.sha256(answer.encode()).hexdigest()==c["source_response_sha256"]
for r in responses.values():
    assert (root/"model_responses"/(r["video_id"]+".txt")).read_text()==r["response"]
for asset in manifest["assets"]:
    assert h(root/asset["relative_path"])==asset["sha256"]==h(Path(asset["source"]))
draft=json.loads((root/"five_stage_label_template.json").read_text())
assert draft["is_training_ready"] is False
assert all(v["review_status"]=="미검수" and all(p["review_status"]=="미검수" and not p["approved_commentary"] for p in v["phases"].values()) for v in draft["labels"])
ns={"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main","r":"http://schemas.openxmlformats.org/package/2006/relationships"}
xlsx=root/"검수표.xlsx";link_count=0;formula_states=0;validation_sheets=0
with ZipFile(xlsx) as z:
    assert z.testzip() is None
    assert len(ET.fromstring(z.read("xl/workbook.xml")).findall("s:sheets/s:sheet",ns))==7
    for path in z.namelist():
        if path.endswith((".xml",".rels")):ET.fromstring(z.read(path))
        if path.startswith("xl/worksheets/_rels/"):
            for rel in ET.fromstring(z.read(path)):
                assert rel.attrib["TargetMode"]=="External"
                target=rel.attrib["Target"]
                assert not Path(target).is_absolute() and ".." not in Path(target).parts
                assert (root/target).is_file(),target
                link_count+=1
    for number,expected in ((3,33),(4,29),(5,26)):
        sheet=ET.fromstring(z.read(f"xl/worksheets/sheet{number}.xml"))
        rows=sheet.findall("s:sheetData/s:row",ns)
        assert len(rows)==expected+1
        assert all(len(row)==20 for row in rows)
        for row in rows[1:]:
            cells={c.attrib["r"]:c for c in row}
            rownum=row.attrib["r"]
            verdict=cells["J"+rownum]
            assert verdict.find("s:is/s:t",ns).text in (None,"")
            status=cells["T"+rownum]
            assert status.find("s:v",ns).text=="미검수" and status.find("s:f",ns) is not None
            formula_states+=1
        dvs=sheet.findall("s:dataValidations/s:dataValidation",ns)
        actual=next(d for d in dvs if d.attrib["sqref"].startswith("J2:"))
        assert actual.find("s:formula1",ns).text=='"정확,부분 정확,부정확,확인 불가"'
        validation_sheets+=1
    label_sheet=ET.fromstring(z.read("xl/worksheets/sheet7.xml"))
    for row in label_sheet.findall("s:sheetData/s:row",ns)[1:]:
        cells={c.attrib["r"]:c for c in row};n=row.attrib["r"]
        assert cells["F"+n].find("s:is/s:t",ns).text in (None,"")
        assert cells["L"+n].find("s:is/s:t",ns).text=="미검수"
before=json.loads((root/"protected-before.json").read_text())
after={}
for protected in (Path((_WS + "/LLM/Tennis_VLM_Final")),Path((_WS + "/tennis-vlm-experiments"))):
    for p in sorted(protected.rglob("*")):
        if p.is_file():
            s=p.stat();after[str(p)]={"size":s.st_size,"mtime_ns":s.st_mtime_ns,"sha256":h(p)}
diff=[k for k in sorted(set(before)|set(after)) if before.get(k)!=after.get(k)]
assert not diff,diff
report={"success":True,"claims":88,"claims_by_video":dict(Counter(c["video_id"] for c in claims)),"stages":15,
 "all_claim_statuses_unreviewed":True,"all_verdicts_blank":True,"approved_labels_prefilled":False,
 "source_sentence_spans_verified":88,"copied_assets_hash_verified":len(manifest["assets"]),
 "xlsx_xml_structure_valid":True,"xlsx_claim_dropdown_sheets":validation_sheets,"xlsx_cached_unreviewed_states":formula_states,
 "xlsx_relative_media_links_verified":link_count,"human_motion_accuracy_judged":False,
 "protected_files_unchanged":len(before),"protected_differences":diff,
 "office_gui_tested":False,"model_downloads":0,"model_inferences":0,"lora_training_runs":0}
with (root/"verification.json").open("x") as f:json.dump(report,f,ensure_ascii=False,indent=2)
deliverables=[root/name for name in ("README.md","검수표.xlsx","claims_review.csv","five_stage_labels_review.csv","claims.json","stages.json","frames.json","five_stage_label_template.json","packet_manifest.json","verification.json")]
for directory in ("media","videos","model_responses"):
    deliverables+=sorted(p for p in (root/directory).rglob("*") if p.is_file())
archive=root/"review_bundle.zip"
with ZipFile(archive,"x",compression=ZIP_DEFLATED) as z:
    for p in deliverables:z.write(p,arcname="tennis-vlm-review/"+str(p.relative_to(root)))
with ZipFile(archive) as z:
    assert z.testzip() is None
    for p in deliverables:assert hashlib.sha256(z.read("tennis-vlm-review/"+str(p.relative_to(root)))).hexdigest()==h(p)
summary={"review_dir":str(root),"workbook":str(xlsx),"zip":str(archive),"zip_bytes":archive.stat().st_size,"zip_files":len(deliverables),**report}
with (root/"summary.json").open("x") as f:json.dump(summary,f,ensure_ascii=False,indent=2)
print(json.dumps(summary,ensure_ascii=False))

