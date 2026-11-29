import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "results"
CRITERIA = {
    "preparation": "준비",
    "forward_swing": "전진 스윙",
    "impact_uncertainty": "임팩트 불확실성",
    "follow_through": "팔로스루",
    "grounding": "영상 근거",
    "clarity": "명료성 및 반복",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_codex_scores(folder):
    ratings = read(folder / "test_ratings.json")
    inputs = {
        "blind_review_sha256": folder / "test_blind_review.json",
        "blind_key_sha256": folder / "test_blind_key.json",
    }
    for field, path in inputs.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if ratings.get(field) != actual:
            raise ValueError(f"Ratings are not bound to this file: {path.name}. Review the responses before scoring.")
    questions = {row["id"]: row for row in read(inputs["blind_review_sha256"])}
    key = {row["id"]: row["model"] for row in read(inputs["blind_key_sha256"])}
    records = ratings["ratings"]
    if len(records) != 6 or len({row["id"] for row in records}) != 6:
        raise ValueError("Expected six distinct ratings")
    if set(questions) != set(key) or set(questions) != {row["id"] for row in records}:
        raise ValueError("Ratings and generated comparison IDs do not match")
    if sorted(key.values()) != ["base", "base", "base", "lora", "lora", "lora"]:
        raise ValueError("Expected three base responses and three LoRA responses")
    rows = []
    for record in records:
        id_ = record["id"]
        if set(record["criteria"]) != set(CRITERIA):
            raise ValueError(f"Missing or unknown criterion: {id_}")
        scores = {}
        for criterion, rating in record["criteria"].items():
            score, reason = rating
            if type(score) is not int or score not in (0, 1, 2) or not reason.strip():
                raise ValueError(f"Expected a score and evidence for {id_}/{criterion}")
            scores[criterion] = score
        rows.append({
            "video": questions[id_]["video"], "id": id_, "model": key[id_], **scores,
            "total": sum(scores.values()),
        })
    rows.sort(key=lambda row: (row["video"], row["model"]))
    return ratings["method"], rows


def read_independent(worksheet, reference, expected_ids):
    """Accept changes to the score and evidence cells of the issued worksheet."""
    text = worksheet.read_text(encoding="utf-8-sig")
    names = {name: key for key, name in CRITERIA.items()}
    cell = re.compile(r"^\| (" + "|".join(map(re.escape, names)) + r") \|\s*(.*?)\s*\|\s*(.*?)\s*\|$")
    original_lines, entries = [], {}
    response_id = None
    for line in text.splitlines():
        if line.startswith("## 응답 "):
            response_id = line.removeprefix("## 응답 ")
        match = cell.fullmatch(line) if response_id is not None else None
        if match is None:
            original_lines.append(line)
            continue
        label, score, evidence = match.groups()
        field = response_id, names[label]
        if field in entries:
            raise ValueError(f"Duplicate score for {response_id}/{label}")
        if score not in {"0", "1", "2", "NA"} or not evidence:
            raise ValueError(f"Enter 0, 1, 2 or NA and an evidence note for {response_id}/{label}")
        entries[field] = (None if score == "NA" else int(score), evidence)
        original_lines.append(f"| {label} |  |  |")

    normalized = "\n".join(original_lines) + "\n"
    if hashlib.sha256(normalized.encode("utf-8")).hexdigest() != reference["worksheet_sha256"]:
        raise ValueError("Worksheet content differs from the issued version outside the score/evidence cells")
    if set(entries) != {(response_id, field) for response_id in expected_ids for field in CRITERIA}:
        raise ValueError("Worksheet response IDs and required criteria do not match the private reference")
    return entries


def compare_independent(folder, worksheet, output, codex_rows):
    reference = read(folder / "test_independent_private.json")
    mapping = {row["id"]: row["codex_id"] for row in reference["key"]}
    codex_by_id = {row["id"]: row for row in codex_rows}
    for field, name in (("blind_review_sha256", "test_blind_review.json"),
                        ("blind_key_sha256", "test_blind_key.json")):
        if reference[field] != hashlib.sha256((folder / name).read_bytes()).hexdigest():
            raise ValueError(f"Private reference is bound to a different historical file: {name}")
    if len(reference["key"]) != len(codex_rows) or len(mapping) != len(codex_rows) or sorted(mapping.values()) != sorted(codex_by_id):
        raise ValueError("Private reference does not map one-to-one to the historical responses")
    independent = read_independent(worksheet, reference, mapping)
    details = []
    for response_id, codex_id in mapping.items():
        codex = codex_by_id[codex_id]
        for field in CRITERIA:
            human, evidence = independent[response_id, field]
            details.append({
                "row_type": "response", "id": response_id, "video": codex["video"],
                "model": codex["model"], "criterion": field, "codex_score": codex[field],
                "independent_score": human, "difference": None if human is None else human - codex[field],
                "paired_count": int(human is not None), "independent_evidence": evidence,
            })

    summary = []
    for model in ("base", "lora"):
        for field in CRITERIA:
            paired = [row for row in details if row["model"] == model and row["criterion"] == field
                      and row["independent_score"] is not None]
            averages = {col: round(mean(row[col] for row in paired), 4) if paired else None
                        for col in ("codex_score", "independent_score", "difference")}
            summary.append({"row_type": "mean", "model": model, "criterion": field,
                            **averages, "paired_count": len(paired)})
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details + summary)
    print(output)


def main():
    parser = argparse.ArgumentParser(description="Summarize historical ratings or compare a completed independent worksheet")
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--independent", type=Path, help="Completed copy of test_blind_worksheet.md")
    parser.add_argument("--output", type=Path, help="New CSV path for the independent comparison")
    args = parser.parse_args()
    if (args.independent is None) != (args.output is None):
        parser.error("--independent and --output must be supplied together")
    folder = args.results
    method, rows = load_codex_scores(folder)
    if args.independent is not None:
        compare_independent(folder, args.independent, args.output, rows)
        return

    with (folder / "test_scores.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    names = {"base": "원본", "lora": "LoRA"}
    md = [
        "# 테스트 평가 결과", "",
        method, "",
        "| 항목 | 원본 | LoRA |", "| --- | ---: | ---: |",
    ]
    for col, label in [*CRITERIA.items(), ("total", "클립당 총점")]:
        average = {variant: mean(r[col] for r in rows if r["model"] == variant) for variant in names}
        md.append(f'| {label} | {average["base"]:.2f} | {average["lora"]:.2f} |')
    cols = list(CRITERIA)
    md += [
        "", "| 영상 | 모델 | " + " | ".join(CRITERIA.values()) + " | 총점 |",
        "| --- | --- |" + " ---: |" * 7,
    ]
    for row in rows:
        metrics = " | ".join(str(row[c]) for c in [*cols, "total"])
        md.append(f'| `{row["video"]}` | {names[row["model"]]} | {metrics} |')
    md += ["", "점수별 근거는 [클립별 평가 기록](test_ratings.json)에 있다.",
           "평가의 범위와 한계는 [평가 기준](rubric.md)과 [재현 안내](../README.md)에 정리했다."]
    (folder / "test_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(folder / "test_comparison.md")


if __name__ == "__main__":
    main()
