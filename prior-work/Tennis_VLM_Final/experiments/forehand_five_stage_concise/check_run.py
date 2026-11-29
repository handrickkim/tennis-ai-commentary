"""Check the concise run using the existing five-stage format and contact checks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from experiments.forehand_five_stage.check_format import HEADINGS, inspect, normalize

PROJECT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generations", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.generations.read_text(encoding="utf-8"))
    instructions = raw["pairs"][0]["media"]["prompt"]
    expected = HEADINGS.findall(instructions)
    if len(expected) != 5:
        raise ValueError("Expected five headings in the recorded prompt")
    copy_lines = {normalize(line) for line in HEADINGS.sub("", instructions).splitlines() if line.strip()}
    labels = json.loads((PROJECT / "data/forehand_labels_20.json").read_text(encoding="utf-8"))
    impact = {row["video"]: row["impact_visibility"] for row in labels["labels"]}
    metrics = []
    for pair in raw["pairs"]:
        for variant in ("base", "lora"):
            result = inspect(pair[variant], expected, impact[pair["video"]])
            sections = result["sections"]
            ordered = result["all_headings_in_order_once"]
            result["all_stages_complete"] = ordered and all(
                s["complete_sentence_count"] > 0 and s["ends_with_sentence_punctuation"] for s in sections
            )
            result["exactly_two_sentences_per_stage"] = result["all_stages_complete"] and all(
                s["complete_sentence_count"] == 2 for s in sections
            )
            body = HEADINGS.sub("", pair[variant])
            result["copied_instruction_lines"] = [
                normalize(line) for line in body.splitlines() if normalize(line) in copy_lines
            ]
            result["only_unqualified_unknown_lines"] = bool(body.strip()) and all(
                re.fullmatch(r"확인\s*불가[.!]?", line.strip())
                for line in body.splitlines() if line.strip()
            )
            result["repeated_nonempty_body_lines"] = {
                line: count for line, count in Counter(
                    normalize(line) for line in body.splitlines() if line.strip()
                ).items() if count > 1
            }
            metrics.append({"video": pair["video"], "model": variant,
                            "generation": pair["generation_stats"][variant], **result})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
