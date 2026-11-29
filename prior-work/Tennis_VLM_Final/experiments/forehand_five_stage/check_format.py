"""Check format and terminology in saved responses, without scoring video accuracy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from check_contact import flag_contact

RUN = Path(__file__).resolve().parent
HEADINGS = re.compile(
    r"(?m)^[ \t]*\*{0,2}[1-5]\.[ \t]*[^\n]+$"
)
STANCE_TYPES = r"(?:세미\s*오픈|오픈|뉴트럴|클로즈드)\s*스탠스|(?:semi[- ]?open|open|neutral|closed)\s+stance"
TERMS = {
    "stance": r"스탠스|(?:semi[- ]?open|open|neutral|closed)\s+stance",
    "stance_type": STANCE_TYPES,
    "knee": r"무릎|knee",
    "footwork": r"스텝|발(?:끝|뒤꿈치|을|은|이|의|에|\s*간격)|앞꿈치|뒤꿈치|[양두]\s*발|[왼오른]발|접지|지지\s*발|footwork",
    "weight_transfer": r"체중(?:이|을|의)?(?:\s*\S+){0,5}\s*이동|무게\s*중심|신체\s*중심|weight\s+transfer",
    "hip_rotation": r"골반|고관절|hip\s+rotation",
    "torso_rotation": r"(?:몸통|상체|몸을).{0,16}(?:회전|돌|턴)|(?:회전|돌).{0,12}(?:몸통|상체)",
    "racket_drop": r"라켓\s*드랍|racket\s+drop",
}


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def inspect(text, expected, impact):
    # Search bodies only so copied headings cannot count as technical commentary.
    heading_lines = [m.group().strip().strip("*").strip() for m in HEADINGS.finditer(text)]
    body = HEADINGS.sub("", text)
    # Split at sentence endings/lines. Ignore sentence fragments for exact repetition.
    sentences = [normalize(m.group()) for m in re.finditer(r"[^.!?\n]+[.!?]+", body)]
    repeats = {s: n for s, n in Counter(sentences).items() if n > 1}
    matches = list(HEADINGS.finditer(text))
    sections = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[match.end():end].strip()
        complete_sentences = len(re.findall(r"[^.!?\n]+[.!?]+", content))
        sections.append({"heading": heading_lines[i], "complete_sentence_count": complete_sentences,
                         "nonempty": bool(content), "ends_with_sentence_punctuation": content.endswith((".", "!", "?"))})
    found = dict.fromkeys(heading for heading in heading_lines if heading in expected)
    return {
        "expected_headings_present": len(found),
        "all_headings_in_order_once": heading_lines == expected,
        "one_to_three_complete_sentences_per_stage": heading_lines == expected and
        all(1 <= s["complete_sentence_count"] <= 3 and s["ends_with_sentence_punctuation"] for s in sections),
        "sections": sections,
        "body_terms": {k: bool(re.search(pattern, body, re.I)) for k, pattern in TERMS.items()},
        "exact_duplicate_sentences": repeats,
        "extra_duplicate_count": sum(n - 1 for n in repeats.values()),
        "ends_with_sentence_punctuation": text.rstrip().endswith((".", "!", "?")),
        "contact_warnings": flag_contact(body, impact),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=Path, default=RUN / "test_generations.json")
    parser.add_argument("--labels", type=Path, default=RUN.parents[1] / "data/forehand_labels_20.json")
    parser.add_argument("--prompt", type=Path, default=RUN / "prompt.txt")
    args = parser.parse_args()
    expected = HEADINGS.findall(args.prompt.read_text(encoding="utf-8-sig"))
    if len(expected) != 5:
        raise ValueError("Expected exactly five prompt headings")
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))["labels"]
    impact = {r["video"]: r["impact_visibility"] for r in labels}
    pairs = json.loads(args.generations.read_text(encoding="utf-8-sig"))["pairs"]
    print(json.dumps([
        {"video": pair["video"], "model": model,
         **inspect(pair[model], expected, impact[pair["video"]])}
        for pair in pairs for model in ("base", "lora")
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
