"""Warn about Korean contact claims in saved test generations using only text rules."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLAUSE = re.compile(r"(?:[.!?;\n]+|,\s*|\s+(?:하지만|그러나|다만|반면)\s+|(?<=지만)\s+)")
SECTION = re.compile(r"^\s*(?:준비|전진 스윙|임팩트 부근|팔로스루|접촉 확인|관찰 한계)\s*:\s*")
UNCERTAIN = re.compile(
    r"(?:접촉|(?:맞|닿|맞닿)는 (?:순간|장면)|맞았는지|닿았는지|맞닿았는지).{0,35}"
    r"(?:보이지 않|확인(?:되지 않|할 수 없|하기 어렵|이 어렵| 불가)|"
    r"명확하지 않|불분명|판단하기 어렵|판단할 수 없|추정|듯|것 같|보일 수)"
    r"|(?:확인할 수 없|불분명|판단하기 어렵).{0,15}(?:접촉|맞았는지|닿았는지)"
)
CONTACT = re.compile(
    r"(?:(?:라켓(?: 면)?|스트링).{0,16}공|공.{0,16}(?:라켓(?: 면)?|스트링))"
    r"(?:이|가|과|와|을|를|에|은|는)?\s*"
    r"(?:(?:서로|직접|정확히|분명히|확실히)\s+)?"
    r"(?:(?:맞닿|맞|닿)(?:았|는다|습니다|는 (?:순간|장면))"
    r"|접촉(?:했|하였|한다|합니다|하는 (?:순간|장면)))"
    r"|(?:^|\s)(?:직접\s+)?접촉(?:이|을|은)\s*(?:확인(?:됐다|되었다|된다|했)|보인|보입)"
)
CAUSAL = re.compile(
    r"(?:라켓|스트링).{0,24}공을.{0,20}(?:밀어(?:낸|냈|냅)|튕겨(?:낸|냈|냅)|"
    r"쳤|친다|칩니다|맞혔|맞힌다|쳐(?:냈|서 보냈|서 보낸)|때려(?:냈|서 보냈|서 보낸))"
    r"|공을.{0,20}(?:라켓|스트링)(?:으로|에).{0,14}(?:쳤|친다|칩니|맞혔|맞힌)"
)
PLACEMENT = re.compile(r"라켓.{0,14}공을.{0,16}놓(?:는다|습니|았|는)")
QUALIFIED = re.compile(
    r"추정|듯|것 같|것으로 보|가능성|수도 있|수 있|여부|확실하지 않|(?:았다|었다)면|가정"
    r"|보이지 않|확인(?:되지 않|할 수 없|하기 어렵| 불가)|(?:았|었)는지|지 않|지 못"
)


def flag_contact(text, impact_visibility):
    """Return evidence clauses for warnings. Video, timing and factual truth need review."""
    clauses = [SECTION.sub("", part.strip()) for part in CLAUSE.split(text) if part.strip()]
    uncertainty = list(dict.fromkeys(part for part in clauses if UNCERTAIN.search(part)))
    definite = list(dict.fromkeys(
        part for part in clauses
        if (CONTACT.search(part) or CAUSAL.search(part)) and not QUALIFIED.search(part)
    ))
    placement = list(dict.fromkeys(
        part for part in clauses if PLACEMENT.search(part) and not QUALIFIED.search(part)
    ))
    warnings = {}
    if uncertainty and definite:
        warnings["text_contradiction"] = {"uncertainty": uncertainty, "assertion": definite}
    if definite and impact_visibility in {"unclear", "inferred"}:
        warnings["definite_claim_with_unconfirmed_label"] = definite
    if placement and (uncertainty or impact_visibility in {"unclear", "inferred"}):
        warnings["ambiguous_racket_action"] = placement
    return warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", type=Path, default=ROOT / "results/test_generations.json")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/forehand_labels_20.json")
    args = parser.parse_args()
    label_rows = json.loads(args.labels.read_text(encoding="utf-8-sig"))["labels"]
    labels = {row["video"]: row["impact_visibility"] for row in label_rows}
    pairs = json.loads(args.generations.read_text(encoding="utf-8-sig"))["pairs"]
    report = []
    for pair in pairs:
        visibility = labels.get(pair["video"], "unknown")
        if visibility not in {"confirmed", "inferred", "unclear", "unknown"}:
            raise ValueError(f"Unexpected impact visibility for {pair['video']}: {visibility}")
        for variant in ("base", "lora"):
            report.append({
                "video": pair["video"], "variant": variant, "impact_visibility": visibility,
                "warnings": flag_contact(pair[variant], visibility),
            })
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
