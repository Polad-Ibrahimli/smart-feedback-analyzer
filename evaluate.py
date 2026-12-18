"""Measure accuracy on the hand-labeled test set (data/test_set.csv).

    python evaluate.py               # Gemini vs keyword baseline
    python evaluate.py --baseline    # baseline only (free, no API calls)

Metrics:
  - Sentiment accuracy: share of reviews where the tone is exactly right.
  - Topic exact match: share of reviews where the whole topic list is right.
  - Topic F1: partial credit per topic (precision = found topics that are right,
    recall = right topics that were found; F1 combines both).
  - Sarcasm: sentiment accuracy on the sarcastic reviews alone.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from src.baseline import analyze_review_baseline
from src.stats import SENTIMENTS

sys.stdout.reconfigure(encoding="utf-8")
PROJECT_DIR = Path(__file__).parent


def load_test_set(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["topics"] = sorted(t for t in r["topics"].split(";") if t)
        r["sarcasm"] = r["sarcasm"] == "yes"
    return rows


def score(gold: list[dict], pred: list[dict]) -> dict:
    ok = [(g, p) for g, p in zip(gold, pred) if "error" not in p]
    n = len(ok)
    sent_correct = sum(g["sentiment"] == p["sentiment"] for g, p in ok)
    topic_exact = sum(g["topics"] == sorted(p["topics"]) for g, p in ok)

    tp = sum(len(set(g["topics"]) & set(p["topics"])) for g, p in ok)
    fp = sum(len(set(p["topics"]) - set(g["topics"])) for g, p in ok)
    fn = sum(len(set(g["topics"]) - set(p["topics"])) for g, p in ok)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    sarcastic = [(g, p) for g, p in ok if g["sarcasm"]]
    # confusion[true][predicted] = count
    confusion = {t: {p: 0 for p in SENTIMENTS} for t in SENTIMENTS}
    for g, p in ok:
        confusion[g["sentiment"]][p["sentiment"]] += 1

    return {
        "evaluated": n,
        "failed": len(gold) - n,
        "sentiment_accuracy": round(sent_correct / n, 3) if n else 0,
        "sentiment_correct": f"{sent_correct}/{n}",
        "topic_exact_match": round(topic_exact / n, 3) if n else 0,
        "topic_precision": round(precision, 3),
        "topic_recall": round(recall, 3),
        "topic_f1": round(f1, 3),
        "sarcasm_correct": f"{sum(g['sentiment'] == p['sentiment'] for g, p in sarcastic)}/{len(sarcastic)}",
        "confusion_matrix": confusion,
    }


def mistakes(gold: list[dict], pred: list[dict]) -> list[dict]:
    out = []
    for g, p in zip(gold, pred):
        if "error" in p:
            out.append({"text": g["text"], "error": p["error"]})
        elif g["sentiment"] != p["sentiment"] or g["topics"] != sorted(p["topics"]):
            out.append({
                "text": g["text"],
                "expected": {"sentiment": g["sentiment"], "topics": g["topics"]},
                "got": {"sentiment": p["sentiment"], "topics": sorted(p["topics"])},
                **({"confidence": p["confidence"], "reason": p["reason"]} if "reason" in p else {}),
            })
    return out


def print_report(name: str, s: dict, errs: list[dict]) -> None:
    print(f"\n===== {name} =====")
    print(f"Sentiment accuracy : {s['sentiment_accuracy']:.0%}  ({s['sentiment_correct']})")
    print(f"Topic exact match  : {s['topic_exact_match']:.0%}")
    print(f"Topic F1           : {s['topic_f1']:.2f}  (precision {s['topic_precision']:.2f}, recall {s['topic_recall']:.2f})")
    print(f"Sarcastic reviews  : {s['sarcasm_correct']} correct")
    if s["failed"]:
        print(f"Failed (API errors): {s['failed']}")
    print("Confusion matrix (rows = true, columns = predicted):")
    print("            " + "".join(f"{p:>10}" for p in SENTIMENTS))
    for t in SENTIMENTS:
        print(f"  {t:<10}" + "".join(f"{s['confusion_matrix'][t][p]:>10}" for p in SENTIMENTS))
    print(f"Mistakes ({len(errs)}):")
    for e in errs:
        if "error" in e:
            print(f"  - {e['text']}\n      API error: {e['error'][:100]}")
        else:
            print(f"  - {e['text']}\n      expected {e['expected']}  got {e['got']}"
                  + (f"  conf={e['confidence']}" if "confidence" in e else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", action="store_true", help="Only run the free keyword baseline")
    parser.add_argument("--test-set", default=PROJECT_DIR / "data" / "test_set.csv")
    args = parser.parse_args()

    gold = load_test_set(Path(args.test_set))
    texts = [g["text"] for g in gold]
    report = {}

    base_pred = [analyze_review_baseline(t) for t in texts]
    report["baseline"] = {"scores": score(gold, base_pred), "mistakes": mistakes(gold, base_pred)}
    print_report("Keyword baseline", report["baseline"]["scores"], report["baseline"]["mistakes"])

    if not args.baseline:
        from analyze import analyze_batch  # imported here so --baseline works without an API key
        llm_pred = analyze_batch(texts)
        models_used = sorted({p["model"] for p in llm_pred if "model" in p})
        report["gemini"] = {"models_used": models_used, "scores": score(gold, llm_pred),
                            "mistakes": mistakes(gold, llm_pred), "predictions": llm_pred}
        print_report(f"Gemini ({', '.join(models_used)})", report["gemini"]["scores"], report["gemini"]["mistakes"])

    out = PROJECT_DIR / "results" / "evaluation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved to {out.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
