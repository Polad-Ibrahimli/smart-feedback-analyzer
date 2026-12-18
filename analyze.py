"""Smart Feedback Analyzer - command-line tool.

Examples:
    python analyze.py --text "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir."
    python analyze.py data/reviews.csv            (CSV with a "text" column)
    python analyze.py data/reviews.txt            (one review per line)
    python analyze.py data/reviews.csv -o results/my_run.json
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from src.analyzer import analyze_review
from src.stats import TOPICS, compute_stats

# Windows terminals sometimes can't print Azerbaijani letters (ə, ş, ç) by default
sys.stdout.reconfigure(encoding="utf-8")


def load_reviews(path: Path) -> list[str]:
    """Read reviews from a .csv (column "text") or a .txt (one per line)."""
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if "text" not in (reader.fieldnames or []):
                raise SystemExit(f'{path} must have a column named "text". Found: {reader.fieldnames}')
            return [row["text"] for row in reader if row["text"].strip()]
    return [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _safe_analyze(text: str) -> dict:
    """Analyze one review; a failure is recorded in the result, not raised."""
    try:
        return analyze_review(text)
    except Exception as e:
        return {"text": text, "error": str(e)}


def analyze_batch(reviews: list[str], workers: int = 4) -> list[dict]:
    """Analyze several reviews at the same time (API calls mostly wait on the
    network, so threads speed this up a lot). Results keep the input order."""
    results: list[dict] = [{}] * len(reviews)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_safe_analyze, text): i for i, text in enumerate(reviews)}
        for done, future in enumerate(as_completed(futures), 1):
            i = futures[future]
            results[i] = future.result()
            status = "FAILED" if "error" in results[i] else results[i]["sentiment"]
            print(f"[{done}/{len(reviews)}] {status:<9} {reviews[i][:60]}", flush=True)
    return results


def print_summary(stats: dict) -> None:
    print("\n========== SUMMARY ==========")
    print(f"Reviews analyzed: {stats['analyzed']} / {stats['total_reviews']}"
          + (f"  ({stats['failed']} failed)" if stats["failed"] else ""))
    for s, pct in stats["sentiment_percent"].items():
        count = stats["sentiment_counts"][s]
        print(f"  {s:<9} {pct:5.1f}%  ({count})  {'#' * round(pct / 2)}")
    print("Topics:")
    for t in TOPICS:
        print(f"  {t:<9} {stats['topic_counts'][t]}")
    top = stats["most_common_topic"]
    print(f"Most mentioned topic: {top['topic']} ({top['count']})")
    print(f"Average confidence:   {stats['average_confidence']}")
    print(f"Sarcastic reviews:    {stats['sarcastic_reviews']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze sentiment and topics of customer reviews.")
    parser.add_argument("file", nargs="?", help="CSV (with a 'text' column) or TXT (one review per line)")
    parser.add_argument("--text", help="Analyze a single review")
    parser.add_argument("-o", "--output", help="Where to save the JSON (default: results/<time>.json)")
    parser.add_argument("-w", "--workers", type=int, default=4, help="Reviews analyzed in parallel")
    args = parser.parse_args()

    if args.text:  # single review -> print its JSON and stop
        print(json.dumps(analyze_review(args.text), ensure_ascii=False, indent=2))
        return
    if not args.file:
        parser.error("give a file or --text")

    reviews = load_reviews(Path(args.file))
    start = time.perf_counter()
    results = analyze_batch(reviews, workers=args.workers)
    elapsed = time.perf_counter() - start
    stats = compute_stats(results)
    stats["seconds_total"] = round(elapsed, 1)
    stats["seconds_per_review"] = round(elapsed / len(reviews), 2) if reviews else 0
    print_summary(stats)
    print(f"Time: {stats['seconds_total']} s total, {stats['seconds_per_review']} s per review "
          f"({args.workers} in parallel)")

    out = Path(args.output or f"results/run_{datetime.now():%Y%m%d_%H%M%S}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": stats, "reviews": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\nFull results saved to {out}")


if __name__ == "__main__":
    main()
