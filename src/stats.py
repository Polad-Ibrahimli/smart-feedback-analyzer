"""Overall statistics for a list of analyzed reviews."""

from collections import Counter

SENTIMENTS = ["positive", "neutral", "negative"]
TOPICS = ["price", "service", "quality", "delivery"]


def compute_stats(results: list[dict]) -> dict:
    """Turn per-review results into the summary numbers shown to the user.

    Reviews that failed (have an "error" key) are counted but left out of
    the percentages, so one API error does not distort the picture.
    """
    ok = [r for r in results if "error" not in r]
    n = len(ok)

    sentiment_counts = Counter(r["sentiment"] for r in ok)
    topic_counts = Counter(t for r in ok for t in r["topics"])
    top_topic = topic_counts.most_common(1)[0] if topic_counts else (None, 0)

    return {
        "total_reviews": len(results),
        "analyzed": n,
        "failed": len(results) - n,
        "sentiment_counts": {s: sentiment_counts.get(s, 0) for s in SENTIMENTS},
        "sentiment_percent": {
            s: round(100 * sentiment_counts.get(s, 0) / n, 1) if n else 0.0 for s in SENTIMENTS
        },
        "topic_counts": {t: topic_counts.get(t, 0) for t in TOPICS},
        "most_common_topic": {"topic": top_topic[0], "count": top_topic[1]},
        "average_confidence": round(sum(r["confidence"] for r in ok) / n, 2) if n else None,
        "sarcastic_reviews": sum(1 for r in ok if r.get("sarcasm")),
    }
