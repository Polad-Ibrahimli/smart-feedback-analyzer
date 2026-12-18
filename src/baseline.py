"""Keyword baseline - the simplest possible approach, used only for comparison.

It counts positive and negative words and looks for topic words.
No AI, no API. If Gemini can't clearly beat this, Gemini isn't worth its cost.
"""

import re

# Word stems: Azerbaijani adds suffixes (keyfiyyət -> keyfiyyətlidir),
# so we match the beginning of each word.
POSITIVE = [
    "əla", "yaxşı", "super", "möhtəşəm", "razı", "təşəkkür", "sağ ol", "tövsiyə", "sərfəli",
    "keyfiyyətli", "sürətli", "nəzakətli", "səliqəli", "ucuz", "dəyər",
    "great", "good", "excellent", "perfect", "recommend", "fast", "love", "thank",
    "хорош", "отличн", "быстр",
]
NEGATIVE = [
    "pis", "zəif", "bahadır", "baha", "gecikdi", "gecik", "xarab", "cırıl", "kobud", "əzil",
    "cavab vermir", "cavab vermədi", "almaram", "geri istəyirəm", "səhv",
    "bad", "slow", "broke", "never", "late", "expensive", "without", "worst",
    "плох", "дорог", "медлен",
]
NEGATIONS = ["deyil", "not ", "не "]  # "pis deyil" = "not bad"

TOPIC_WORDS = {
    "price": ["qiymət", "baha", "ucuz", "endirim", "pul", "sərfəli", "price", "cheap", "expensive", "цен", "дорог"],
    "service": ["xidmət", "operator", "satıcı", "dəstək", "zəng", "support", "service", "seller", "сервис", "продав"],
    "quality": ["keyfiyyət", "məhsul", "material", "xarab", "cırıl", "batareya", "işləyir", "quality",
                "broke", "zipper", "item", "качеств", "ткан"],
    "delivery": ["çatdırılma", "kuryer", "gəldi", "gecik", "qablaşdırma", "bağlama", "sifarişim",
                 "shipping", "delivery", "arrived", "доставк"],
}


def _count(text: str, stems: list[str]) -> int:
    return sum(len(re.findall(r"(?<!\w)" + re.escape(s), text)) for s in stems)


def analyze_review_baseline(text: str) -> dict:
    t = text.lower()
    score = _count(t, POSITIVE) - _count(t, NEGATIVE)
    # crude negation: "pis deyil" / "not bad" flips the meaning of the nearby word
    for neg in NEGATIONS:
        if neg in t:
            score = -score if score != 0 else score
    sentiment = "positive" if score > 0 else "negative" if score < 0 else "neutral"
    topics = [topic for topic, words in TOPIC_WORDS.items() if _count(t, words) > 0]
    return {"text": text, "sentiment": sentiment, "topics": topics}
