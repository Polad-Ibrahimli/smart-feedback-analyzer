import os
import re
import threading
import time
from typing import List, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv()  

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemini-3.6-flash"]
MAX_CHARS = 2000 

Sentiment = Literal["positive", "neutral", "negative"]
Topic = Literal["price", "service", "quality", "delivery"]


class ReviewAnalysis(BaseModel):
    sentiment: Sentiment
    topics: List[Topic] = Field(description="Topics mentioned; empty list if none")
    confidence: float = Field(ge=0, le=1, description="How sure the model is, 0-1")
    sarcasm: bool = Field(description="True if the review is sarcastic")
    language: str = Field(description="ISO code of the review language, e.g. az, en, ru")
    reason: str = Field(description="One short sentence explaining the decision, in English")


# Instructions for the model. Clear definitions = more consistent answers.
SYSTEM_PROMPT = """You analyze customer reviews of an online store.
Reviews may be in Azerbaijani, English, Russian or Turkish.

SENTIMENT (overall tone of the whole review):
- positive: the customer is mainly satisfied.
- negative: the customer is mainly unsatisfied.
- neutral: no clear opinion, OR the review is mixed with roughly equal
  positive and negative parts (e.g. "Delivery was very late, but the product is high quality").

TOPICS (choose zero or more):
- price: cost, expensive/cheap, value for money, discounts (qiymət, baha, ucuz, endirim)
- service: staff, support, communication, returns (xidmət, operator, dəstək, satıcı)
- quality: the product itself, material, durability, working or broken (keyfiyyət, material, xarab)
- delivery: shipping, speed, courier, packaging, late/fast arrival (çatdırılma, kuryer, gecikdi, qablaşdırma)

SARCASM: positive words used to express a complaint, e.g.
"Əla, sifarişim cəmi 3 həftəyə gəldi" ("Great, my order arrived in ONLY 3 weeks").
Judge by the real meaning, not the surface words: that example is NEGATIVE about delivery, sarcasm=true.

CONFIDENCE: lower it (below 0.7) when the text is short, ambiguous, or sarcastic."""


_client = None
_client_lock = threading.Lock()  # batch mode calls this from several threads


def get_client() -> genai.Client:
    """Create the Gemini client once (it reads GEMINI_API_KEY from the environment)."""
    global _client
    with _client_lock:
        return _get_or_create_client()


def _get_or_create_client() -> genai.Client:
    global _client
    if _client is None:
        if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")
        # 60 s limit per request and one retry inside the SDK; our own loop
        # in analyze_review() handles the rest, so the app never hangs forever.
        _client = genai.Client(
            http_options=types.HttpOptions(
                timeout=60_000,
                retry_options=types.HttpRetryOptions(attempts=2),
            )
        )
    return _client


def preprocess(text: str) -> str:
    """Clean the text: trim and collapse repeated spaces/newlines."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text:
        raise ValueError("Review text is empty.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Review is too long ({len(text)} chars, max {MAX_CHARS}).")
    return text


def analyze_review(text: str) -> dict:
    """Analyze one review and return a JSON-ready dict."""
    clean = preprocess(text)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=ReviewAnalysis,
    )
    last_error = None
    for attempt in range(3):
        for model in [MODEL, *FALLBACK_MODELS]:
            try:
                response = get_client().models.generate_content(
                    model=model, contents=f"Review:\n{clean}", config=config
                )
                result = ReviewAnalysis.model_validate_json(response.text)
                return {"text": clean, **result.model_dump(), "model": model}
            except errors.ClientError as e:
                if e.code != 429:  
                    raise
                last_error = e
            except (errors.ServerError, ValueError) as e:  
                last_error = e
        time.sleep(2 ** attempt * 3)  
    raise RuntimeError(f"Gemini is unavailable right now, try again later. ({last_error})")


if __name__ == "__main__":
    import json

    for review in [
        "Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir.",
        "Əla, sifarişim cəmi 3 həftəyə gəldi",
        "Qiymət çox ucuzdur, operator da çox nəzakətli idi!",
    ]:
        print(json.dumps(analyze_review(review), ensure_ascii=False, indent=2))
