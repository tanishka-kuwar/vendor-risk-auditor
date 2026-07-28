"""
News risk service.

Uses GNews's free tier to search headlines by country. We use a transparent
KEYWORD-BASED severity heuristic rather than a trained classifier, because no
labeled dataset exists mapping headlines to real vendor disruptions --
training a classifier here would mean inventing labels, which we deliberately
avoided (same lesson learned earlier with the risk model itself).
"""

import os
import httpx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NEWS_API_KEY")
BASE_URL = "https://gnews.io/api/v4/search"

# Keyword severity weights -- transparent, inspectable, easy to extend
RISK_KEYWORDS = {
    "strike": 0.7, "protest": 0.6, "unrest": 0.7, "war": 0.9, "conflict": 0.6,
    "flood": 0.7, "earthquake": 0.9, "typhoon": 0.8, "hurricane": 0.8,
    "port closure": 0.8, "port closed": 0.8, "shutdown": 0.6, "lockdown": 0.6,
    "sanctions": 0.7, "tariff": 0.5, "shortage": 0.5, "delay": 0.4,
    "factory fire": 0.8, "explosion": 0.8, "recall": 0.5,
}


def _severity_from_headlines(headlines: list[str]) -> float:
    if not headlines:
        return 0.0

    max_severity = 0.0
    for headline in headlines:
        lower = headline.lower()
        for keyword, weight in RISK_KEYWORDS.items():
            if keyword in lower:
                max_severity = max(max_severity, weight)
    return max_severity


async def fetch_news_severity(client: httpx.AsyncClient, country: str) -> dict:
    """
    Returns {"severity_score": float 0-1, "summary": str}.
    Degrades gracefully on API failure, same principle as the weather service.
    """
    if not API_KEY or API_KEY == "your_newsapi_or_gnews_key_here":
        return {"severity_score": 0.0, "summary": "News API key not configured"}

    try:
        response = await client.get(
            BASE_URL,
            params={
                "q": f"{country} supply chain OR strike OR protest OR disruption",
                "lang": "en",
                "max": 5,
                "apikey": API_KEY,
            },
            timeout=10.0,
        )
        response.raise_for_status()
        data = response.json()

        articles = data.get("articles", [])
        headlines = [a["title"] for a in articles if "title" in a]

        severity = _severity_from_headlines(headlines)
        summary = headlines[0] if headlines else f"No relevant recent news for {country}"

        return {"severity_score": round(severity, 2), "summary": summary}

    except (httpx.HTTPError, KeyError, ValueError) as e:
        return {"severity_score": 0.0, "summary": f"News fetch failed: {e}"}