"""
Fetches live weather + news signals and layers them on top of each vendor's
existing baseline health score (from the trained XGBoost model).

DESIGN: the ML model gives a baseline score from real historical behavior.
Live external signals apply a transparent, rule-based ADJUSTMENT on top --
they are NOT fed into the trained model, because we have no historical
weather/news data paired with past outcomes to train on legitimately.

Rate-limit design:
- Weather (OpenWeatherMap): batched with a small delay, generous free limit
- News (GNews): fetched ONCE PER COUNTRY, not per vendor -- GNews's free tier
  only allows 100 requests/day, nowhere near enough for 490 vendor calls, but
  there are only a few dozen countries, easily within budget.

Run with:
    python -m app.ml.fetch_external_signals
"""

import asyncio
import json
from datetime import datetime

import httpx

from app.models.database import SessionLocal
from app.models.vendor import Vendor, ExternalSignal, RiskScore
from app.services.weather import fetch_weather_severity
from app.services.news import fetch_news_severity

WEATHER_BATCH_SIZE = 40      # stay comfortably under OpenWeatherMap's 60/min free limit
WEATHER_BATCH_DELAY_SEC = 65  # pause between batches to respect the per-minute limit

# How much a live signal can shift the baseline score (in points, out of 100)
WEATHER_MAX_ADJUSTMENT = 15
NEWS_MAX_ADJUSTMENT = 20


def get_latest_health_score(db, vendor_id: int) -> float:
    latest = (
        db.query(RiskScore)
        .filter(RiskScore.vendor_id == vendor_id)
        .order_by(RiskScore.computed_at.desc())
        .first()
    )
    return latest.health_score if latest else 50.0  # neutral default if no baseline exists


async def fetch_all_weather(vendors: list[Vendor]) -> dict[int, dict]:
    results = {}
    async with httpx.AsyncClient() as client:
        for i in range(0, len(vendors), WEATHER_BATCH_SIZE):
            batch = vendors[i:i + WEATHER_BATCH_SIZE]
            print(f"Fetching weather for vendors {i+1}-{i+len(batch)} of {len(vendors)}...")

            tasks = [fetch_weather_severity(client, v.lat, v.lon) for v in batch]
            batch_results = await asyncio.gather(*tasks)

            for vendor, result in zip(batch, batch_results):
                results[vendor.id] = result

            if i + WEATHER_BATCH_SIZE < len(vendors):
                print(f"Pausing {WEATHER_BATCH_DELAY_SEC}s to respect rate limits...")
                await asyncio.sleep(WEATHER_BATCH_DELAY_SEC)

    return results


async def fetch_all_news(countries: list[str]) -> dict[str, dict]:
    results = {}
    async with httpx.AsyncClient() as client:
        print(f"Fetching news for {len(countries)} unique countries (throttled)...")
        for i, country in enumerate(countries):
            result = await fetch_news_severity(client, country)
            results[country] = result
            print(f"  [{i+1}/{len(countries)}] {country}: severity={result['severity_score']}")
            await asyncio.sleep(1.5)  # space out requests -- free tier rejects bursts
    return results


async def main():
    db = SessionLocal()
    try:
        vendors = db.query(Vendor).all()
        print(f"Processing {len(vendors)} vendors")

        weather_results = await fetch_all_weather(vendors)

        unique_countries = list({v.country for v in vendors})
        news_results = await fetch_all_news(unique_countries)

        adjusted_count = 0
        for vendor in vendors:
            weather = weather_results.get(vendor.id, {"severity_score": 0.0, "summary": "N/A"})
            news = news_results.get(vendor.country, {"severity_score": 0.0, "summary": "N/A"})

            db.add(ExternalSignal(
                vendor_id=vendor.id, fetched_at=datetime.utcnow(),
                signal_type="weather", severity_score=weather["severity_score"],
                raw_summary=weather["summary"],
            ))
            db.add(ExternalSignal(
                vendor_id=vendor.id, fetched_at=datetime.utcnow(),
                signal_type="news", severity_score=news["severity_score"],
                raw_summary=news["summary"],
            ))

            baseline_score = get_latest_health_score(db, vendor.id)
            weather_penalty = weather["severity_score"] * WEATHER_MAX_ADJUSTMENT
            news_penalty = news["severity_score"] * NEWS_MAX_ADJUSTMENT
            adjusted_score = max(0.0, min(100.0, baseline_score - weather_penalty - news_penalty))

            if adjusted_score >= 70:
                risk_level = "low"
            elif adjusted_score >= 40:
                risk_level = "medium"
            else:
                risk_level = "high"

            top_factors = {
                "baseline_model_score": round(baseline_score, 1),
                "weather_signal": weather["summary"],
                "news_signal": news["summary"],
            }

            db.add(RiskScore(
                vendor_id=vendor.id,
                computed_at=datetime.utcnow(),
                health_score=round(adjusted_score, 1),
                risk_level=risk_level,
                top_factors=json.dumps(top_factors),
            ))
            adjusted_count += 1

        db.commit()
        print(f"\nSaved live-adjusted scores for {adjusted_count} vendors")

    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(main())