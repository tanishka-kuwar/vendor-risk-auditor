"""
Weather risk service.

Uses OpenWeatherMap's free "current weather" endpoint. The free tier doesn't
include a dedicated severe-weather-alert feed (that's a paid tier) -- so we
derive a severity score from the real weather condition codes returned
(thunderstorms, heavy rain/snow, extreme temps, high wind). This is a
legitimate, explainable heuristic, not a substitute for a real alert system --
worth stating plainly rather than implying more than it is.

Condition code reference: https://openweathermap.org/weather-conditions
"""

import os
import httpx
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENWEATHER_API_KEY")
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

# Severity buckets by OpenWeatherMap condition code ranges (0.0 = benign, 1.0 = severe)
SEVERITY_BY_CODE_RANGE = [
    (200, 232, 0.8),   # thunderstorms
    (300, 321, 0.3),   # drizzle
    (500, 504, 0.4),   # light-to-moderate rain
    (511, 511, 0.7),   # freezing rain
    (520, 531, 0.6),   # shower rain
    (600, 602, 0.5),   # snow
    (611, 622, 0.6),   # sleet/heavy snow
    (701, 761, 0.5),   # atmosphere: mist, fog, dust
    (762, 762, 0.9),   # volcanic ash
    (771, 771, 0.8),   # squall
    (781, 781, 1.0),   # tornado
    (800, 800, 0.0),   # clear sky
    (801, 804, 0.1),   # clouds
]


def _severity_from_condition_code(code: int) -> float:
    for low, high, severity in SEVERITY_BY_CODE_RANGE:
        if low <= code <= high:
            return severity
    return 0.2  # unknown code -- mild default, not zero (avoid false confidence)


async def fetch_weather_severity(client: httpx.AsyncClient, lat: float, lon: float) -> dict:
    """
    Returns {"severity_score": float 0-1, "summary": str}.
    Returns a neutral/safe default if the API call fails -- a live system
    should degrade gracefully, not crash, when an external dependency is down.
    """
    if not API_KEY or API_KEY == "your_openweathermap_key_here":
        return {"severity_score": 0.0, "summary": "Weather API key not configured"}

    try:
        response = await client.get(
            BASE_URL,
            params={"lat": lat, "lon": lon, "appid": API_KEY, "units": "metric"},
            timeout=10.0,
        )
        response.raise_for_status()
        data = response.json()

        weather_list = data.get("weather", [])
        if not weather_list:
            return {"severity_score": 0.0, "summary": "No weather data available"}

        code = weather_list[0]["id"]
        description = weather_list[0]["description"]
        temp = data.get("main", {}).get("temp")
        wind_speed = data.get("wind", {}).get("speed", 0)

        severity = _severity_from_condition_code(code)

        # Extreme temperature or high wind bumps severity up regardless of condition code
        if temp is not None and (temp < -10 or temp > 42):
            severity = max(severity, 0.6)
        if wind_speed > 15:  # meters/sec, roughly 54 km/h+
            severity = max(severity, 0.6)

        summary = f"{description}, {temp}°C, wind {wind_speed} m/s"
        return {"severity_score": round(severity, 2), "summary": summary}

    except (httpx.HTTPError, KeyError, ValueError) as e:
        # Graceful degradation -- don't crash the whole pipeline over one API hiccup
        return {"severity_score": 0.0, "summary": f"Weather fetch failed: {e}"}