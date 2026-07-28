"""
Main FastAPI application.

Run with:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for interactive API docs (FastAPI
generates this automatically -- worth showing in an interview).
"""

import json
import joblib
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.models.database import get_db
from app.models.vendor import Vendor, DeliveryLog, RiskScore
from app.schemas.vendor import VendorSummary, VendorDetail

app = FastAPI(
    title="Vendor & Supply Chain Risk Auditor",
    description="Monitors vendor health using historical performance data and ML risk scoring.",
    version="0.1.0",
)

SIMILARITY_PATH = "data/processed/vendor_similarity.pkl"
MIN_SCORE_IMPROVEMENT = 10.0  # a recommended alternative must beat the original by at least this many points


def get_latest_risk_score(db: Session, vendor_id: int) -> RiskScore | None:
    return (
        db.query(RiskScore)
        .filter(RiskScore.vendor_id == vendor_id)
        .order_by(RiskScore.computed_at.desc())
        .first()
    )


@app.get("/")
def root():
    return {"status": "ok", "message": "Vendor Risk Auditor API is running"}


@app.get("/vendors", response_model=list[VendorSummary])
def list_vendors(risk_level: str | None = None, db: Session = Depends(get_db)):
    """
    Returns all vendors with their latest health score.
    Optional filter: ?risk_level=high (or medium / low)
    """
    vendors = db.query(Vendor).all()
    results = []

    for vendor in vendors:
        latest_score = get_latest_risk_score(db, vendor.id)
        if risk_level and (not latest_score or latest_score.risk_level != risk_level):
            continue

        results.append(VendorSummary(
            id=vendor.id,
            name=vendor.name,
            country=vendor.country,
            city=vendor.city,
            category=vendor.category,
            health_score=latest_score.health_score if latest_score else None,
            risk_level=latest_score.risk_level if latest_score else None,
        ))

    # Sort riskiest first -- most useful default order for a risk dashboard
    results.sort(key=lambda v: (v.health_score is None, v.health_score or 0))
    return results


@app.get("/vendors/{vendor_id}", response_model=VendorDetail)
def get_vendor_detail(vendor_id: int, db: Session = Depends(get_db)):
    vendor = db.query(Vendor).filter(Vendor.id == vendor_id).first()
    if not vendor:
        raise HTTPException(status_code=404, detail="Vendor not found")

    latest_score = get_latest_risk_score(db, vendor_id)

    stats = (
        db.query(
            func.count(DeliveryLog.id),
            func.avg(DeliveryLog.delay_days),
        )
        .filter(DeliveryLog.vendor_id == vendor_id)
        .first()
    )
    total_orders, avg_delay = stats if stats else (0, None)

    return VendorDetail(
        id=vendor.id,
        name=vendor.name,
        country=vendor.country,
        city=vendor.city,
        category=vendor.category,
        lat=vendor.lat,
        lon=vendor.lon,
        health_score=latest_score.health_score if latest_score else None,
        risk_level=latest_score.risk_level if latest_score else None,
        computed_at=latest_score.computed_at if latest_score else None,
        top_factors=json.loads(latest_score.top_factors) if latest_score and latest_score.top_factors else None,
        total_orders=total_orders,
        avg_delay_days=round(avg_delay, 2) if avg_delay is not None else None,
    )


@app.get("/alerts", response_model=list[VendorSummary])
def get_alerts(db: Session = Depends(get_db)):
    """Shortcut endpoint: just the high-risk vendors, for a dashboard alert feed."""
    return list_vendors(risk_level="high", db=db)


@app.get("/vendors/{vendor_id}/alternatives", response_model=list[VendorSummary])
def get_vendor_alternatives(vendor_id: int, top_n: int = 3, db: Session = Depends(get_db)):
    """
    Recommends alternative vendors that are BOTH similar (same category/
    performance profile) AND meaningfully safer -- not just "similar", since
    a similar vendor could easily be just as risky.
    """
    try:
        data = joblib.load(SIMILARITY_PATH)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Similarity data not yet computed. Run: python -m app.ml.vendor_similarity",
        )

    vendor_ids = data["vendor_ids"]
    similarity_matrix = data["similarity_matrix"]

    # Fetch LIVE health scores from the DB, not a cached snapshot -- scores
    # change every time fetch_external_signals.py runs, so we can't trust a
    # value cached at similarity-build time.
    all_scores = (
        db.query(RiskScore.vendor_id, RiskScore.health_score, RiskScore.computed_at)
        .filter(RiskScore.vendor_id.in_([int(v) for v in vendor_ids]))
        .all()
    )
    latest_by_vendor: dict[int, tuple[float, object]] = {}
    for vid, score, computed_at in all_scores:
        if vid not in latest_by_vendor or computed_at > latest_by_vendor[vid][1]:
            latest_by_vendor[vid] = (score, computed_at)
    health_scores = {vid: pair[0] for vid, pair in latest_by_vendor.items()}

    if vendor_id not in vendor_ids:
        raise HTTPException(status_code=404, detail="Vendor not found in similarity data")

    idx = vendor_ids.index(vendor_id)
    original_score = health_scores.get(vendor_id, 0.0)

    # Pair every other vendor with its similarity score, sorted highest first
    candidates = [
        (other_id, similarity_matrix[idx][i])
        for i, other_id in enumerate(vendor_ids)
        if other_id != vendor_id
    ]
    candidates.sort(key=lambda pair: pair[1], reverse=True)

    # Filter: must be a meaningfully SAFER choice (not just relatively better)
    # AND not high-risk itself -- a vendor that's "13 points better than terrible"
    # is still a bad recommendation in absolute terms.
    safe_alternatives = []
    for vid, _ in candidates:
        candidate_score = health_scores.get(vid, 0.0)
        is_meaningfully_better = candidate_score >= original_score + MIN_SCORE_IMPROVEMENT
        is_not_high_risk = candidate_score >= 40  # matches our medium/low cutoff
        if is_meaningfully_better and is_not_high_risk:
            safe_alternatives.append(vid)
        if len(safe_alternatives) >= top_n:
            break

    results = []
    for vid in safe_alternatives:
        vendor = db.query(Vendor).filter(Vendor.id == int(vid)).first()
        if not vendor:
            continue
        latest_score = (
            db.query(RiskScore)
            .filter(RiskScore.vendor_id == vendor.id)
            .order_by(RiskScore.computed_at.desc())
            .first()
        )
        results.append(VendorSummary(
            id=vendor.id, name=vendor.name, country=vendor.country,
            city=vendor.city, category=vendor.category,
            health_score=latest_score.health_score if latest_score else None,
            risk_level=latest_score.risk_level if latest_score else None,
        ))

    return results