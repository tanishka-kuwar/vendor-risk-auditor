"""
Main FastAPI application.

Run with:
    uvicorn app.main:app --reload
Then open http://127.0.0.1:8000/docs for interactive API docs (FastAPI
generates this automatically -- worth showing in an interview).
"""

import json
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