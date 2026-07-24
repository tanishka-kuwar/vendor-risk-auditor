from pydantic import BaseModel
from datetime import date, datetime
from typing import Optional


class VendorSummary(BaseModel):
    """Used in list views -- just enough to show in a table/dashboard row."""
    id: int
    name: str
    country: str
    city: str
    category: str
    health_score: Optional[float] = None
    risk_level: Optional[str] = None

    class Config:
        from_attributes = True  # lets Pydantic read straight from SQLAlchemy objects


class VendorDetail(VendorSummary):
    """Used in the single-vendor detail view -- adds the explanation."""
    lat: float
    lon: float
    computed_at: Optional[datetime] = None
    top_factors: Optional[dict] = None
    total_orders: Optional[int] = None
    avg_delay_days: Optional[float] = None