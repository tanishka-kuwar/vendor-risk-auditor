from sqlalchemy import Column, Integer, String, Float, Date, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime

from app.models.database import Base


class Vendor(Base):
    __tablename__ = "vendors"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    country = Column(String, nullable=False)
    city = Column(String, nullable=False)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    category = Column(String, nullable=False)  # e.g. "electronics", "textiles", "raw_materials"

    # One vendor has many delivery logs, signals, and risk scores
    delivery_logs = relationship("DeliveryLog", back_populates="vendor")
    external_signals = relationship("ExternalSignal", back_populates="vendor")
    risk_scores = relationship("RiskScore", back_populates="vendor")


class DeliveryLog(Base):
    __tablename__ = "delivery_logs"

    id = Column(Integer, primary_key=True, index=True)
    vendor_id = Column(Integer, ForeignKey("vendors.id"), nullable=False)

    order_date = Column(Date, nullable=False)
    promised_date = Column(Date, nullable=False)
    delivered_date = Column(Date, nullable=True)  # null if not yet delivered
    delay_days = Column(Integer, nullable=True)     # delivered_date - promised_date
    defect_rate = Column(Float, nullable=True)      # 0.0 to 1.0

    # Order-level attributes -- decided BEFORE the delivery outcome, so safe
    # to use as predictive features (not leakage)
    shipping_mode = Column(String, nullable=True)   # e.g. "Standard Class", "Same Day"
    order_quantity = Column(Integer, nullable=True)
    sales = Column(Float, nullable=True)

    vendor = relationship("Vendor", back_populates="delivery_logs")


class ExternalSignal(Base):
    __tablename__ = "external_signals"

    id = Column(Integer, primary_key=True, index=True)
    vendor_id = Column(Integer, ForeignKey("vendors.id"), nullable=False)

    fetched_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    signal_type = Column(String, nullable=False)     # "weather" or "news"
    severity_score = Column(Float, nullable=False)   # normalized 0.0 (no risk) to 1.0 (severe)
    raw_summary = Column(String, nullable=True)       # short text describing the signal

    vendor = relationship("Vendor", back_populates="external_signals")


class RiskScore(Base):
    __tablename__ = "risk_scores"

    id = Column(Integer, primary_key=True, index=True)
    vendor_id = Column(Integer, ForeignKey("vendors.id"), nullable=False)

    computed_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    health_score = Column(Float, nullable=False)     # 0 to 100
    risk_level = Column(String, nullable=False)       # "low", "medium", "high"
    top_factors = Column(String, nullable=True)        # JSON string of SHAP top factors

    vendor = relationship("Vendor", back_populates="risk_scores")