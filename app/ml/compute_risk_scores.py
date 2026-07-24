"""
Computes a Vendor Health Score (0-100) for every vendor using the trained
model, plus a SHAP explanation of the top factors driving that score.

DESIGN NOTE: the model predicts risk for a SPECIFIC upcoming order (shipping
mode, quantity, date all matter). A Health Score is a general snapshot, not
tied to one order -- so we build a representative row per vendor: their full
history so far, their most commonly used shipping mode, their average order
size, and today's date. This is an explicit modeling choice: the score
reflects risk under this vendor's TYPICAL ordering pattern.

Run with:
    python -m app.ml.compute_risk_scores
"""

import pandas as pd
import joblib
import json
from datetime import datetime

from app.models.database import SessionLocal, Base, engine
from app.models.vendor import Vendor, DeliveryLog, RiskScore

MODEL_PATH = "data/processed/risk_model.pkl"
FEATURE_COLUMNS_PATH = "data/processed/feature_columns.pkl"
EXPLAINER_PATH = "data/processed/shap_explainer.pkl"


def build_vendor_snapshot(vendor_id: int, logs_df: pd.DataFrame) -> dict:
    history = logs_df[logs_df["vendor_id"] == vendor_id].sort_values("order_date")
    latest = history.iloc[-1]
    today = datetime.today()

    return {
        "vendor_id": vendor_id,
        "category": latest["category"],
        "country": latest["country"],
        "shipping_mode": history["shipping_mode"].mode()[0],   # vendor's typical shipping mode
        "order_quantity": history["order_quantity"].mean(),
        "sales": history["sales"].mean(),
        "order_day_of_week": today.weekday(),
        "order_month": today.month,
        "orders_so_far": len(history),
        "avg_delay_so_far": history["delay_days"].mean(),
        "delay_std_so_far": history["delay_days"].std(ddof=0),
        "avg_defect_rate_so_far": history["defect_rate"].mean(),
        "pct_late_so_far": (history["delay_days"] > 0).mean(),
    }


def assign_risk_levels(scores: pd.Series) -> pd.Series:
    """
    Percentile-based risk levels instead of fixed cutoffs. Fixed thresholds
    (e.g. score >= 70 = low) assume we know in advance how scores SHOULD be
    distributed -- but that depends on the model and data. Ranking vendors
    relative to each other is the standard approach for risk scoring systems
    (same idea as credit scores) and adapts automatically to the real spread.
    Bottom 15% of scores -> high risk, next 25% -> medium, rest -> low.
    """
    high_cutoff = scores.quantile(0.15)
    medium_cutoff = scores.quantile(0.40)

    def label(score):
        if score <= high_cutoff:
            return "high"
        elif score <= medium_cutoff:
            return "medium"
        return "low"

    return scores.apply(label)


def main():
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    explainer = joblib.load(EXPLAINER_PATH)

    db = SessionLocal()
    try:
        rows = (
            db.query(
                DeliveryLog.vendor_id,
                DeliveryLog.order_date,
                DeliveryLog.delay_days,
                DeliveryLog.defect_rate,
                DeliveryLog.shipping_mode,
                DeliveryLog.order_quantity,
                DeliveryLog.sales,
                Vendor.category,
                Vendor.country,
            )
            .join(Vendor, Vendor.id == DeliveryLog.vendor_id)
            .all()
        )
        logs_df = pd.DataFrame(rows, columns=[
            "vendor_id", "order_date", "delay_days", "defect_rate",
            "shipping_mode", "order_quantity", "sales", "category", "country",
        ])

        vendor_ids = logs_df["vendor_id"].unique()
        snapshots = [build_vendor_snapshot(vid, logs_df) for vid in vendor_ids]
        snapshot_df = pd.DataFrame(snapshots)

        # Encode exactly the same way as training, then align columns
        encoded = pd.get_dummies(snapshot_df, columns=["category", "country", "shipping_mode"])
        encoded = encoded.reindex(columns=["vendor_id"] + feature_columns, fill_value=0)

        X = encoded[feature_columns]
        probs = model.predict_proba(X)[:, 1]  # probability of being LATE

        shap_values = explainer.shap_values(X)

        # Compute all health scores first so percentile thresholds are based
        # on the full, real distribution of this run's scores
        health_scores = [round((1 - p) * 100, 1) for p in probs]
        risk_levels = assign_risk_levels(pd.Series(health_scores))

        saved = 0
        for i, vendor_id in enumerate(encoded["vendor_id"]):
            health_score = health_scores[i]
            risk_level = risk_levels.iloc[i]

            # Top 3 SHAP factors pushing risk up for this vendor
            row_shap = shap_values[i]
            top_idx = row_shap.argsort()[::-1][:3]
            top_factors = {
                feature_columns[idx]: round(float(row_shap[idx]), 4)
                for idx in top_idx
            }

            db.add(RiskScore(
                vendor_id=int(vendor_id),
                computed_at=datetime.utcnow(),
                health_score=health_score,
                risk_level=risk_level,
                top_factors=json.dumps(top_factors),
            ))
            saved += 1

        db.commit()
        print(f"Computed and saved health scores for {saved} vendors")
        print(f"Risk level breakdown:")
        print(risk_levels.value_counts())

    finally:
        db.close()


if __name__ == "__main__":
    main()