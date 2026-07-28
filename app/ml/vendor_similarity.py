"""
Builds a vendor similarity matrix for the "find an alternative vendor"
feature.

DESIGN NOTE: similarity alone isn't a good recommendation -- the most similar
vendor to a risky one could easily be another risky vendor. This script only
computes similarity; the actual recommendation logic (in the API) filters
results to vendors that are BOTH similar AND meaningfully lower-risk, so we
never suggest a "similar" vendor that's just as bad.

Run with:
    python -m app.ml.vendor_similarity
"""

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

from app.models.database import SessionLocal
from app.models.vendor import Vendor, DeliveryLog, RiskScore

OUTPUT_PATH = "data/processed/vendor_similarity.pkl"


def build_vendor_profiles(db) -> pd.DataFrame:
    rows = (
        db.query(
            DeliveryLog.vendor_id,
            DeliveryLog.delay_days,
            DeliveryLog.defect_rate,
            Vendor.category,
        )
        .join(Vendor, Vendor.id == DeliveryLog.vendor_id)
        .all()
    )
    logs_df = pd.DataFrame(rows, columns=["vendor_id", "delay_days", "defect_rate", "category"])

    profile = (
        logs_df.groupby("vendor_id")
        .agg(
            avg_delay=("delay_days", "mean"),
            defect_rate=("defect_rate", "mean"),
            pct_late=("delay_days", lambda s: (s > 0).mean()),
            category=("category", "first"),
        )
        .reset_index()
    )

    # Attach the latest health score for each vendor
    scores = {}
    for vendor_id in profile["vendor_id"]:
        latest = (
            db.query(RiskScore)
            .filter(RiskScore.vendor_id == int(vendor_id))
            .order_by(RiskScore.computed_at.desc())
            .first()
        )
        scores[vendor_id] = latest.health_score if latest else 50.0
    profile["health_score"] = profile["vendor_id"].map(scores)

    return profile


def main():
    db = SessionLocal()
    try:
        profile = build_vendor_profiles(db)
        print(f"Built profiles for {len(profile)} vendors")

        numeric_cols = ["avg_delay", "defect_rate", "pct_late", "health_score"]
        category_dummies = pd.get_dummies(profile["category"], prefix="cat")

        scaler = StandardScaler()
        numeric_scaled = scaler.fit_transform(profile[numeric_cols])
        numeric_df = pd.DataFrame(numeric_scaled, columns=numeric_cols)

        feature_matrix = pd.concat([numeric_df, category_dummies], axis=1)

        similarity_matrix = cosine_similarity(feature_matrix)

        output = {
            "vendor_ids": profile["vendor_id"].tolist(),
            "similarity_matrix": similarity_matrix,
            # NOTE: health scores are deliberately NOT cached here. They change
            # every time fetch_external_signals.py runs, but this file is only
            # rebuilt occasionally -- caching them here would silently go stale.
            # The API fetches live scores from the DB at request time instead.
        }
        joblib.dump(output, OUTPUT_PATH)
        print(f"Saved similarity matrix ({similarity_matrix.shape}) to {OUTPUT_PATH}")

    finally:
        db.close()


if __name__ == "__main__":
    main()