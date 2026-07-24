"""
Builds the ML training table.

For every vendor, walks through their orders in time order. For each order
(starting from the 6th, so there's enough history to compute meaningful
rolling stats), it computes features using ONLY prior orders, then attaches
the REAL outcome of that order (was it actually late) as the label.

This avoids circular/leaky features: nothing about the label's own order
leaks into its own feature row.

Output: data/processed/training_table.csv

Run with:
    python -m app.ml.feature_engineering
"""

import pandas as pd
import os

from app.models.database import SessionLocal
from app.models.vendor import Vendor, DeliveryLog

MIN_PRIOR_ORDERS = 5  # need at least this many past orders before we trust rolling stats
OUTPUT_PATH = "data/processed/training_table.csv"


def load_logs_as_dataframe() -> pd.DataFrame:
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
        df = pd.DataFrame(rows, columns=[
            "vendor_id", "order_date", "delay_days", "defect_rate",
            "shipping_mode", "order_quantity", "sales", "category", "country",
        ])
        return df
    finally:
        db.close()


def build_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["vendor_id", "order_date"]).reset_index(drop=True)

    training_rows = []

    for vendor_id, group in df.groupby("vendor_id"):
        group = group.reset_index(drop=True)

        for i in range(MIN_PRIOR_ORDERS, len(group)):
            history = group.iloc[:i]        # everything BEFORE this order
            current = group.iloc[i]         # this order — its outcome is our label

            current_date = pd.to_datetime(current["order_date"])

            row = {
                "vendor_id": vendor_id,
                "category": current["category"],
                "country": current["country"],
                # current order's own attributes -- known BEFORE the delivery
                # outcome (you pick shipping mode/quantity when placing the
                # order), so these are legitimate features, not leakage
                "shipping_mode": current["shipping_mode"],
                "order_quantity": current["order_quantity"],
                "sales": current["sales"],
                "order_day_of_week": current_date.dayofweek,   # 0=Monday ... 6=Sunday
                "order_month": current_date.month,               # captures seasonal strain
                # rolling history -- everything strictly before this order
                "orders_so_far": len(history),
                "avg_delay_so_far": history["delay_days"].mean(),
                "delay_std_so_far": history["delay_days"].std(ddof=0),
                "avg_defect_rate_so_far": history["defect_rate"].mean(),
                "pct_late_so_far": (history["delay_days"] > 0).mean(),
                # label: did THIS order actually end up late? (real outcome, not invented)
                "label_late": int(current["delay_days"] > 0),
            }
            training_rows.append(row)

    return pd.DataFrame(training_rows)


def main():
    print("Loading delivery logs from database...")
    df = load_logs_as_dataframe()
    print(f"Loaded {len(df)} delivery log rows across {df['vendor_id'].nunique()} vendors")

    print("Building time-based training rows (this may take a minute)...")
    training_df = build_training_rows(df)
    print(f"Built {len(training_df)} training rows")
    print(f"Label balance -> late: {training_df['label_late'].mean():.2%}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    training_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved training table to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()