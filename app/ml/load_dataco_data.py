"""
Loads the real DataCo Smart Supply Chain dataset and transforms it into our
Vendor + DeliveryLog schema.

IMPORTANT DESIGN NOTE (be upfront about this in your README/interview):
DataCo's dataset tracks DataCo shipping PRODUCTS TO CUSTOMERS, not suppliers
shipping to DataCo. There is no literal "vendor" column. We treat each
(Category Name + Order Region) combination as a proxy "vendor" -- representing
a supply/shipping lane -- since real supplier-level risk data isn't publicly
available (it's commercially sensitive). Each proxy vendor's real historical
late-delivery rate and shipping variance becomes its DeliveryLog history.

Run with:
    python -m app.ml.load_dataco_data
"""

import pandas as pd
from datetime import datetime

from app.models.database import SessionLocal, Base, engine
from app.models.vendor import Vendor, DeliveryLog

CSV_PATH = "data/raw/DataCoSupplyChainDataset.csv"

# Kaggle exports of this dataset are often NOT UTF-8 -- latin1 is the standard fix
ENCODING = "latin1"


def load_raw_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, encoding=ENCODING)
    print(f"Loaded {len(df)} raw rows, {len(df.columns)} columns")
    return df


def build_vendor_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Groups rows into proxy vendors by (Category Name, Order Region).
    Keeps only groups with enough orders to be statistically meaningful.
    """
    required_cols = [
        "Category Name", "Order Region", "Order Country",
        "Days for shipping (real)", "Days for shipment (scheduled)",
        "Late_delivery_risk", "order date (DateOrders)", "Latitude", "Longitude",
        "Shipping Mode", "Order Item Quantity", "Sales",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Expected columns not found in CSV: {missing}\n"
            f"Actual columns are: {list(df.columns)}"
        )

    grouped = (
        df.groupby(["Category Name", "Order Region"])
        .filter(lambda g: len(g) >= 20)  # drop tiny/noisy groups
    )
    print(f"Kept {grouped['Category Name'].astype(str).str.cat(grouped['Order Region'].astype(str), sep='|').nunique()} vendor groups after filtering")
    return grouped


def main():
    Base.metadata.create_all(engine)
    df = load_raw_data()
    grouped = build_vendor_groups(df)

    db = SessionLocal()
    try:
        vendor_lookup = {}  # (category, region) -> Vendor object
        all_logs = []

        for (category, region), group in grouped.groupby(["Category Name", "Order Region"]):
            country = group["Order Country"].mode()[0] if not group["Order Country"].mode().empty else "Unknown"
            lat = group["Latitude"].mean()
            lon = group["Longitude"].mean()

            vendor = Vendor(
                name=f"{category} — {region}",
                country=str(country),
                city=str(region),  # region used as "city" stand-in since data is region-level
                lat=float(lat) if pd.notnull(lat) else 0.0,
                lon=float(lon) if pd.notnull(lon) else 0.0,
                category=str(category),
            )
            db.add(vendor)
            db.flush()  # assign vendor.id
            vendor_lookup[(category, region)] = vendor

            for _, row in group.iterrows():
                try:
                    order_date = pd.to_datetime(row["order date (DateOrders)"]).date()
                except Exception:
                    continue  # skip rows with unparseable dates

                scheduled_days = row["Days for shipment (scheduled)"]
                real_days = row["Days for shipping (real)"]
                delay_days = int(real_days - scheduled_days)

                promised_date = order_date + pd.Timedelta(days=int(scheduled_days))
                delivered_date = order_date + pd.Timedelta(days=int(real_days))

                # Late_delivery_risk is a real 0/1 flag from the dataset;
                # we use it directly as a stand-in for "defect_rate" severity
                # (0.0 = on-time/no issue, higher = risk flagged)
                defect_rate = float(row["Late_delivery_risk"]) * 0.1  # scaled to a 0-0.1 range

                all_logs.append(DeliveryLog(
                    vendor=vendor,
                    order_date=order_date,
                    promised_date=promised_date,
                    delivered_date=delivered_date,
                    delay_days=delay_days,
                    defect_rate=round(defect_rate, 4),
                    shipping_mode=str(row["Shipping Mode"]),
                    order_quantity=int(row["Order Item Quantity"]) if pd.notnull(row["Order Item Quantity"]) else None,
                    sales=float(row["Sales"]) if pd.notnull(row["Sales"]) else None,
                ))

        db.add_all(all_logs)
        db.commit()
        print(f"Loaded {len(vendor_lookup)} vendor proxies with {len(all_logs)} real delivery logs.")

    finally:
        db.close()


if __name__ == "__main__":
    main()