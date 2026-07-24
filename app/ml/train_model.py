
"""
Trains an XGBoost classifier to predict whether a vendor's next order will be
late, using only the rolling history features built in feature_engineering.py.
 
Evaluates with precision/recall/F1/AUC (not just accuracy, since our classes
aren't perfectly balanced) and saves the trained model + a SHAP explainer for
use later in the API.
 
Run with:
    python -m app.ml.train_model
"""
 
import pandas as pd
import joblib
import os
import numpy as np
 
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
import xgboost as xgb
import shap
 
INPUT_PATH = "data/processed/training_table.csv"
MODEL_OUTPUT_PATH = "data/processed/risk_model.pkl"
FEATURE_COLUMNS_OUTPUT_PATH = "data/processed/feature_columns.pkl"
 
 
def main():
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} training rows")
 
    # One-hot encode categorical columns -- XGBoost needs numeric input
    df_encoded = pd.get_dummies(df, columns=["category", "country", "shipping_mode"], drop_first=False)
 
    feature_columns = [c for c in df_encoded.columns if c not in ("vendor_id", "label_late")]
    X = df_encoded[feature_columns]
    y = df_encoded["label_late"]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
 
    print("\nBaseline check -- naive majority-class prediction:")
    baseline_acc = max(y_test.mean(), 1 - y_test.mean())
    print(f"  A model that always predicts the majority class gets {baseline_acc:.2%} accuracy")
 
    print("\nRunning a quick randomized hyperparameter search (small budget, laptop-friendly)...")
    param_distributions = {
        "n_estimators": [150, 250, 350],
        "max_depth": [4, 5, 6, 7],
        "learning_rate": [0.03, 0.05, 0.08, 0.1],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }
    base_model = xgb.XGBClassifier(eval_metric="logloss", random_state=42)
    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_distributions,
        n_iter=12,          # small budget -- a few minutes on CPU, not hours
        scoring="roc_auc",
        cv=3,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print(f"Best params found: {search.best_params_}")
    print(f"Best cross-validated AUC during search: {search.best_score_:.4f}")
 
    model = search.best_estimator_
 
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
 
    print("\n--- Evaluation on held-out test set (default 0.5 threshold) ---")
    print(classification_report(y_test, preds, target_names=["on_time", "late"]))
    print(f"ROC AUC: {roc_auc_score(y_test, probs):.4f}")
 
    print("\n--- Threshold tuning: precision/recall for 'late' at different cutoffs ---")
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    for target_thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
        idx = np.argmin(np.abs(thresholds - target_thresh))
        print(f"  threshold={target_thresh:.1f} -> precision={precisions[idx]:.2f}, recall={recalls[idx]:.2f}")
    print(
        "  Lower thresholds catch more real 'late' vendors (higher recall) but flag more\n"
        "  false alarms (lower precision) -- pick based on which mistake costs more."
    )
 
    print("\nComputing SHAP values (explainability layer)...")
    explainer = shap.TreeExplainer(model)
 
    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    joblib.dump(model, MODEL_OUTPUT_PATH)
    joblib.dump(feature_columns, FEATURE_COLUMNS_OUTPUT_PATH)
    joblib.dump(explainer, "data/processed/shap_explainer.pkl")
 
    print(f"\nSaved model to {MODEL_OUTPUT_PATH}")
    print(f"Saved feature column list to {FEATURE_COLUMNS_OUTPUT_PATH}")
    print("Saved SHAP explainer to data/processed/shap_explainer.pkl")
 
 
if __name__ == "__main__":
    main()
