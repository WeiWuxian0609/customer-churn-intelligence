import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import engineer_features, RAW_FEATURES

TARGET = "exit_status"
SEED = 42

def build_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical)
    ])
    classifier = LGBMClassifier(
        objective="binary", n_estimators=1200, learning_rate=0.02,
        num_leaves=24, max_depth=-1, min_child_samples=35,
        subsample=0.85, colsample_bytree=0.85, reg_alpha=0.2,
        reg_lambda=4.0, class_weight="balanced", verbosity=-1,
        random_state=SEED, n_jobs=-1
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to competition train.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    raw = pd.read_csv(args.data)
    if TARGET not in raw:
        raise ValueError(f"Training file must contain target column '{TARGET}'.")
    X = engineer_features(raw)
    y = raw[TARGET].astype(int)
    if set(y.unique()) - {0, 1}:
        raise ValueError("exit_status must be binary (0/1).")

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    pipeline = build_pipeline(X)
    pipeline.fit(X_train, y_train)
    p = pipeline.predict_proba(X_valid)[:, 1]
    pred = (p >= args.threshold).astype(int)
    metrics = {
        "f1": float(f1_score(y_valid, pred)),
        "precision": float(precision_score(y_valid, pred, zero_division=0)),
        "recall": float(recall_score(y_valid, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_valid, p)),
        "threshold": float(args.threshold),
        "validation_rows": int(len(y_valid)),
	"accuracy": float(accuracy_score(y_valid, pred))
    }
    # Refit the selected pipeline on all available labelled rows for deployment.
    pipeline.fit(X, y)
    bundle = {
        "pipeline": pipeline,
        "model_name": "LightGBM",
        "threshold": float(args.threshold),
        "metrics": metrics,
        "raw_features": RAW_FEATURES,
        "target": TARGET
    }
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    joblib.dump(bundle, out / "churn_model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved model bundle to {out / 'churn_model.joblib'}")

if __name__ == "__main__":
    main()
