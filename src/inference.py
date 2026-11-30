from pathlib import Path
import joblib
import pandas as pd
from src.features import RAW_FEATURES, engineer_features
from src.retention import retention_recommendations

MODEL_PATH = Path("artifacts/churn_model.joblib")
REQUIRED_INPUTS = RAW_FEATURES

def load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model bundle not found: {MODEL_PATH}. Run train_model.py first.")
    return joblib.load(MODEL_PATH)

def predict_frame(frame: pd.DataFrame, bundle: dict, threshold: float = 0.5) -> pd.DataFrame:
    features = engineer_features(frame)
    probability = bundle["pipeline"].predict_proba(features)[:, 1]
    result = pd.DataFrame({
        "churn_probability": probability,
        "predicted_churn": (probability >= float(threshold)).astype(int)
    })
    actions = retention_recommendations(frame, probability, threshold)
    return pd.concat([result, actions], axis=1)
