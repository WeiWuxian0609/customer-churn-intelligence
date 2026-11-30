from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
import pandas as pd
from src.inference import load_bundle, predict_frame, REQUIRED_INPUTS

app = FastAPI(title="ChurnLens API", version="1.0.0",
              description="Bank customer churn probability inference API.")

class Customer(BaseModel):
    credit_score: float
    country: str
    gender: str
    age: float
    tenure: float
    acc_balance: float
    prod_count: float
    has_card: int = Field(ge=0, le=1)
    is_active: int = Field(ge=0, le=1)
    estimated_salary: float

class Prediction(BaseModel):
    churn_probability: float
    predicted_churn: int

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    try:
        bundle = load_bundle()
        result = predict_frame(pd.DataFrame([customer.model_dump()]), bundle,
                               bundle.get("threshold", 0.5)).iloc[0]
        return Prediction(churn_probability=float(result.churn_probability),
                          predicted_churn=int(result.predicted_churn))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

@app.post("/predict/batch")
def predict_batch(customers: List[Customer]):
    try:
        bundle = load_bundle()
        frame = pd.DataFrame([c.model_dump() for c in customers])
        result = predict_frame(frame, bundle, bundle.get("threshold", 0.5))
        return result.to_dict(orient="records")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
