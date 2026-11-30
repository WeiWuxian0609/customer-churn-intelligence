# ChurnLens — Bank Customer Churn Prediction

A portfolio-ready ML application built around the bank churn Kaggle competition. It includes a Streamlit interface, a FastAPI inference service, a reproducible LightGBM training pipeline, single-record prediction, and batch CSV scoring, and a transparent retention-action layer.

> **Important:** The repository does not include a trained model or competition dataset. Train the model from your own labelled `train.csv` before starting either service. The app intentionally uses a production-safer feature set and excludes competition identifiers (`id`, `customer_id`, `last_name`).

## Architecture

```text
                 ┌─────────────────────────┐
                 │     Streamlit UI         │
                 │ single + batch scoring  │
                 └────────────┬────────────┘
                              │
                 ┌────────────▼────────────┐
                 │  Shared inference layer  │
                 │ validation + features   │
                 └────────────┬────────────┘
                              │
                 ┌────────────▼────────────┐
                 │  Saved sklearn Pipeline  │
                 │ preprocessing + LightGBM │
                 └─────────────────────────┘

       External clients ─────► FastAPI /predict
```

## 1. Setup

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Train and save the model

Use the labelled competition training CSV. It must contain `exit_status` and the ten customer features listed below.

```bash
python train_model.py --data path/to/train.csv
```

This creates:
- `artifacts/churn_model.joblib`
- `artifacts/metrics.json`

The script evaluates a stratified holdout split, reports F1/precision/recall/ROC-AUC at threshold 0.5, then refits the pipeline on all labelled rows for inference. The validation metrics describe the holdout model, not an independent production audit.

## 3. Run the Streamlit application

```bash
streamlit run app.py
```

Features:
- Single customer churn probability
- Adjustable alert threshold
- Batch CSV scoring
- Probability distribution chart
- Downloadable `churn_predictions.csv`
- Model metrics and responsible-use notes

## 4. Run the REST API

```bash
uvicorn api:app --reload
```

- Health: `GET http://127.0.0.1:8000/health`
- Single prediction: `POST http://127.0.0.1:8000/predict`
- Batch prediction: `POST http://127.0.0.1:8000/predict/batch`
- Responses also include `risk_band`, `suggested_retention_action`, `review_context`, and `review_priority`.
- Interactive API docs: `http://127.0.0.1:8000/docs`

Example JSON:

```json
{
  "credit_score": 650,
  "country": "France",
  "gender": "Female",
  "age": 40,
  "tenure": 5,
  "acc_balance": 75000,
  "prod_count": 2,
  "has_card": 1,
  "is_active": 1,
  "estimated_salary": 80000
}
```

## Input schema

| Feature | Description |
|---|---|
| `credit_score` | Customer credit score |
| `country` | France, Germany, Spain, or another observed category |
| `gender` | Customer gender category as represented in the dataset |
| `age` | Age in years |
| `tenure` | Years with the bank |
| `acc_balance` | Account balance |
| `prod_count` | Number of bank products |
| `has_card` | 1 if the customer has a card, otherwise 0 |
| `is_active` | 1 if active, otherwise 0 |
| `estimated_salary` | Estimated salary |

## Deploy

### Streamlit Community Cloud
1. Push this project to a GitHub repository.
2. Train locally and place `artifacts/churn_model.joblib` in a private deployment artifact store, or train during a controlled build step.
3. Configure the Streamlit app entrypoint as `app.py`.
4. Add the Python dependencies from `requirements.txt`.

For a public portfolio repository, consider Git LFS or a model registry for the model artifact rather than committing a large binary model. Do not commit private customer data.

### Render (API)
Use:
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`

The model artifact must be present at `artifacts/churn_model.joblib` at runtime.

## Project limitations and responsible use

This is a Kaggle-derived portfolio demonstration, not a validated banking decision system. A competition dataset may not represent real customers, current populations, or operational decision conditions. Before any real-world use, perform time-based validation, probability calibration, subgroup fairness analysis, drift monitoring, privacy/security review, legal review, and human-in-the-loop evaluation. Never use this demo as the sole basis for denying services or making consequential decisions.


## From prediction to retention action

ChurnLens adds an inspectable rules layer after probability scoring. For customers above the chosen alert threshold, it can suggest a service check-in for inactive customers, onboarding support for shorter-tenure customers, a product-fit conversation for customers with one or fewer products, or a relationship-manager review for relatively high balances. If no rule matches, it suggests a general human-led service review.

These are deliberately simple **hypotheses for a human retention team**, not model explanations, causal findings, or proven interventions. They should be validated with customer research and controlled experiments. A high predicted churn probability does not tell us which action will work.

## Suggested next product iteration

1. Add validated model-explanation reason codes, keeping them distinct from causal explanations.
2. Connect the action queue to a CRM or case-management system only after consent, access control, and audit logging are designed.
3. Run controlled retention experiments to measure incremental retention, customer satisfaction, and unintended effects.
4. Monitor probability calibration, drift, action uptake, and outcomes over time.
