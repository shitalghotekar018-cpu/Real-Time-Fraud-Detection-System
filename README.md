# Real-Time Fraud Detection System

Streamlit dashboard and FastAPI transaction-scoring service using:

- Logistic Regression for supervised fraud probability
- Decision Tree for a second supervised risk probability
- K-means for unsupervised transaction grouping
- DBSCAN for unusual transaction-pattern detection
- Multinomial Naive Bayes for transaction text when labeled descriptions are available

The checked-in `data/sample_transactions.csv` is a small illustrative dataset to make the project runnable. It is not representative training data and must not be used to make real financial decisions. Replace it with appropriately governed historical transactions labeled `is_fraud` (`1` for fraud, `0` for legitimate).

## Run locally

Requires Python 3.10 or newer. Install dependencies, then run the Streamlit dashboard:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The dashboard opens at `http://localhost:8501`. Use its sidebar to upload a labeled CSV to train the models, then use the top navigation bar to open:

- **Overview** — training-data counts, label balance, cluster visualization, and recent rows
- **Score a Transaction** — score an entered transaction with all enabled algorithms
- **Model Insights** — supervised training-score summaries and K-means cluster profiles
- **Anomaly Analysis** — DBSCAN outliers and transactions flagged by model signals
- **Transaction Data** — filter, inspect, and download the enriched dataset
- **PyGWalker Explorer** — interactively build charts from input features, known labels, model probabilities, clusters, and anomaly flags

Analysis and model probability columns are calculated from the training data and are in-sample results; they are not independent accuracy measures. Use held-out, representative transactions to validate models before operational use.

To run the API separately:

```powershell
uvicorn app.main:app --reload
```

The API trains from `data/sample_transactions.csv` at startup. To choose another CSV, set `FRAUD_DATA_PATH` to its path before starting the server. The CSV must contain:

`amount,hour,distance_from_home,previous_chargebacks,merchant_category,payment_method,is_fraud`

`description` is optional; when present with non-empty text for both label classes, the Naive Bayes text model is enabled.

## API

- `GET /health` — service/model status
- `POST /score` — score one transaction
- `POST /train` — replace the in-memory models with at least four labeled transactions
- `GET /docs` — interactive OpenAPI documentation

Example scoring request:

```json
{
  "amount": 1450,
  "hour": 2,
  "distance_from_home": 850,
  "previous_chargebacks": 2,
  "merchant_category": "electronics",
  "payment_method": "online",
  "description": "urgent wire transfer verify account"
}
```

The response includes supervised model probabilities, the assigned K-means cluster and its observed training-label fraud share, the DBSCAN anomaly flag, an overall `suspicious` decision, and the reasons that triggered it. K-means is exploratory grouping; the cluster's observed fraud share is descriptive and is not a calibrated risk score. The overall decision flags a transaction if either supervised probability meets the 0.5 threshold or DBSCAN detects an anomaly. The Streamlit dashboard visualizes training label counts, K-means groups, and DBSCAN outliers using Matplotlib. The threshold is a demonstration default; tune it against validation data and operational costs before deployment.

`POST /train` updates models in memory only. A restart reloads the configured CSV. Protect this endpoint and the scoring API with authentication, authorization, input/data governance, monitoring, and production-grade model validation before deployment.

## Tests

```powershell
pytest
```

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from that repository.
3. Set the main file path to `streamlit_app.py` and deploy. Streamlit installs the dependencies from `requirements.txt`.
4. Upload your approved labeled training CSV in the app sidebar. The bundled sample CSV is only for demonstration.

Do not commit sensitive transaction data to a public repository. For private deployment, configure repository and data access according to your organization's policies. The dashboard's uploader trains models in the app process; uploaded data is not persisted by this project. The PyGWalker page embeds transaction data in the dashboard for interactive visualization, so use only data approved for display in the current browser/session.
