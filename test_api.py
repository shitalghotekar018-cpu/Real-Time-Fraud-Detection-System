import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.model import FraudScorer


def test_scorer_returns_all_model_outputs():
    data = pd.read_csv("data/sample_transactions.csv")
    scorer = FraudScorer(data)
    result = scorer.score(
        {
            "amount": 1800,
            "hour": 2,
            "distance_from_home": 1400,
            "previous_chargebacks": 2,
            "merchant_category": "electronics",
            "payment_method": "online",
            "description": "urgent verify account transfer",
        }
    )

    assert 0 <= result["logistic_regression_probability"] <= 1
    assert 0 <= result["decision_tree_probability"] <= 1
    assert isinstance(result["kmeans_cluster"], int)
    assert 0 <= result["cluster_fraud_rate"] <= 1
    assert isinstance(result["dbscan_anomaly"], bool)
    assert result["text_fraud_probability"] is not None
    assert result["suspicious"] is True
    assert len(scorer.analysis_data) == len(data)
    assert {"kmeans_cluster", "dbscan_cluster"}.issubset(scorer.analysis_data.columns)
    assert {
        "logistic_regression_probability",
        "decision_tree_probability",
        "naive_bayes_probability",
        "cluster_fraud_rate",
        "dbscan_anomaly",
        "suspicious",
    }.issubset(scorer.analysis_data.columns)
    assert scorer.analysis_data["naive_bayes_probability"].notna().all()


def test_api_health_and_score():
    with TestClient(app) as client:
        health = client.get("/health")
        response = client.post(
            "/score",
            json={
                "amount": 24.50,
                "hour": 12,
                "distance_from_home": 2,
                "previous_chargebacks": 0,
                "merchant_category": "grocery",
                "payment_method": "chip",
                "description": "weekly grocery shopping",
            },
        )

    assert health.status_code == 200
    assert response.status_code == 200
    assert "suspicious" in response.json()
    assert "kmeans_cluster" in response.json()
