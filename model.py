from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import DBSCAN, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMERIC_FEATURES = [
    "amount",
    "hour",
    "distance_from_home",
    "previous_chargebacks",
]
CATEGORICAL_FEATURES = ["merchant_category", "payment_method"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TEXT_FEATURE = "description"
LABEL = "is_fraud"


def _validate_training_data(data: pd.DataFrame) -> pd.DataFrame:
    required = set(FEATURES + [LABEL])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Training data is missing required columns: {', '.join(sorted(missing))}")
    if len(data) < 4:
        raise ValueError("At least four labeled transactions are required.")
    if data[FEATURES].isnull().any().any() or data[LABEL].isnull().any():
        raise ValueError("Training features and fraud labels cannot be empty.")

    try:
        labels = pd.to_numeric(data[LABEL], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Fraud labels must be 0 (legitimate) or 1 (fraudulent).") from exc
    if not labels.isin([0, 1]).all():
        raise ValueError("Fraud labels must be 0 (legitimate) or 1 (fraudulent).")
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Training data must contain both legitimate (0) and fraudulent (1) labels.")

    normalized = data.copy()
    normalized[LABEL] = labels.astype(int)
    if TEXT_FEATURE not in normalized:
        normalized[TEXT_FEATURE] = ""
    normalized[TEXT_FEATURE] = normalized[TEXT_FEATURE].fillna("").astype(str)
    return normalized


class FraudScorer:
    def __init__(self, transactions: pd.DataFrame, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.text_model: Pipeline | None = None

        data = _validate_training_data(transactions)
        features = data[FEATURES]
        labels = data[LABEL]

        self.preprocessor = ColumnTransformer(
            [
                ("numeric", StandardScaler(), NUMERIC_FEATURES),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    CATEGORICAL_FEATURES,
                ),
            ]
        )
        transformed = self.preprocessor.fit_transform(features)

        self.logistic_model = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ).fit(transformed, labels)
        self.tree_model = DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=5,
            random_state=42,
        ).fit(transformed, labels)

        self.kmeans = KMeans(
            n_clusters=min(4, len(data)),
            n_init=10,
            random_state=42,
        ).fit(transformed)
        self.cluster_fraud_rates = (
            pd.DataFrame(
                {"cluster": self.kmeans.labels_, LABEL: labels.to_numpy()}
            )
            .groupby("cluster")[LABEL]
            .mean()
            .to_dict()
        )

        self.dbscan = DBSCAN(eps=1.5, min_samples=3).fit(transformed)
        core_samples = transformed[self.dbscan.core_sample_indices_]
        self.core_neighbors: NearestNeighbors | None = None
        if core_samples.shape[0]:
            self.core_neighbors = NearestNeighbors(radius=self.dbscan.eps).fit(core_samples)

        text_rows = data[TEXT_FEATURE].str.strip().ne("")
        if text_rows.any() and labels[text_rows].nunique() == 2:
            self.text_model = Pipeline(
                [
                    ("vectorizer", CountVectorizer()),
                    ("classifier", MultinomialNB()),
                ]
            ).fit(data.loc[text_rows, TEXT_FEATURE], labels[text_rows])

        self.analysis_data = data.copy()
        self.analysis_data["logistic_regression_probability"] = (
            self._fraud_probabilities(self.logistic_model, transformed)
        )
        self.analysis_data["decision_tree_probability"] = self._fraud_probabilities(
            self.tree_model,
            transformed,
        )
        self.analysis_data["kmeans_cluster"] = self.kmeans.labels_
        self.analysis_data["cluster_fraud_rate"] = [
            self.cluster_fraud_rates[cluster] for cluster in self.kmeans.labels_
        ]
        self.analysis_data["dbscan_cluster"] = self.dbscan.labels_
        self.analysis_data["dbscan_anomaly"] = self.dbscan.labels_ == -1
        self.analysis_data["naive_bayes_probability"] = float("nan")
        if self.text_model is not None:
            self.analysis_data.loc[
                text_rows, "naive_bayes_probability"
            ] = self._fraud_probabilities(
                self.text_model,
                data.loc[text_rows, TEXT_FEATURE].tolist(),
            )
        self.analysis_data["suspicious"] = (
            (self.analysis_data["logistic_regression_probability"] >= self.threshold)
            | (self.analysis_data["decision_tree_probability"] >= self.threshold)
            | self.analysis_data["dbscan_anomaly"]
            | (
                self.analysis_data["naive_bayes_probability"].fillna(0)
                >= self.threshold
            )
        )

    @property
    def text_model_enabled(self) -> bool:
        return self.text_model is not None

    def score(self, transaction: dict[str, Any]) -> dict[str, Any]:
        row = pd.DataFrame([{feature: transaction[feature] for feature in FEATURES}])
        transformed = self.preprocessor.transform(row)

        logistic_probability = self._fraud_probability(self.logistic_model, transformed)
        tree_probability = self._fraud_probability(self.tree_model, transformed)
        kmeans_cluster = int(self.kmeans.predict(transformed)[0])
        cluster_fraud_rate = float(self.cluster_fraud_rates[kmeans_cluster])
        is_anomaly = self.core_neighbors is None or (
            self.core_neighbors.radius_neighbors(
                transformed,
                return_distance=False,
            )[0].size
            == 0
        )

        text_probability: float | None = None
        if self.text_model is not None and transaction.get(TEXT_FEATURE, "").strip():
            text_probability = self._fraud_probability(
                self.text_model,
                [transaction[TEXT_FEATURE]],
            )

        reasons = []
        if logistic_probability >= self.threshold:
            reasons.append("Logistic Regression classified the transaction as high risk.")
        if tree_probability >= self.threshold:
            reasons.append("Decision Tree classified the transaction as high risk.")
        if is_anomaly:
            reasons.append("DBSCAN identified an unusual transaction pattern.")
        if text_probability is not None and text_probability >= self.threshold:
            reasons.append("Naive Bayes identified suspicious transaction text.")

        return {
            "logistic_regression_probability": logistic_probability,
            "decision_tree_probability": tree_probability,
            "kmeans_cluster": kmeans_cluster,
            "cluster_fraud_rate": cluster_fraud_rate,
            "dbscan_anomaly": is_anomaly,
            "text_fraud_probability": text_probability,
            "suspicious": bool(reasons),
            "reasons": reasons,
        }

    @staticmethod
    def _fraud_probability(model: Any, features: Any) -> float:
        return FraudScorer._fraud_probabilities(model, features)[0]

    @staticmethod
    def _fraud_probabilities(model: Any, features: Any) -> list[float]:
        fraud_column = list(model.classes_).index(1)
        return [float(probability) for probability in model.predict_proba(features)[:, fraud_column]]
