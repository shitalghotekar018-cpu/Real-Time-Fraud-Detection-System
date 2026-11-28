from pydantic import BaseModel, ConfigDict, Field


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    distance_from_home: float = Field(ge=0)
    previous_chargebacks: int = Field(ge=0)
    merchant_category: str = Field(min_length=1, max_length=80)
    payment_method: str = Field(min_length=1, max_length=40)
    description: str = Field(default="", max_length=500)


class TrainingTransaction(Transaction):
    is_fraud: bool


class TrainingRequest(BaseModel):
    transactions: list[TrainingTransaction] = Field(min_length=4)


class ScoreResponse(BaseModel):
    logistic_regression_probability: float
    decision_tree_probability: float
    kmeans_cluster: int
    cluster_fraud_rate: float
    dbscan_anomaly: bool
    text_fraud_probability: float | None
    suspicious: bool
    reasons: list[str]


class TrainingResponse(BaseModel):
    transactions_used: int
    text_model_enabled: bool
