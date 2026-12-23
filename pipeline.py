"""
DeliveryIQ Starter (Class 5 TA Sprint) - File 1 of 4: pipeline.py
=================================================================
Builds the leak-free preprocessing + classifier Pipeline.
Adds the checkout-safe feature estimated_total_mins.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
    "estimated_total_mins",
]
NUMERIC_FEATURES = ["distance_km", "item_count", "estimated_prep_mins", "estimated_total_mins"]
CATEGORICAL_FEATURES = ["is_rainy", "is_peak_hour"]
# Never used as inputs: order_id is an identifier; the other two are only known after checkout.
REJECTED_COLUMNS = ["order_id", "actual_prep_mins", "delivery_mins"]
TARGET_COL = "is_late"


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with checkout-safe derived features."""
    out = df.copy()
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2 * out["distance_km"]
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap imputation, scaling, one-hot encoding and a classifier in one leak-free Pipeline."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
