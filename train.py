from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "DataCoSupplyChainDataset.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

print("=" * 75)
print("SUPPLY CHAIN RESILIENCE - LATE DELIVERY RISK PREDICTION")
print("=" * 75)

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

print("\n[1/7] Loading dataset...")

df = pd.read_csv(
    DATA_PATH,
    encoding="latin1",
    low_memory=False
)

print(f"Dataset shape: {df.shape}")

TARGET = "Late_delivery_risk"

# ---------------------------------------------------------
# 2. FEATURE SELECTION
# ---------------------------------------------------------

print("\n[2/7] Selecting pre-fulfillment features...")

# We intentionally exclude obvious leakage variables:
# Days for shipping (real)
# Delivery Status
# Order Status
# shipping date (DateOrders)

numeric_features = [
    "Days for shipment (scheduled)",
    "Sales per customer",
    "Order Item Discount",
    "Order Item Discount Rate",
    "Order Item Product Price",
    "Order Item Profit Ratio",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Product Price",
    "Latitude",
    "Longitude",
]

categorical_features = [
    "Type",
    "Category Name",
    "Customer Segment",
    "Department Name",
    "Market",
    "Order Region",
    "Shipping Mode",
]

# Add date-derived features
order_datetime = pd.to_datetime(
    df["order date (DateOrders)"],
    errors="coerce"
)

df["order_month"] = order_datetime.dt.month
df["order_dayofweek"] = order_datetime.dt.dayofweek
df["order_hour"] = order_datetime.dt.hour

numeric_features += [
    "order_month",
    "order_dayofweek",
    "order_hour",
]

features = numeric_features + categorical_features

X = df[features].copy()
y = df[TARGET].astype(int)

print(f"Predictor count: {len(features)}")
print("\nTarget distribution:")
print(y.value_counts())
print(f"\nLate-delivery percentage: {y.mean() * 100:.2f}%")

# ---------------------------------------------------------
# 3. TRAIN/TEST SPLIT
# ---------------------------------------------------------

print("\n[3/7] Creating grouped train/test split...")

groups = df["Order Id"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=RANDOM_STATE
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print(f"Training records: {len(X_train):,}")
print(f"Testing records: {len(X_test):,}")

# ---------------------------------------------------------
# 4. PREPROCESSING
# ---------------------------------------------------------

print("\n[4/7] Preprocessing features...")

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler(with_mean=False)
        ),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        ),
    ]
)

X_train_t = preprocessor.fit_transform(X_train)
X_test_t = preprocessor.transform(X_test)

print(
    "Transformed feature count:",
    X_train_t.shape[1]
)

# ---------------------------------------------------------
# 5. MODELS
# ---------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),
}

print("\n[5/7] Training models...")

results = []
roc_results = {}
trained_models = {}

for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    model.fit(
        X_train_t,
        y_train
    )

    predictions = model.predict(
        X_test_t
    )

    probabilities = model.predict_proba(
        X_test_t
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    results.append(
        {
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC_AUC": auc,
        }
    )

    trained_models[model_name] = model

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    roc_results[model_name] = (
        fpr,
        tpr,
        auc
    )

# ---------------------------------------------------------
# RESULTS TABLE
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "ROC_AUC",
    ascending=False
).reset_index(drop=True)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 75)
print("MODEL PERFORMANCE RESULTS")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

best_model_name = results_df.loc[0, "Model"]
best_model = trained_models[best_model_name]

best_predictions = best_model.predict(
    X_test_t
)

print(f"\nBEST MODEL: {best_model_name}")
print(
    f"BEST ROC-AUC: "
    f"{results_df.loc[0, 'ROC_AUC']:.4f}"
)

# ---------------------------------------------------------
# 6. ROC CURVE
# ---------------------------------------------------------

print("\n[6/7] Creating figures...")

plt.figure(figsize=(8, 6))

for model_name, (
    fpr,
    tpr,
    auc
) in roc_results.items():

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC={auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(
    "ROC Curves for Late Delivery Risk Prediction"
)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------

cm = confusion_matrix(
    y_test,
    best_predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "On Time",
        "Late"
    ]
)

display.plot(
    values_format="d"
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------------------------

feature_names = (
    preprocessor.get_feature_names_out()
)

if hasattr(
    best_model,
    "feature_importances_"
):

    importances = (
        best_model.feature_importances_
    )

else:

    importances = np.abs(
        best_model.coef_[0]
    )

importance_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": importances
    }
)

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

top_features = (
    importance_df
    .head(20)
    .sort_values("Importance")
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Feature Importance")
plt.title(
    f"Top Predictive Features - {best_model_name}"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

# ---------------------------------------------------------
# 7. SAVE MODEL + METADATA
# ---------------------------------------------------------

print("\n[7/7] Saving model and experiment metadata...")

joblib.dump(
    {
        "preprocessor": preprocessor,
        "model": best_model,
        "features": features,
        "model_name": best_model_name,
        "target": TARGET,
    },
    MODEL_DIR / "best_model.joblib"
)

metadata = {
    "research_topic":
        "Machine Learning-Based Late Delivery Risk Prediction "
        "for Supply Chain Resilience",

    "dataset_rows":
        int(len(df)),

    "dataset_columns":
        int(df.shape[1]),

    "training_rows":
        int(len(X_train)),

    "testing_rows":
        int(len(X_test)),

    "target":
        TARGET,

    "models":
        list(models.keys()),

    "best_model":
        best_model_name,

    "best_roc_auc":
        float(
            results_df.loc[
                0,
                "ROC_AUC"
            ]
        ),

    "excluded_leakage_variables": [
        "Days for shipping (real)",
        "Delivery Status",
        "Order Status",
        "shipping date (DateOrders)",
    ],
}

with open(
    OUTPUT_DIR / "experiment_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=2
    )

print("\n" + "=" * 75)
print("EXPERIMENT COMPLETE")
print("=" * 75)

print("\nGenerated files:")

for file in sorted(
    OUTPUT_DIR.iterdir()
):

    print(
        f" - {file.name}"
    )

print(
    " - models/best_model.joblib"
)

print("\nDone.")