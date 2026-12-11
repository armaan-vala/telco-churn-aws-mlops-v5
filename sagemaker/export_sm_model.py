"""
Exports Model 3 inside the Python 3.9 / scikit-learn 1.2.1 / numpy 1.24.1 environment
to match the AWS SageMaker sagemaker-scikit-learn:1.2-1-cpu-py3 container exactly.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_recall_curve, f1_score, roc_auc_score


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)
    data_path = os.path.join(root_dir, "model-3", "v3-WA_Fn-UseC_-Telco-Customer-Churn.csv")

    df = pd.read_csv(data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
        ]
    )

    base_pipeline = ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", XGBClassifier(random_state=42, eval_metric="logloss")),
    ])

    X_train_sub, X_calib, y_train_sub, y_calib = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    base_pipeline.fit(X_train_sub, y_train_sub)

    calibrated_model = CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv="prefit",
    )
    calibrated_model.fit(X_calib, y_calib)

    y_prob = calibrated_model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = int(np.argmax(f1_scores))
    optimal_threshold = float(thresholds[min(best_idx, len(thresholds) - 1)])

    y_pred_opt = (y_prob >= optimal_threshold).astype(int)
    print(f"Optimal Threshold: {optimal_threshold:.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred_opt):.4f} | ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    model_out = os.path.join(current_dir, "model_pipeline_sm.joblib")
    joblib.dump(calibrated_model, model_out)
    print(f"Saved SageMaker-compatible model to: {model_out}")

    thresh_out = os.path.join(current_dir, "threshold.json")
    with open(thresh_out, "w") as f:
        json.dump({"optimal_threshold": round(optimal_threshold, 4)}, f)
    print(f"Saved threshold metadata to: {thresh_out}")


if __name__ == "__main__":
    main()
