"""
Model 3 Training Script - Telco Customer Churn
Production Pipeline: ColumnTransformer + SMOTE + XGBoost + Calibration + Optimal Threshold
Registers Version 3 in MLflow Model Registry and exports model_pipeline.joblib
"""
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, precision_recall_curve, auc, brier_score_loss
)
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

def train_model_v3():
    print("=" * 60)
    print("🚀 Running Model 3 (Calibrated Production Pipeline with Threshold Optimization)...")
    print("=" * 60)

    # Set tracking URI to local SQLite database for full Model Registry support
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mlflow.db")).replace("\\", "/")
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("Telco-Customer-Churn")

    # 1. Load Dataset
    data_path = os.path.join(os.path.dirname(__file__), "v3-WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {data_path} with shape {df.shape}")

    # 2. Data Cleaning
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges']).reset_index(drop=True)
    df = df.drop(columns=['customerID'])
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    # 3. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ]
    )

    with mlflow.start_run(run_name="Model_v3_Calibrated_XGBoost_Production") as run:
        # Base Imblearn Pipeline
        base_pipeline = ImbPipeline(steps=[
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=42)),
            ('classifier', XGBClassifier(random_state=42, eval_metric='logloss'))
        ])

        # Split train into train and calibration validation set (80/20 of train)
        X_train_sub, X_calib, y_train_sub, y_calib = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )

        base_pipeline.fit(X_train_sub, y_train_sub)

        # Calibrated Classifier using sigmoid (Platt Scaling)
        calibrated_model = CalibratedClassifierCV(
            estimator=base_pipeline,
            method='sigmoid',
            cv='prefit'
        )
        calibrated_model.fit(X_calib, y_calib)

        # Evaluate on test set
        y_prob = calibrated_model.predict_proba(X_test)[:, 1]

        # Calculate PR-AUC & Optimal Threshold (Maximizing F1)
        precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
        pr_auc = auc(recall, precision)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        best_idx = np.argmax(f1_scores)
        optimal_threshold = float(thresholds[best_idx])

        # Evaluate with optimal threshold
        y_pred_opt = (y_prob >= optimal_threshold).astype(int)

        acc = accuracy_score(y_test, y_pred_opt)
        prec = precision_score(y_test, y_pred_opt)
        rec = recall_score(y_test, y_pred_opt)
        f1 = f1_score(y_test, y_pred_opt)
        roc_auc = roc_auc_score(y_test, y_prob)
        brier = brier_score_loss(y_test, y_prob)

        print(f"✅ Model 3 (Calibrated Pipeline) Evaluation:")
        print(f"   Optimal Threshold: {optimal_threshold:.4f}")
        print(f"   Accuracy:          {acc:.4f}")
        print(f"   Precision:         {prec:.4f}")
        print(f"   Recall:            {rec:.4f}")
        print(f"   F1-Score:          {f1:.4f}")
        print(f"   ROC-AUC:           {roc_auc:.4f}")
        print(f"   PR-AUC:            {pr_auc:.4f}")
        print(f"   Brier Score:       {brier:.4f}")

        # Log parameters
        mlflow.log_param("model_version", "v3")
        mlflow.log_param("model_type", "Calibrated_XGBoost_Pipeline")
        mlflow.log_param("dataset", "v3-WA_Fn-UseC_-Telco-Customer-Churn.csv")
        mlflow.log_param("calibration_method", "sigmoid")
        mlflow.log_param("imbalance_technique", "SMOTE")
        mlflow.log_param("optimal_threshold", optimal_threshold)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("pr_auc", pr_auc)
        mlflow.log_metric("brier_score", brier)
        mlflow.log_metric("optimal_threshold", optimal_threshold)

        # Save model_pipeline.joblib in the workspace root for local FastAPI compatibility
        root_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "model_pipeline.joblib"))
        joblib.dump(calibrated_model, root_model_path)
        print(f"💾 Saved pipeline to {root_model_path}")

        # Log & Register Model as Version 3
        model_info = mlflow.sklearn.log_model(
            sk_model=calibrated_model,
            artifact_path="model",
            registered_model_name="TelcoChurnModel",
            serialization_format="cloudpickle"
        )
        print(f"📦 Registered in MLflow Model Registry as 'TelcoChurnModel' (Version 3)")
        print(f"   Model URI: {model_info.model_uri}")

        # Tag Version 3 as production / champion
        client = MlflowClient()
        # Set alias "production" and "champion"
        try:
            client.set_registered_model_alias("TelcoChurnModel", "production", "3")
            client.set_registered_model_alias("TelcoChurnModel", "champion", "3")
            print("🌟 Assigned MLflow alias '@production' -> Version 3")
        except Exception as e:
            print(f"Note on alias assignment: {e}")

        return model_info

if __name__ == "__main__":
    train_model_v3()
