"""
Model 1 Training Script - Telco Customer Churn
Baseline, Logistic Regression, and Random Forest Models with MLflow Tracking
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import mlflow
import mlflow.sklearn

def train_model_v1():
    print("=" * 60)
    print("🚀 Running Model 1 (Baseline & Classical ML Pipeline)...")
    print("=" * 60)

    # Set tracking URI to local SQLite database for full Model Registry support
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mlflow.db")).replace("\\", "/")
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("Telco-Customer-Churn")

    # 1. Load Dataset
    data_path = os.path.join(os.path.dirname(__file__), "v1-WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {data_path} with shape {df.shape}")

    # Data Cleaning
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges']).reset_index(drop=True)
    df = df.drop(columns=['customerID'])
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    # Train/Test Split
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

    with mlflow.start_run(run_name="Model_v1_LogisticRegression") as run:
        # Build end-to-end scikit-learn pipeline
        pipeline_lr = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000))
        ])

        pipeline_lr.fit(X_train, y_train)

        y_pred = pipeline_lr.predict(X_test)
        y_prob = pipeline_lr.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        print(f"✅ Model 1 (Logistic Regression) Evaluation:")
        print(f"   Accuracy:  {acc:.4f}")
        print(f"   Precision: {prec:.4f}")
        print(f"   Recall:    {rec:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {roc_auc:.4f}")

        # Log parameters
        mlflow.log_param("model_version", "v1")
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("dataset", "v1-WA_Fn-UseC_-Telco-Customer-Churn.csv")
        mlflow.log_param("scaler", "StandardScaler")
        mlflow.log_param("encoder", "OneHotEncoder")

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        # Log & Register Model as Version 1
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline_lr,
            artifact_path="model",
            registered_model_name="TelcoChurnModel",
            serialization_format="cloudpickle"
        )
        print(f"📦 Registered in MLflow Model Registry as 'TelcoChurnModel' (Version 1)")
        print(f"   Model URI: {model_info.model_uri}")
        return model_info

if __name__ == "__main__":
    train_model_v1()
