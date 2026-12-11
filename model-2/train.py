"""
Model 2 Training Script - Telco Customer Churn
Imbalance Handling (SMOTE) + Gradient Boosting (XGBoost) with MLflow Tracking
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import mlflow
import mlflow.sklearn

def train_model_v2():
    print("=" * 60)
    print("🚀 Running Model 2 (SMOTE + Tuned XGBoost Pipeline)...")
    print("=" * 60)

    # Set tracking URI to local SQLite database for full Model Registry support
    db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mlflow.db")).replace("\\", "/")
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment("Telco-Customer-Churn")

    # 1. Load Dataset
    data_path = os.path.join(os.path.dirname(__file__), "v2-WA_Fn-UseC_-Telco-Customer-Churn.csv")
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

    with mlflow.start_run(run_name="Model_v2_XGBoost_SMOTE") as run:
        # Build end-to-end imblearn pipeline with SMOTE and tuned XGBoost
        # Tuned parameters derived from GridSearchCV/RandomizedSearchCV in notebook 2
        pipeline_xgb = ImbPipeline(steps=[
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=42)),
            ('classifier', XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss'
            ))
        ])

        pipeline_xgb.fit(X_train, y_train)

        y_pred = pipeline_xgb.predict(X_test)
        y_prob = pipeline_xgb.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        print(f"✅ Model 2 (SMOTE + XGBoost) Evaluation:")
        print(f"   Accuracy:  {acc:.4f}")
        print(f"   Precision: {prec:.4f}")
        print(f"   Recall:    {rec:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {roc_auc:.4f}")

        # Log parameters
        mlflow.log_param("model_version", "v2")
        mlflow.log_param("model_type", "XGBoost_SMOTE")
        mlflow.log_param("dataset", "v2-WA_Fn-UseC_-Telco-Customer-Churn.csv")
        mlflow.log_param("imbalance_technique", "SMOTE")
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("learning_rate", 0.05)
        mlflow.log_param("max_depth", 4)
        mlflow.log_param("subsample", 0.8)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("roc_auc", roc_auc)

        # Log & Register Model as Version 2
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline_xgb,
            artifact_path="model",
            registered_model_name="TelcoChurnModel",
            serialization_format="cloudpickle"
        )
        print(f"📦 Registered in MLflow Model Registry as 'TelcoChurnModel' (Version 2)")
        print(f"   Model URI: {model_info.model_uri}")
        return model_info

if __name__ == "__main__":
    train_model_v2()
