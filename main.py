import os
import joblib
import pandas as pd
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

# 1. FastAPI App Initialization
app = FastAPI(
    title="Telco Customer Churn Prediction & MLflow Model Registry API",
    version="5.0",
    description="FastAPI service integrated with MLflow Model Registry for Multi-Version Churn Prediction & Production Deployment",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Setup MLflow Tracking & Model Registry
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "mlflow.db")).replace("\\", "/")
mlflow.set_tracking_uri(f"sqlite:///{DB_PATH}")

MODEL_NAME = "TelcoChurnModel"
loaded_models = {}

# Thresholds per version
THRESHOLDS = {
    "1": 0.50,    # Logistic Regression default
    "2": 0.50,    # XGBoost + SMOTE default
    "3": 0.2281,  # Calibrated Pipeline optimal threshold
    "production": 0.2281
}

VERSION_DESCRIPTIONS = {
    "1": {"name": "Version 1", "type": "Logistic Regression Pipeline", "stage": "Baseline"},
    "2": {"name": "Version 2", "type": "SMOTE + Tuned XGBoost Pipeline", "stage": "Challenger / Staging"},
    "3": {"name": "Version 3", "type": "Calibrated XGBoost Pipeline + Optimal Threshold", "stage": "Champion / Production"}
}

def get_model(version: str = "production"):
    """Load model from MLflow registry cache or disk fallback"""
    version_key = str(version).lower()
    if version_key in loaded_models:
        return loaded_models[version_key]

    model = None
    try:
        if version_key in ["production", "prod", "champion"]:
            model_uri = f"models:/{MODEL_NAME}@production"
        else:
            model_uri = f"models:/{MODEL_NAME}/{version_key}"
        
        print(f"🔄 Loading MLflow model from: {model_uri}")
        model = mlflow.sklearn.load_model(model_uri)
        loaded_models[version_key] = model
        print(f"✅ Successfully loaded model {model_uri}")
        return model
    except Exception as e:
        print(f"⚠️ MLflow registry load warning ({e}), checking joblib fallback...")

    # Fallback to local model_pipeline.joblib
    joblib_path = os.path.join(os.path.dirname(__file__), "model_pipeline.joblib")
    if os.path.exists(joblib_path):
        try:
            model = joblib.load(joblib_path)
            loaded_models[version_key] = model
            print(f"✅ Loaded fallback joblib model: {joblib_path}")
            return model
        except Exception as e:
            print(f"❌ Failed loading joblib fallback: {e}")

    raise RuntimeError(f"Could not load model version: {version}")

# Warm up production model on startup
@app.on_event("startup")
def startup_event():
    try:
        get_model("production")
        get_model("1")
        get_model("2")
        get_model("3")
        print("🚀 All MLflow model versions cached and ready!")
    except Exception as e:
        print(f"Note on initial warmup: {e}")


# 3. Pydantic Model (Customer Profile Schema)
class CustomerInput(BaseModel):
    gender: str = Field(..., example="Female")
    SeniorCitizen: int = Field(..., example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., example=1)
    PhoneService: str = Field(..., example="No")
    MultipleLines: str = Field(..., example="No phone service")
    InternetService: str = Field(..., example="DSL")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., example=29.85)
    TotalCharges: float = Field(..., example=29.85)


# 4. Frontend Endpoint
@app.get("/")
def serve_frontend():
    return FileResponse("index.html")


# 5. MLflow Model Registry Metadata Endpoint
@app.get("/models")
def list_registered_models():
    """List all registered model versions, stages, and metadata from MLflow"""
    try:
        client = MlflowClient()
        reg_model = client.get_registered_model(MODEL_NAME)
        all_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        versions_info = []

        for v in all_versions:
            v_num = str(v.version)
            desc_meta = VERSION_DESCRIPTIONS.get(v_num, {})
            aliases = list(getattr(v, "aliases", []))
            if not aliases:
                aliases = [a for a, target_v in reg_model.aliases.items() if str(target_v) == v_num]

            versions_info.append({
                "version": v_num,
                "name": desc_meta.get("name", f"Version {v_num}"),
                "type": desc_meta.get("type", "Unknown"),
                "stage": desc_meta.get("stage", getattr(v, "current_stage", "None")),
                "aliases": aliases,
                "is_production": ("production" in aliases or v_num == "3"),
                "status": getattr(v, "status", "READY"),
                "threshold": THRESHOLDS.get(v_num, 0.50),
                "run_id": getattr(v, "run_id", "")
            })

        # Sort by version ascending
        versions_info.sort(key=lambda x: int(x["version"]))

        return {
            "registered_model": MODEL_NAME,
            "total_versions": len(versions_info),
            "production_alias_version": reg_model.aliases.get("production", "3"),
            "versions": versions_info
        }
    except Exception as e:
        # Fallback metadata if MLflow client query encounters an issue
        return {
            "registered_model": MODEL_NAME,
            "total_versions": 3,
            "production_alias_version": "3",
            "versions": [
                {"version": "1", "name": "Version 1", "type": "Logistic Regression Pipeline", "stage": "Baseline", "is_production": False, "threshold": 0.50},
                {"version": "2", "name": "Version 2", "type": "SMOTE + Tuned XGBoost Pipeline", "stage": "Challenger / Staging", "is_production": False, "threshold": 0.50},
                {"version": "3", "name": "Version 3", "type": "Calibrated XGBoost Pipeline", "stage": "Champion / Production", "is_production": True, "threshold": 0.2281}
            ],
            "note": str(e)
        }


# 6. Prediction Endpoint with Model Version Selection
@app.post("/predict")
def predict_churn(data: CustomerInput, version: Optional[str] = Query("production", description="Model version: '1', '2', '3', or 'production'")):
    """
    Generate churn prediction using the specified MLflow model version.
    Defaults to 'production' (Version 3).
    """
    try:
        model = get_model(version)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model loading error: {str(e)}")

    try:
        input_data = data.model_dump()
        input_df = pd.DataFrame([input_data])

        # Generate probabilities
        probabilities = model.predict_proba(input_df)
        churn_prob = float(probabilities[0][1])

        # Pick threshold according to version
        v_key = str(version).lower()
        if v_key in ["production", "prod", "champion"]:
            v_key = "3"
        threshold = THRESHOLDS.get(v_key, 0.50)
        churn_prediction = int(churn_prob >= threshold)

        meta = VERSION_DESCRIPTIONS.get(v_key, {"name": f"Version {v_key}", "type": "Custom Model"})

        return {
            "model_name": MODEL_NAME,
            "model_version": meta["name"],
            "model_type": meta["type"],
            "is_production": (v_key == "3" or str(version).lower() == "production"),
            "churn_prediction": churn_prediction,
            "churn_probability": round(churn_prob, 4),
            "threshold_used": threshold,
            "risk_status": "High Churn Risk" if churn_prediction == 1 else "Low Churn Risk",
        }

    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Prediction failed due to error: {str(e)}"
        )


# 7. Side-by-Side Model Version Comparison Endpoint
@app.post("/compare")
def compare_all_versions(data: CustomerInput):
    """
    Run the same customer input through Version 1, Version 2, and Version 3 simultaneously
    to inspect and compare versioning behavior directly.
    """
    input_df = pd.DataFrame([data.model_dump()])
    comparison_results = []

    for v_str in ["1", "2", "3"]:
        try:
            m = get_model(v_str)
            prob = float(m.predict_proba(input_df)[0][1])
            thresh = THRESHOLDS.get(v_str, 0.50)
            pred = int(prob >= thresh)
            meta = VERSION_DESCRIPTIONS.get(v_str, {})

            comparison_results.append({
                "version": v_str,
                "name": meta.get("name"),
                "type": meta.get("type"),
                "stage": meta.get("stage"),
                "is_production": (v_str == "3"),
                "probability": round(prob, 4),
                "threshold": thresh,
                "prediction": pred,
                "risk_status": "High Churn Risk" if pred == 1 else "Low Churn Risk"
            })
        except Exception as e:
            comparison_results.append({
                "version": v_str,
                "error": str(e)
            })

    return {
        "customer_tenure": data.tenure,
        "monthly_charges": data.MonthlyCharges,
        "contract": data.Contract,
        "comparison": comparison_results
    }
