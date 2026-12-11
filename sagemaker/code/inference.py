import os
import json
import joblib
import pandas as pd

DEFAULT_THRESHOLD = 0.2281


def model_fn(model_dir):
    """
    SageMaker loads the trained model and optimal threshold from model_dir.
    """
    model_path = os.path.join(model_dir, "model_pipeline.joblib")
    if not os.path.exists(model_path):
        for file in os.listdir(model_dir):
            if file.endswith(".joblib"):
                model_path = os.path.join(model_dir, file)
                break

    threshold = DEFAULT_THRESHOLD
    meta_path = os.path.join(model_dir, "threshold.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            threshold = float(json.load(f).get("optimal_threshold", DEFAULT_THRESHOLD))

    print(f"Loading model from: {model_path} (threshold={threshold})")
    model = joblib.load(model_path)
    return {"model": model, "threshold": threshold}


def input_fn(request_body, request_content_type):
    """
    Deserializes incoming JSON into a pandas DataFrame.
    """
    if request_content_type == "application/json":
        data = json.loads(request_body)
        if isinstance(data, dict):
            return pd.DataFrame([data])
        elif isinstance(data, list):
            return pd.DataFrame(data)
        else:
            raise ValueError("Input JSON must be an object or list of objects")
    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, model_bundle):
    """
    Applies the calibrated model pipeline and optimal threshold.
    """
    model = model_bundle["model"]
    threshold = model_bundle["threshold"]

    probabilities = model.predict_proba(input_data)
    churn_probs = probabilities[:, 1].tolist()

    results = []
    for prob in churn_probs:
        is_churn = int(prob >= threshold)
        results.append({
            "churn_prediction": is_churn,
            "churn_probability": round(float(prob), 4),
            "threshold_used": threshold,
            "risk_status": "High Churn Risk" if is_churn == 1 else "Low Churn Risk",
            "model_version": "Version 3 (Calibrated XGBoost - AWS SageMaker)",
        })

    return results


def output_fn(prediction, accept):
    """
    Serializes prediction output to JSON.
    """
    if accept == "application/json" or accept == "*/*":
        return json.dumps(prediction), "application/json"
    raise ValueError(f"Unsupported accept type: {accept}")
