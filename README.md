# Telco Customer Churn Prediction — MLOps & AWS Serverless Deployment

Production-ready customer churn prediction system featuring **3-stage MLflow Model Registry lineage** and a **100% serverless AWS inference pipeline** powered by **Amazon SageMaker**, **AWS Lambda**, **API Gateway**, and **Amazon S3**.

---

## 1. Model Registry & Experiment Lineage (`TelcoChurnModel`)

All model iterations were tracked in **MLflow** (`mlflow.db`) and versioned inside the **TelcoChurnModel** registry to systematically address class imbalance and maximize churn recall:

| Registry Version | Pipeline & Technique | Alias / Stage | Recall | Precision | F1-Score | ROC-AUC | Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Version 1** | `StandardScaler` + `OneHotEncoder` + `LogisticRegression` | Baseline | 0.56 | 0.64 | 0.60 | 0.83 | 0.80 |
| **Version 2** | `SMOTE` + Tuned `XGBClassifier` | Challenger | 0.68 | 0.56 | 0.61 | 0.83 | 0.77 |
| **Version 3** | `SMOTE` + `XGBClassifier` + `CalibratedClassifierCV` + Optimal Threshold | **`@champion` `@production`** | **0.74** | 0.51 | 0.60 | 0.81 | 0.74 |

> **Why Version 3 was promoted to `@production`:** In customer churn, missing an actual churner (False Negative) is far costlier than a retention offer (False Positive). By combining **SMOTE**, **Platt probability calibration** (`Brier Score: 0.15`), and **threshold optimization** (`0.2565` in the SageMaker build), Version 3 lifted churn **Recall from 56% → 74%**.

### MLflow Model Registry (`TelcoChurnModel`)
![MLflow Model Registry Versions and Production Aliases](readme-images/1.png)

### Experiment Metrics Comparison (`v1` → `v2` → `v3`)
![MLflow Experiment Metrics Comparison Charts](readme-images/2.png)

---

## 2. AWS Serverless Deployment Architecture

The `@production` Champion model (Version 3) is deployed on AWS using a fully serverless, zero-idle-cost architecture:

```mermaid
flowchart LR
    A["Frontend (index.html)"] --> B["API Gateway (Public URL)"]
    B --> C["AWS Lambda (telco-churn-api)"]
    C --> D["AWS SageMaker (telco-churn-endpoint)"]
    E["Amazon S3 (model.tar.gz)"] --> D
```

### Architecture Flow
1. **Frontend Serving (`GET /`):** API Gateway routes requests to **AWS Lambda** (`telco-churn-api`, Python 3.12), which serves the clean production UI (`index.html`).
2. **Inference Request (`POST /predict`):** Form inputs are sent as JSON through **API Gateway** to **AWS Lambda**, which invokes the private SageMaker endpoint using `boto3` (`sagemaker-runtime`).
3. **ML Scoring (`telco-churn-endpoint`):** **AWS SageMaker Serverless Inference** (`2 GB` memory, max concurrency `5`) loads `model.tar.gz` (`model_pipeline.joblib`, `threshold.json`, and `inference.py`) from **Amazon S3** and returns calibrated churn probability + risk classification.
4. **Cost & Security:** Serverless compute scales to zero when idle (`₹0` idle cost), protected by least-privilege IAM roles (`TelcoChurnLambdaRole`, `SageMakerExecutionRole`) and **AWS Budgets** cost alerts.

---

## 3. How to Run

### Live Demo (AWS Serverless)
Open the live production portal directly in your browser:
- **Live URL:** `https://yyj30gqll9.execute-api.us-east-1.amazonaws.com`

---

### Run Locally (FastAPI + MLflow)

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Train & Register All 3 Model Versions in MLflow:**
   ```bash
   python run_all_models.py
   ```

3. **Start the Web App & Prediction API:**
   ```bash
   uvicorn main:app --reload
   ```
   Open **`http://127.0.0.1:8000`** in your browser.

4. **Launch MLflow Model Registry UI:**
   ```bash
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
   Open **`http://127.0.0.1:5000`** ➔ Switch top-left toggle to **Model training** ➔ Open **Model registry** ➔ **`TelcoChurnModel`**.

5. **Run Endpoint Verification Script:**
   ```bash
   python test_api.py
   ```

---

### Package for AWS Deployment (SageMaker + Lambda)
1. **Export & Package Model for SageMaker (`Python 3.9` / `numpy==1.24.1` / `scikit-learn==1.2.1`):**
   ```bash
   python sagemaker/export_sm_model.py
   python sagemaker/package_model.py
   ```
2. **Package AWS Lambda Function + Frontend:**
   ```bash
   python lambda/package_lambda.py
   ```
3. Upload `sagemaker/model.tar.gz` and `lambda/lambda_function.zip` to S3 (`telco-churn-armaan-1`), deploy the SageMaker Serverless endpoint (`sagemaker/deploy_endpoint.py` or AWS CLI), and connect via AWS Lambda + API Gateway.
