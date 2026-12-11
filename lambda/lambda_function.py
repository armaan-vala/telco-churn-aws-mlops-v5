import os
import json
import base64
import boto3

REGION = os.environ.get("AWS_REGION", "us-east-1")
ENDPOINT_NAME = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "telco-churn-endpoint")

sm_runtime = boto3.client("sagemaker-runtime", region_name=REGION)

HTML_PATH = os.path.join(os.path.dirname(__file__), "index.html")
with open(HTML_PATH, "r", encoding="utf-8") as f:
    INDEX_HTML = f.read()

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
}


def json_response(status_code, payload):
    return {
        "statusCode": status_code,
        "headers": {**CORS_HEADERS, "Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def html_response(html_body):
    return {
        "statusCode": 200,
        "headers": {**CORS_HEADERS, "Content-Type": "text/html; charset=utf-8"},
        "body": html_body,
    }


def parse_body(event):
    raw_body = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw_body = base64.b64decode(raw_body).decode("utf-8")
    return json.loads(raw_body)


def invoke_sagemaker(customer_payload):
    response = sm_runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(customer_payload),
    )
    raw = response["Body"].read().decode("utf-8")
    parsed = json.loads(raw)
    return parsed[0] if isinstance(parsed, list) else parsed


def lambda_handler(event, context):
    http_ctx = event.get("requestContext", {}).get("http", {})
    method = http_ctx.get("method") or event.get("httpMethod", "GET")
    path = http_ctx.get("path") or event.get("rawPath") or event.get("path", "/")

    if method == "OPTIONS":
        return {"statusCode": 200, "headers": CORS_HEADERS, "body": ""}

    if method == "GET" and path in ["/", ""]:
        return html_response(INDEX_HTML)

    if method == "GET" and path == "/models":
        return json_response(200, {
            "registered_model": "TelcoChurnModel",
            "sagemaker_endpoint": ENDPOINT_NAME,
            "versions": [
                {
                    "version": "3",
                    "name": "Version 3 (AWS SageMaker)",
                    "type": "Calibrated XGBoost Pipeline",
                    "stage": "Champion / Production",
                    "is_production": True,
                }
            ],
        })

    if method == "POST" and path == "/predict":
        try:
            payload = parse_body(event)
            query = event.get("queryStringParameters") or {}
            version = str(query.get("version", "production")).lower()

            if version in ["1", "2"]:
                return json_response(400, {
                    "detail": f"Version {version} is local-only. Select 'v3 (@production)' which is deployed live on AWS SageMaker."
                })

            pred = invoke_sagemaker(payload)
            return json_response(200, {
                "model_name": "TelcoChurnModel",
                "model_version": pred.get("model_version", "Version 3 (Calibrated XGBoost - AWS SageMaker)"),
                "model_type": "Calibrated XGBoost Pipeline",
                "is_production": True,
                "churn_prediction": pred["churn_prediction"],
                "churn_probability": pred["churn_probability"],
                "threshold_used": pred["threshold_used"],
                "risk_status": pred["risk_status"],
            })
        except Exception as e:
            return json_response(500, {"detail": f"SageMaker invocation error: {str(e)}"})

    if method == "POST" and path == "/compare":
        try:
            payload = parse_body(event)
            pred = invoke_sagemaker(payload)
            return json_response(200, {
                "comparison": [
                    {
                        "version": "3",
                        "name": "Version 3 (AWS SageMaker)",
                        "type": "Calibrated XGBoost Pipeline",
                        "stage": "Production",
                        "is_production": True,
                        "probability": pred["churn_probability"],
                        "threshold": pred["threshold_used"],
                        "prediction": pred["churn_prediction"],
                        "risk_status": pred["risk_status"],
                    }
                ]
            })
        except Exception as e:
            return json_response(500, {"detail": f"SageMaker comparison error: {str(e)}"})

    return json_response(404, {"detail": f"Route not found: {method} {path}"})
