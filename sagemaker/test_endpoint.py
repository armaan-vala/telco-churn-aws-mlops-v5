import json
import boto3

def test_sagemaker_endpoint(endpoint_name="telco-churn-endpoint", region="us-east-1"):
    client = boto3.client("sagemaker-runtime", region_name=region)
    
    test_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85
    }
    
    print("=" * 60)
    print(f"📡 Testing SageMaker Endpoint: {endpoint_name}")
    print("=" * 60)
    print("Sending payload:")
    print(json.dumps(test_customer, indent=2))
    
    response = client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(test_customer)
    )
    
    result = json.loads(response["Body"].read().decode())
    print("\n" + "=" * 60)
    print("🎯 Prediction Response from AWS SageMaker:")
    print("=" * 60)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    test_sagemaker_endpoint()
