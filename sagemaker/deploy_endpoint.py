import sys
import os
import time
import boto3

"""
Telco Churn Prediction - SageMaker Serverless Endpoint Deployer
Deploys model.tar.gz from S3 into an AWS SageMaker Serverless Endpoint.
"""

def deploy_serverless_endpoint(bucket_name, role_arn, region="us-east-1"):
    print("=" * 70)
    print("🚀 TELCO CHURN PREDICTION: SAGEMAKER SERVERLESS DEPLOYMENT")
    print("=" * 70)
    
    s3_client = boto3.client("s3", region_name=region)
    sm_client = boto3.client("sagemaker", region_name=region)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    tar_path = os.path.join(current_dir, "model.tar.gz")
    
    if not os.path.exists(tar_path):
        print(f"❌ {tar_path} not found! Please run 'python package_model.py' first.")
        return

    # 1. Upload model.tar.gz to S3
    s3_key = "models/telco-churn/model.tar.gz"
    s3_uri = f"s3://{bucket_name}/{s3_key}"
    print(f"\n[Step 1/4] Uploading {tar_path} to {s3_uri}...")
    s3_client.upload_file(tar_path, bucket_name, s3_key)
    print("✅ Model uploaded to S3 successfully!")

    # 2. Get Scikit-Learn Inference Container URI
    # AWS maintained Scikit-Learn 1.2-1 container image
    account_ids = {
        "us-east-1": "683313688378",
        "us-east-2": "257758044811",
        "us-west-2": "246618716494",
        "ap-south-1": "720646828776"
    }
    account_id = account_ids.get(region, "683313688378")
    image_uri = f"{account_id}.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"

    timestamp = int(time.time())
    model_name = f"telco-churn-model-{timestamp}"
    config_name = f"telco-churn-serverless-cfg-{timestamp}"
    endpoint_name = "telco-churn-endpoint"

    # 3. Create SageMaker Model
    print(f"\n[Step 2/4] Registering SageMaker Model: {model_name}...")
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": s3_uri,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": s3_uri
            }
        },
        ExecutionRoleArn=role_arn
    )
    print(f"✅ SageMaker Model created: {model_name}")

    # 4. Create Serverless Endpoint Configuration
    print(f"\n[Step 3/4] Creating Serverless Endpoint Config (2048 MB, Concurrency 5)...")
    sm_client.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "ServerlessConfig": {
                    "MemorySizeInMB": 2048,
                    "MaxConcurrency": 5
                }
            }
        ]
    )
    print(f"✅ Endpoint Config created: {config_name}")

    # 5. Check if endpoint already exists (update or create)
    print(f"\n[Step 4/4] Deploying Endpoint: {endpoint_name}...")
    existing_endpoints = [ep["EndpointName"] for ep in sm_client.list_endpoints()["Endpoints"]]
    
    if endpoint_name in existing_endpoints:
        print(f"🔄 Updating existing endpoint {endpoint_name}...")
        sm_client.update_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=config_name
        )
    else:
        print(f"🚀 Creating new endpoint {endpoint_name}...")
        sm_client.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=config_name
        )

    print(f"⏳ Waiting for endpoint '{endpoint_name}' to enter 'InService' status...")
    print("   (This usually takes 2-4 minutes. Zero instance cost is incurred during or after!)")
    
    waiter = sm_client.get_waiter("endpoint_in_service")
    waiter.wait(EndpointName=endpoint_name)
    
    print("\n" + "=" * 70)
    print(f"🎉 SAGEMAKER ENDPOINT IS LIVE & INSERVICE: {endpoint_name}")
    print("=" * 70)
    print("You can now send real-time prediction requests via boto3 invoke_endpoint!")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python deploy_endpoint.py <S3_BUCKET_NAME> <SAGEMAKER_ROLE_ARN> [AWS_REGION]")
        print("Example: python deploy_endpoint.py telco-churn-bucket-armaan arn:aws:iam::777197355106:role/SageMakerRole us-east-1")
    else:
        bucket = sys.argv[1]
        role = sys.argv[2]
        reg = sys.argv[3] if len(sys.argv) > 3 else "us-east-1"
        deploy_serverless_endpoint(bucket, role, reg)
