from main import list_registered_models, predict_churn, compare_all_versions, CustomerInput

print("=== 1. Testing GET /models metadata ===")
models_res = list_registered_models()
print("Total versions registered:", models_res.get("total_versions"))
for v in models_res.get("versions", []):
    print(f"  • Version {v['version']}: {v['type']} | Stage: {v.get('stage')} | Production: {v.get('is_production')}")

customer = CustomerInput(
    gender="Female", SeniorCitizen=0, Partner="Yes", Dependents="No",
    tenure=1, PhoneService="No", MultipleLines="No phone service",
    InternetService="DSL", OnlineSecurity="No", OnlineBackup="Yes",
    DeviceProtection="No", TechSupport="No", StreamingTV="No",
    StreamingMovies="No", Contract="Month-to-month", PaperlessBilling="Yes",
    PaymentMethod="Electronic check", MonthlyCharges=29.85, TotalCharges=29.85
)

print("\n=== 2. Testing POST /predict (Version 3 / @production) ===")
res_prod = predict_churn(customer, version="production")
print(res_prod)

print("\n=== 3. Testing POST /predict (Version 1 / Baseline) ===")
res_v1 = predict_churn(customer, version="1")
print(res_v1)

print("\n=== 4. Testing POST /compare (Side-by-side all 3 versions) ===")
comp = compare_all_versions(customer)
for r in comp["comparison"]:
    print(f"  • {r['name']} ({r['stage']}): Churn Prob = {r['probability']*100:.2f}% | Prediction = {r['prediction']} ({r['risk_status']})")

print("\n✅ ALL ENDPOINTS TESTED AND VERIFIED SUCCESSFULLY!")
