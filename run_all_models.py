"""
Master Model Runner & MLflow Versioning Script
Runs Model 1 (v1), Model 2 (v2), and Model 3 (v3) sequentially.
Logs parameters, metrics, artifacts, and registers all 3 versions into MLflow Model Registry.
"""
import sys
import os

# Add model directories to python path
root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root_dir, "model-1"))
sys.path.append(os.path.join(root_dir, "model-2"))
sys.path.append(os.path.join(root_dir, "model-3"))

import train as train_v1
import importlib

def main():
    print("=" * 70)
    print("🎯 TELCO CUSTOMER CHURN: 3-STAGE ML BENCHMARK & MLFLOW VERSIONING")
    print("=" * 70)

    # 1. Run Model 1
    import importlib.util
    spec1 = importlib.util.spec_from_file_location("m1", os.path.join(root_dir, "model-1", "train.py"))
    m1 = importlib.util.module_from_spec(spec1)
    spec1.loader.exec_module(m1)
    info1 = m1.train_model_v1()

    # 2. Run Model 2
    spec2 = importlib.util.spec_from_file_location("m2", os.path.join(root_dir, "model-2", "train.py"))
    m2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(m2)
    info2 = m2.train_model_v2()

    # 3. Run Model 3
    spec3 = importlib.util.spec_from_file_location("m3", os.path.join(root_dir, "model-3", "train.py"))
    m3 = importlib.util.module_from_spec(spec3)
    spec3.loader.exec_module(m3)
    info3 = m3.train_model_v3()

    print("\n" + "=" * 70)
    print("🎉 ALL 3 MODELS SUCCESSFULLY TRAINED & REGISTERED IN MLFLOW!")
    print("=" * 70)
    print("Model Registry Summary:")
    print("  - TelcoChurnModel Version 1: Classical Logistic Regression Pipeline")
    print("  - TelcoChurnModel Version 2: SMOTE + Tuned XGBoost Pipeline")
    print("  - TelcoChurnModel Version 3: Calibrated Pipeline with Threshold Optimization (@production)")
    print("=" * 70)

if __name__ == "__main__":
    main()
