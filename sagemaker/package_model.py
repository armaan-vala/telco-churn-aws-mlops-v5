import os
import tarfile


def package_for_sagemaker():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)

    sm_model = os.path.join(current_dir, "model_pipeline_sm.joblib")
    model_source = sm_model if os.path.exists(sm_model) else os.path.join(root_dir, "model_pipeline.joblib")
    thresh_source = os.path.join(current_dir, "threshold.json")

    code_source = os.path.join(current_dir, "code")
    inference_script = os.path.join(code_source, "inference.py")
    req_file = os.path.join(code_source, "requirements.txt")
    tar_output = os.path.join(current_dir, "model.tar.gz")

    if not os.path.exists(model_source):
        raise FileNotFoundError(f"Missing {model_source}.")

    print(f"Packaging {model_source} -> {tar_output}")

    with tarfile.open(tar_output, "w:gz") as tar:
        tar.add(model_source, arcname="model_pipeline.joblib")
        if os.path.exists(thresh_source):
            tar.add(thresh_source, arcname="threshold.json")
        tar.add(code_source, arcname="code")
        tar.add(inference_script, arcname="inference.py")
        tar.add(req_file, arcname="requirements.txt")

    file_size_mb = os.path.getsize(tar_output) / (1024 * 1024)
    print(f"Created {tar_output} ({file_size_mb:.2f} MB)")


if __name__ == "__main__":
    package_for_sagemaker()
