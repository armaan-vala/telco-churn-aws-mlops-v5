import os
import zipfile


def package_lambda():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(current_dir)

    handler_path = os.path.join(current_dir, "lambda_function.py")
    html_path = os.path.join(root_dir, "index.html")
    zip_path = os.path.join(current_dir, "lambda_function.zip")

    if not os.path.exists(html_path):
        raise FileNotFoundError(f"Missing {html_path}")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(handler_path, arcname="lambda_function.py")
        zf.write(html_path, arcname="index.html")

    size_kb = os.path.getsize(zip_path) / 1024
    print(f"Created {zip_path} ({size_kb:.2f} KB)")


if __name__ == "__main__":
    package_lambda()
