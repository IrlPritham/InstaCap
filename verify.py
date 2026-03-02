import os
import sys
import importlib
import warnings

warnings.filterwarnings('ignore')

print("=== InstaCap Automated Verification ===")

files = ["collect_data.py", "train_model.py", "app.py", "dataset"]
for f in files:
    if not os.path.exists(f):
        print(f"FAILED: Missing {f}")
        sys.exit(1)
print("[PASS] All required files and folders are present.")

try:
    import numpy
    import cv2
    import mediapipe
    import pandas
    import sklearn
    import tensorflow
    print("[PASS] All packages import correctly.")
except ImportError as e:
    print(f"FAILED: Import error - {e}")
    sys.exit(1)

print("\n[VERIFY] Testing training pipeline (creates dummy data)...")
ret = os.system(f"{sys.executable} train_model.py")
if ret != 0:
    print("FAILED: Model training encountered an error.")
    sys.exit(1)

if os.path.exists("sign_model.h5") and os.path.exists("label_encoder.pkl") and os.path.exists("scaler.pkl"):
    print("[PASS] Model trained and saved along with encoder and scaler.")
else:
    print("FAILED: Output artifacts not found.")
    sys.exit(1)

print("\n[VERIFY] Testing app initialization...")
try:
    with open("app.py", "r") as f:
        app_code = f.read()
    test_code = app_code.replace("while True:", "for _ in range(2):\n")
    with open("test_app.py", "w") as f:
        f.write(test_code)
    ret = os.system(f"{sys.executable} test_app.py")
    if ret == 0:
        print("[PASS] Validation for real-time app simulated without crash.")
    else:
        print("FAILED: Real-time app initialization failed.")
        sys.exit(1)
except Exception as e:
    print(f"FAILED: App test threw exception: {e}")
    sys.exit(1)

print("\n=== ALL PIPELINE VERIFICATIONS PASSED ===")
