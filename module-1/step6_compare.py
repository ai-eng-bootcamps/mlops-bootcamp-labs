# step6_compare.py
# Side-by-side comparison: pickle fails under simulated version mismatch,
# ONNX does not.
# requires: scikit-learn==1.7.2, numpy==2.3.2, onnxruntime==1.24.1

import pickle
import numpy as np
import onnxruntime as rt

REFERENCE_SAMPLE = np.array(
    [[14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0]],
    dtype=np.float32
)

# --- Test 1: Pickle, compatible environment ---
print("=" * 60)
print("TEST 1: Pickle — compatible environment (same sklearn version)")
print("=" * 60)

try:
    with open("model.pkl", "rb") as f:
        good_model = pickle.load(f)
    pred = good_model.predict(REFERENCE_SAMPLE.astype(np.float64))
    print(f"[PASS] Load succeeded. Prediction: class {pred[0]}")
except Exception as e:
    print(f"[FAIL] {type(e).__name__}: {e}")

# --- Test 2: Pickle, incompatible environment (simulated) ---
print()
print("=" * 60)
print("TEST 2: Pickle — incompatible environment (module path changed)")
print("=" * 60)

try:
    with open("model_version_mismatch.pkl", "rb") as f:
        bad_model = pickle.load(f)
    pred = bad_model.predict(REFERENCE_SAMPLE.astype(np.float64))
    print(f"[UNEXPECTED PASS] Prediction: class {pred[0]}")
    print("WARNING: This load succeeded despite an unsupported artifact. Do not trust it without smoke tests.")
except ModuleNotFoundError as e:
    print(f"[EXPECTED FAIL — ModuleNotFoundError]: {e}")
    print("This explicit load failure blocks startup until environment parity is restored.")
except Exception as e:
    print(f"[EXPECTED FAIL — {type(e).__name__}]: {e}")

# --- Test 3: ONNX, any compatible onnxruntime (no sklearn required) ---
print()
print("=" * 60)
print("TEST 3: ONNX — any compatible ONNX Runtime (no sklearn required)")
print("=" * 60)

try:
    session = rt.InferenceSession("model.onnx")
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: REFERENCE_SAMPLE})
    pred = outputs[0][0]
    print(f"[PASS] Inference succeeded. Prediction: class {pred}")
    print(f"ONNX Runtime version: {rt.__version__}")
    print("ONNX loaded with no reference to scikit-learn version.")
except Exception as e:
    print(f"[FAIL] {type(e).__name__}: {e}")

print()
print("Summary:")
print("  Pickle:      Tied to Python and sklearn version at serialization time.")
print("               Environment drift can cause load failure or unsupported behavior.")
print("  ONNX:        Tied to ONNX opset support in the runtime you deploy.")
print("               No reference to the original training framework during inference.")
