# lab.py
# Complete Module 1 lab: train, serialize, simulate environment drift, convert to ONNX.
# Run with: uv run python lab.py
# requires: scikit-learn==1.7.2, numpy==2.3.2, skl2onnx==1.19.1,
#           onnxruntime==1.24.1, onnx==1.20.0

import os
import pickle
import numpy as np

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as rt


# ─────────────────────────────────────────────
# STEP 1: Train
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 1: Train a RandomForestClassifier on the wine dataset")
print("=" * 60)

wine = load_wine()
X, y = wine.data, wine.target
CLASS_NAMES = wine.target_names.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))
print(f"Training samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")


# ─────────────────────────────────────────────
# STEP 2: Serialize with Pickle
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 2: Serialize with pickle")
print("=" * 60)

PICKLE_PATH = "model.pkl"
with open(PICKLE_PATH, "wb") as f:
    pickle.dump(clf, f, protocol=4)

print(f"Saved: {PICKLE_PATH} ({os.path.getsize(PICKLE_PATH):,} bytes)")

with open(PICKLE_PATH, "rb") as f:
    raw = f.read(300)
offset = raw.find(b"sklearn")
if offset >= 0:
    print(f"Module reference embedded in pickle at byte {offset}:")
    print(f"  {raw[offset:offset+55]}")

with open(PICKLE_PATH, "rb") as f:
    loaded = pickle.load(f)

sample = X_test[:1].astype(np.float64)
pred = loaded.predict(sample)
print(f"\nRound-trip prediction: class {pred[0]} ({CLASS_NAMES[pred[0]]})")
print("[PASS] Pickle load succeeded in compatible environment.")


# ─────────────────────────────────────────────
# STEP 3: Simulate Pickle Version Mismatch
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 3: Simulate pickle failure under version mismatch")
print("=" * 60)

with open(PICKLE_PATH, "rb") as f:
    data = f.read()

corrupted = data.replace(
    b"sklearn.ensemble._forest",
    b"sklearn.ensemble._fxrest"   # same length, nonexistent module path
)

CORRUPT_PATH = "model_version_mismatch.pkl"
with open(CORRUPT_PATH, "wb") as f:
    f.write(corrupted)

print(f"Wrote corrupted pickle: {CORRUPT_PATH}")
print("Attempting load...")

try:
    with open(CORRUPT_PATH, "rb") as f:
        _ = pickle.load(f)
    print("[UNEXPECTED PASS] Model loaded — check for silent prediction errors.")
except ModuleNotFoundError as e:
    print(f"[EXPECTED FAIL — ModuleNotFoundError]: {e}")
except AttributeError as e:
    print(f"[EXPECTED FAIL — AttributeError (partial load)]: {e}")

print("\nThis is one explicit failure mode under environment drift: the serving")
print("environment cannot resolve an import reference encoded in the pickle.")


# ─────────────────────────────────────────────
# STEP 4: Convert to ONNX
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 4: Convert to ONNX")
print("=" * 60)

initial_type = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
# target_opset=17 is a ceiling; skl2onnx declares the minimum opset the
# graph needs (opset 9 / ai.onnx.ml 1 for this model).
onnx_model = convert_sklearn(clf, initial_types=initial_type, target_opset=17)

ONNX_PATH = "model.onnx"
with open(ONNX_PATH, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"Saved: {ONNX_PATH} ({os.path.getsize(ONNX_PATH):,} bytes)")

for opset in onnx_model.opset_import:
    domain = opset.domain if opset.domain else "default (onnx)"
    print(f"  opset: {domain} version {opset.version}")

print("\nValidating conversion: comparing sklearn and ONNX predictions...")
session = rt.InferenceSession(ONNX_PATH)
input_name = session.get_inputs()[0].name

sklearn_preds = clf.predict(X_test)
onnx_out = session.run(None, {input_name: X_test.astype(np.float32)})
onnx_preds = onnx_out[0]

match = np.array_equal(sklearn_preds, onnx_preds)
print(f"Predictions match on {X_test.shape[0]} test samples: {match}")
if not match:
    mismatches = np.sum(sklearn_preds != onnx_preds)
    print(f"WARNING: {mismatches} mismatched predictions — do not register this model.")
else:
    print("[PASS] Conversion validated. ONNX artifact is safe to register.")


# ─────────────────────────────────────────────
# STEP 5: ONNX Inference (no sklearn required)
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("STEP 5: ONNX inference — no scikit-learn required")
print("=" * 60)

session2 = rt.InferenceSession(ONNX_PATH)
input_name2 = session2.get_inputs()[0].name

print("ONNX model interface:")
for inp in session2.get_inputs():
    print(f"  Input:  name={inp.name}, shape={inp.shape}, type={inp.type}")
for out in session2.get_outputs():
    print(f"  Output: name={out.name}, shape={out.shape}")

two_samples = np.array([
    [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0],
    [12.37, 0.94, 1.36, 10.6, 88.0, 1.98, 0.57, 0.28, 0.42, 1.95, 1.05, 1.82, 520.0],
], dtype=np.float32)

outputs = session2.run(None, {input_name2: two_samples})
preds = outputs[0]
probs = outputs[1]

print(f"\nPredictions on 2 reference samples:")
for i, (p, prob_dict) in enumerate(zip(preds, probs)):
    prob_list = [prob_dict.get(j, 0.0) for j in range(len(CLASS_NAMES))]
    print(f"  Sample {i+1}: class {p} ({CLASS_NAMES[p]}), "
          f"probs={[f'{v:.3f}' for v in prob_list]}")

print(f"\n[PASS] ONNX inference succeeded with onnxruntime {rt.__version__}.")
print("No scikit-learn import used in this inference step.")


# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  model.pkl              — {os.path.getsize(PICKLE_PATH):>10,} bytes | Python + sklearn version locked")
print(f"  model_version_mismatch — demonstrates load failure under mismatch")
print(f"  model.onnx             — {os.path.getsize(ONNX_PATH):>10,} bytes | portable, no framework lock-in")
print()
print("Production recommendation:")
print("  Use ONNX when the model converts cleanly and you want the serving")
print("  runtime to stay independent of the training framework.")
print("  If you keep a framework-native format like pickle, enforce environment")
print("  parity and run smoke tests before routing traffic.")
