# step4_onnx_convert.py
# Convert a trained sklearn model to ONNX format.
# requires: scikit-learn==1.7.2, numpy==2.3.2, skl2onnx==1.19.1, onnx==1.20.0

import os
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

# Retrain the same model (random_state=42 ensures identical model)
wine = load_wine()
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
clf.fit(X_train, y_train)

# TODO 1: describe the input as initial_type: one float tensor named "float_input"
#         with a variable batch size and one column per feature
# TODO 2: convert clf into onnx_model with convert_sklearn, allowing operators up to opset 17
# TODO 3: set ONNX_PATH to "model.onnx" and write the serialized model to it
raise NotImplementedError("Module 1: implement convert_to_onnx - see the lab")

print(f"ONNX model saved to: {ONNX_PATH}")
print(f"ONNX file size: {os.path.getsize(ONNX_PATH):,} bytes")

# Inspect the ONNX model's opset version
# (unlike pickle, this version describes the computation standard,
# not the training library version)
print(f"\nONNX model opset versions:")
for opset in onnx_model.opset_import:
    domain = opset.domain if opset.domain else "default (onnx)"
    print(f"  {domain}: opset {opset.version}")

print("\nNote: ONNX Runtime must support the exported opset and operators.")
print("Loading this file requires an ONNX Runtime — not scikit-learn.")

# Validate: run predictions with both sklearn and the ONNX model,
# confirm they agree. This is a required step before registering any
# converted model in production.
from sklearn.metrics import accuracy_score

# TODO 1: predict the test set with the sklearn model into sklearn_preds
# TODO 2: import onnxruntime as rt, open an InferenceSession on ONNX_PATH and read
#         the name of its input
# TODO 3: run the session on the test set as float32; the first output is the
#         predicted labels, keep it as onnx_preds
raise NotImplementedError("Module 1: implement validate_conversion - see the lab")

print(f"\n=== Conversion validation ===")
print(f"sklearn predictions:      {sklearn_preds}")
print(f"ONNX Runtime predictions: {onnx_preds}")
print(f"Predictions match:        {np.array_equal(sklearn_preds, onnx_preds)}")
print(f"\nConversion validated. ONNX model is safe to register.")
