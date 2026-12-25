# step5_onnx_inference.py
# Run inference using the ONNX model file.
# Only requires: onnxruntime==1.24.1, numpy==2.3.2
# Does NOT require scikit-learn - this is the portability demonstration.

import numpy as np
import onnxruntime as rt

ONNX_PATH = "model.onnx"
CLASS_NAMES = ["class_0", "class_1", "class_2"]

# Load the ONNX model
# InferenceSession loads the model once at startup and keeps it in memory.
# This is how all ONNX-based serving works: load on startup, run per-request.
session = rt.InferenceSession(ONNX_PATH)

# Inspect model inputs and outputs (equivalent to reading an API schema)
print("=== ONNX model interface ===")
for inp in session.get_inputs():
    print(f"Input:  name={inp.name}, shape={inp.shape}, type={inp.type}")
for out in session.get_outputs():
    print(f"Output: name={out.name}, shape={out.shape}, type={out.type}")

# Example inputs: two wine samples
# Feature order must match the training dataset column order.
# This is a serving contract - the caller must know the expected input schema.
samples = np.array([
    [14.23, 1.71, 2.43, 15.6, 127.0, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065.0],
    [12.37, 0.94, 1.36, 10.6, 88.0, 1.98, 0.57, 0.28, 0.42, 1.95, 1.05, 1.82, 520.0],
], dtype=np.float32)  # ONNX Runtime expects float32

# TODO 1: read the name of the session's input into input_name
# TODO 2: run the session on samples
# TODO 3: keep the first output as predicted_classes and the second as class_probabilities
raise NotImplementedError("Module 1: implement run_inference - see the lab")

print(f"\n=== Inference results ===")
for i, (pred, probs_dict) in enumerate(zip(predicted_classes, class_probabilities)):
    # class_probabilities for ONNX sklearn models is a list of dicts: [{0: p0, 1: p1, 2: p2}]
    probs = [probs_dict.get(j, 0.0) for j in range(len(CLASS_NAMES))]
    print(f"Sample {i+1}:")
    print(f"  Predicted class: {pred} ({CLASS_NAMES[pred]})")
    print(f"  Probabilities:   {[f'{p:.3f}' for p in probs]}")

print(f"\nInference completed using only onnxruntime — no scikit-learn required.")
print(f"This model can run in any environment with a compatible ONNX Runtime,")
print(f"regardless of whether scikit-learn is installed there.")
