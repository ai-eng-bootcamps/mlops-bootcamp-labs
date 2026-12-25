# step3_pickle_failure.py
# Demonstrate what happens when a pickle file's embedded module references
# are incompatible with the loading environment.
# requires: scikit-learn==1.7.2
#
# This simulates one explicit environment-drift failure mode: the pickle contains
# an import reference that does not resolve in the serving environment.

import pickle

MODEL_PATH = "model.pkl"

# Confirm the model loads correctly in the current (compatible) environment
print("=== Load in compatible environment ===")
with open(MODEL_PATH, "rb") as f:
    good_model = pickle.load(f)
print(f"Load succeeded. Model type: {type(good_model).__name__}")
prediction = good_model.predict([[14.23, 1.71, 2.43, 15.6, 127.0,
                                  2.8, 3.06, 0.28, 2.29, 5.64,
                                  1.04, 3.92, 1065.0]])
print(f"Prediction: class {prediction[0]}")

# Now simulate an incompatible environment by corrupting the module path.
# This demonstrates one way environment drift can break pickle loading: the module
# path encoded in the pickle no longer exists in the installed package.
print("\n=== Simulating version incompatibility ===")

# TODO 1: read all the bytes of MODEL_PATH into data
# TODO 2: build corrupted_data: data with the module path b"sklearn.ensemble._forest"
#         replaced by a path of the same length that does not exist
# TODO 3: set CORRUPTED_PATH to "model_version_mismatch.pkl" and write corrupted_data to it
raise NotImplementedError("Module 1: implement corrupt_pickle - see the lab")

print(f"Corrupted pickle written to: {CORRUPTED_PATH}")
print("Attempting to load it...\n")

# Attempt to load - this will fail
try:
    with open(CORRUPTED_PATH, "rb") as f:
        _ = pickle.load(f)
    print("ERROR: expected a failure but load succeeded.")

except ModuleNotFoundError as e:
    print(f"[EXPECTED FAILURE — ModuleNotFoundError]")
    print(f"  {e}")
    print()
    print("This demonstrates one explicit environment-drift failure mode:")
    print("  - The model artifact expected a Python import path")
    print("  - The serving environment could not resolve that path")
    print("  - Pickle loading failed before inference could start")
    print("  - Real unsupported version drift may surface as load errors,")
    print("    warnings, or other undefined behavior")

except AttributeError as e:
    print(f"[EXPECTED FAILURE — AttributeError]")
    print(f"  {e}")
    print("This is another unsupported outcome under environment drift.")
    print("Treat any cross-version pickle load as untrusted until environment parity")
    print("and reference smoke tests confirm it is safe.")
