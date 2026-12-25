# step2_pickle.py
# Serialize a trained sklearn model with pickle and reload it.
# requires: scikit-learn==1.7.2, numpy==2.3.2

import os
import pickle
import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Retrain (same parameters as Step 1 - random_state=42 ensures same splits)
wine = load_wine()
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
clf.fit(X_train, y_train)

# TODO 1: set MODEL_PATH to "model.pkl", write clf to it with pickle (protocol 4)
#         and print the path and the file size
# TODO 2: read the first 300 bytes of the file back and print the sklearn module
#         path they contain
# TODO 3: load the file into loaded_clf with pickle
# TODO 4: take the first test row as sample; predict it into prediction and its
#         class probabilities into probabilities
raise NotImplementedError("Module 1: implement pickle_round_trip - see the lab")
print(f"\n=== Pickle round-trip: prediction on first test sample ===")
print(f"Input features (first 5): {sample[0][:5].round(2)}")
print(f"Predicted class:          {prediction[0]} ({wine.target_names[prediction[0]]})")
print(f"Class probabilities:      {probabilities[0].round(3)}")
print(f"True label:               {y_test[0]} ({wine.target_names[y_test[0]]})")
print(f"\nRound-trip succeeded (same sklearn version in training and loading).")
