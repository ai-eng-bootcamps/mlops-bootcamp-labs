# step1_train.py
# Train a RandomForestClassifier on the wine dataset.
# requires: scikit-learn==1.7.2, numpy==2.3.2

import numpy as np
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load dataset
wine = load_wine()
X, y = wine.data, wine.target

# TODO 1: split X and y into X_train, X_test, y_train, y_test: hold out 20% as the
#         test set, stratified by class, with random_state=42
# TODO 2: train a RandomForestClassifier named clf on the training split only
#         (100 trees, max depth 5, random_state=42)
# TODO 3: predict the held-out test set into y_pred
raise NotImplementedError("Module 1: implement split_and_train - see the lab")
print("=== Test set evaluation ===")
print(classification_report(y_test, y_pred, target_names=wine.target_names))

# Print data shapes for reference
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples:     {X_test.shape[0]}")
print(f"Features:         {X_train.shape[1]}")
print(f"Classes:          {wine.target_names.tolist()}")
