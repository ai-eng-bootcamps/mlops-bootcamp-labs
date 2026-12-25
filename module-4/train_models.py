# train_models.py
# requires: scikit-learn==1.7.2, joblib==1.4.2

import joblib
import os
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("models", exist_ok=True)

# Load data
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
class_names = ["setosa", "versicolor", "virginica"]

print("=" * 50)
print("Training model v1 (truncated data, n_estimators=10, max_depth=3)")
print("=" * 50)
# v1 simulates an early model version trained before the full dataset was
# collected: it sees only the first 15 training rows. The truncation is
# deliberate - v1 must be measurably weaker than v2 so that the version
# switch later in this lab is observable in the predictions themselves,
# not only in the model_version metadata field.
clf_v1 = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
clf_v1.fit(X_train[:15], y_train[:15])
preds_v1 = clf_v1.predict(X_test)
acc_v1 = accuracy_score(y_test, preds_v1)
joblib.dump(clf_v1, "models/model_v1.joblib")
print(f"Accuracy: {acc_v1:.4f}")
print(classification_report(y_test, preds_v1, target_names=class_names))

print("=" * 50)
print("Training model v2 (full data, n_estimators=100, max_depth=None)")
print("=" * 50)
clf_v2 = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
clf_v2.fit(X_train, y_train)
preds_v2 = clf_v2.predict(X_test)
acc_v2 = accuracy_score(y_test, preds_v2)
joblib.dump(clf_v2, "models/model_v2.joblib")
print(f"Accuracy: {acc_v2:.4f}")
print(classification_report(y_test, preds_v2, target_names=class_names))

print("=" * 50)
print("Artifacts written:")
for f in sorted(os.listdir("models")):
    size_kb = os.path.getsize(f"models/{f}") / 1024
    print(f"  models/{f}  ({size_kb:.1f} KB)")
