import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

data = np.load("processed/faces.npz")
X = data["images"].reshape(len(data["images"]), -1)
y = data["labels"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)

model = make_pipeline(PCA(n_components=50, whiten=True, random_state=42),
                      SVC(kernel="rbf", C=10, gamma="scale"))
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred))

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

joblib.dump(model, "face_model.joblib")

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.savefig("confusion_matrix.png", dpi=200)
plt.show()