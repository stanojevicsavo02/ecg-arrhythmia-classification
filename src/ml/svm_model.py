import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix

def train_svm_rbf(X_train, y_train):

    svm = SVC(kernel="rbf", class_weight="balanced", C=0.04, gamma="scale")
    svm.fit(X_train, y_train)

    return svm

def evaluate_model(model, X_test, y_test, class_names=None):

    y_pred = model.predict(X_test)

    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion Matrix")
    plt.show()

    return y_pred