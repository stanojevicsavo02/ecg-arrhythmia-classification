import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def lda(X_train_std, X_test_std, y_train):

    lda_object = LinearDiscriminantAnalysis(n_components=2)

    X_train_lda = lda_object.fit_transform(X_train_std, y_train)
    X_test_lda = lda_object.transform(X_test_std)

    return X_train_lda, X_test_lda, lda_object


def plot_lda_2d(X_lda, y):

    plt.figure(figsize=(7, 6))

    labels = {0: "Normal", 1: "SVA", 2: "VA"}

    for cls in [0, 1, 2]:
        idx = y == cls
        plt.scatter(
            X_lda[idx, 0],
            X_lda[idx, 1],
            s=12,
            alpha=0.6,
            label=labels[cls]
        )

    plt.xlabel("LD1")
    plt.ylabel("LD2")
    plt.title("LDA 2D Projection")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()