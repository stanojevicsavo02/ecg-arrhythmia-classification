import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def pca(X_train_std, X_test_std, N_components=None):

    pca_object = PCA(n_components=N_components)
    X_train_pca = pca_object.fit_transform(X_train_std)
    X_test_pca = pca_object.transform(X_test_std)

    return X_train_pca, X_test_pca, pca_object

def plot_cumulative_variance(pca_object):

    cum_var = np.cumsum(pca_object.explained_variance_ratio_)
    num_comps = np.arange(1, len(cum_var) + 1)

    plt.figure(figsize=(7, 5))
    plt.plot(num_comps, cum_var, marker='o')
    plt.xlabel("Number of components")
    plt.ylabel("Cumulative variance")
    plt.title("PCA cumulative variance")
    plt.grid(True, alpha=0.3)
    plt.show()

def plot_pca_2d(X_pca, y):

    plt.figure(figsize=(7, 6))

    labels = ["Normal", "SVA", "VA"]

    for cls, label in zip([0, 1, 2], labels):
        idx = y == cls
        plt.scatter(X_pca[idx, 0], X_pca[idx, 1], s=10, alpha=0.6, label=label)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA 2D Projection")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()