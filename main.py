from src.pipeline.build_dataset import build_dataset
from src.ml.scaling import standardize_features
from src.ml.pca import pca, plot_cumulative_variance, plot_pca_2d
from src.ml.lda import lda, plot_lda_2d
from src.ml.svm_model import train_svm_rbf, evaluate_model
import numpy as np

records_train = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230",
]

records_test = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234",
]

# X_train, y_train, record_ids_train = build_dataset(records_train)
# X_test, y_test, record_ids_test = build_dataset(records_test)
#
# np.save("X_train.npy", X_train)
# np.save("y_train.npy", y_train)
# np.save("record_ids_train.npy", record_ids_train)
# np.save("X_test.npy", X_test)
# np.save("y_test.npy", y_test)
# np.save("record_ids_test.npy", record_ids_test)

X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")
record_ids_train = np.load("data/processed/record_ids_train.npy")

X_test= np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")
record_ids_test = np.load("data/processed/record_ids_test.npy")

X_train_std, X_test_std, scaler = standardize_features(X_train, X_test)

X_train_pca, X_test_pca, pca_object = pca(X_train_std, X_test_std)

plot_cumulative_variance(pca_object)
plot_pca_2d(X_test_pca, y_test)

X_train_lda, X_test_lda, lda_object = lda(X_train_std, X_test_std, y_train)

# plot_lda_2d(X_train_lda, y_train)
plot_lda_2d(X_test_lda, y_test)

class_names = ["Normal", "SVA", "VA"]

svm_model = train_svm_rbf(X_train_std, y_train)

y_pred = evaluate_model(svm_model, X_test_std, y_test, class_names)
