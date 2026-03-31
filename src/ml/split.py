import numpy as np

def record_level_split(X, y, record_ids, train_ratio=0.7, random_state=42):

    rng = np.random.default_rng(random_state)  # so we always get the same split

    unique_records = np.unique(record_ids)
    rng.shuffle(unique_records)

    N_train = int(train_ratio * len(unique_records))

    train_records = unique_records[:N_train]
    test_records = unique_records[N_train:]

    train_mask = np.isin(record_ids, train_records)
    test_mask = np.isin(record_ids, test_records)

    X_train = X[train_mask]
    y_train = y[train_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    return X_train, X_test, y_train, y_test