from sklearn.preprocessing import StandardScaler

def standardize_features(X_train, X_test):

    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_test_std = scaler.transform(X_test)

    return X_train_std, X_test_std, scaler
