import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def load_and_preprocess(path):
    data = pd.read_csv(path)

    # Separate features and label
    X = data.drop("label", axis=1)
    y = data["label"]

    # Convert to numeric
    X = X.apply(pd.to_numeric, errors='coerce')

    # Fill missing values
    X = X.fillna(0)

    # Normalize
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y