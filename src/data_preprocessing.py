import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


def preprocess_data(file_path):

    df = pd.read_csv(file_path)

    encoder = LabelEncoder()

    df["Gender"] = encoder.fit_transform(df["Gender"])

    features = df[
        [
            "Gender",
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ]

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(features)

    return df, scaled_data
