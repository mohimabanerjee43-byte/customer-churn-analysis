import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def clean_data(df):
    # Convert TotalCharges safely
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    return df

def encode_data(df):
    # Convert target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Drop useless column
    df.drop("customerID", axis=1, inplace=True)

    # One-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    return df

def preprocess(path):
    df = load_data(path)
    df = clean_data(df)
    df = encode_data(df)
    return df