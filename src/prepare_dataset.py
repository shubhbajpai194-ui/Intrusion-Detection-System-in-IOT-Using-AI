import pandas as pd

def prepare_data():
    # Load dataset
    df = pd.read_csv("dataset/unsw_nb15.csv", header=None)

    # Create column names
    columns = [f"feature_{i}" for i in range(df.shape[1] - 1)] + ["label"]
    df.columns = columns

    # Convert label (normal vs attack)
    df["label"] = df["label"].apply(lambda x: 0 if "normal" in str(x).lower() else 1)

    # Save cleaned dataset
    df.to_csv("dataset/cleaned_data.csv", index=False)

    print("✅ Dataset cleaned successfully!")

if __name__ == "__main__":
    prepare_data()