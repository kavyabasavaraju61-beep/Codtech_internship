import pandas as pd
import os
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ----------------------
# Extract Step
# ----------------------

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError("File not found: " + path)
    data = pd.read_csv(path)
    print("Data loaded successfully:", data.shape)
    return data

# ----------------------
# Create Preprocessing Pipeline
# ----------------------

def build_pipeline(df, target):
    X = df.drop(target, axis=1)
    y = df[target]

    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_cols = X.select_dtypes(include=['object']).columns

    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer(transformers=[
        ("num", num_pipeline, numeric_cols),
        ("cat", cat_pipeline, categorical_cols)
    ])

    return X, y, full_pipeline

# ----------------------
# Transform Step
# ----------------------

def transform_data(X, y, pipeline):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training:", X_train.shape, "| Testing:", X_test.shape)

    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)

    return X_train_processed, X_test_processed, y_train, y_test

# ----------------------
# Load Step
# ----------------------

def save_processed(X_train, X_test, y_train, y_test, output_folder="processed"):
    os.makedirs(output_folder, exist_ok=True)

    train_df = pd.DataFrame(X_train)
    test_df = pd.DataFrame(X_test)

    train_df["target"] = y_train.values
    test_df["target"] = y_test.values

    train_df.to_csv(output_folder + "/train.csv", index=False)
    test_df.to_csv(output_folder + "/test.csv", index=False)

    print("Processed data saved inside:", output_folder)

# ----------------------
# Run Full ETL
# ----------------------

def run_etl(input_file, target_column):
    print("Starting ETL pipeline...")

    raw = load_data(input_file)
    X, y, pipe = build_pipeline(raw, target_column)
    X_train, X_test, y_train, y_test = transform_data(X, y, pipe)
    save_processed(X_train, X_test, y_train, y_test)

    print("ETL process completed successfully.")


# Example run
# Replace these with your own dataset name & target column

if __name__ == "__main__":
    run_etl("data.csv", "target")






https://drive.google.com/drive/folders/12M3RxC_Djbu8azLU9mTzf0apP8UMN04Y

https://drive.google.com/drive/folders/12M3RxC_Djbu8azLU9mTzf0apP8UMN04Y