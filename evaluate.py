import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

NEW_DATA_PATH = "data/Crop_recommendation.csv"
CORE_DATA_PATH = "data/data_core.csv"
RANDOM_STATE = 42


def load_data():
    if os.path.exists(NEW_DATA_PATH):
        df = pd.read_csv(NEW_DATA_PATH)
        feature_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        target_col = "label"
        dataset_name = NEW_DATA_PATH
    else:
        df = pd.read_csv(CORE_DATA_PATH)
        if "Temparature" in df.columns and "Temperature" not in df.columns:
            df = df.rename(columns={"Temparature": "Temperature"})
        feature_cols = [
            "Temperature",
            "Humidity",
            "Moisture",
            "Soil Type",
            "Nitrogen",
            "Potassium",
            "Phosphorous",
        ]
        target_col = "Crop Type"
        dataset_name = CORE_DATA_PATH
    return df, feature_cols, target_col, dataset_name


def main():
    df, feature_cols, target_col, dataset_name = load_data()
    print(f"Dataset: {dataset_name}")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print("\nMissing values:")
    print(df.isna().sum().to_string())

    df = df.dropna(subset=feature_cols + [target_col])
    X = df[feature_cols]
    y = df[target_col]
    print(f"\nClasses: {y.nunique()}")
    print("Class distribution:")
    print(y.value_counts().to_string())

    # Quick feature-signal check (mutual information).
    mi_X = X.copy()
    discrete = []
    for col in mi_X.columns:
        if mi_X[col].dtype == "object":
            mi_X[col] = LabelEncoder().fit_transform(mi_X[col])
            discrete.append(True)
        else:
            discrete.append(False)
    mi_y = LabelEncoder().fit_transform(y)
    mi_scores = mutual_info_classif(mi_X, mi_y, discrete_features=discrete, random_state=RANDOM_STATE)
    print("\nMutual information by feature:")
    for col, score in zip(mi_X.columns, mi_scores):
        print(f"{col}: {score:.5f}")

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers, remainder="drop")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy_scores = cross_val_score(dummy, X, y, scoring="accuracy", cv=cv, n_jobs=1)
    print(
        f"\nDummy baseline (most_frequent) CV accuracy: "
        f"{dummy_scores.mean():.4f} (+/- {dummy_scores.std():.4f})"
    )

    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=600, random_state=RANDOM_STATE, class_weight="balanced"
                ),
            ),
        ]
    )
    scores = cross_val_score(model, X, y, scoring="accuracy", cv=cv, n_jobs=1)
    print(
        f"ExtraTrees CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})"
    )


if __name__ == "__main__":
    main()
