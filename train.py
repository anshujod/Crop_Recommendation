import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NEW_DATA_PATH = "data/Crop_recommendation.csv"
CORE_DATA_PATH = "data/data_core.csv"
MODEL_PATH = "model/crop_model.pkl"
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

    required_cols = feature_cols + [target_col]

    df = df.dropna(subset=required_cols)
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    return X, y, dataset_name


def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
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
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            )
        )

    return ColumnTransformer(transformers=transformers)


def main():
    X, y, dataset_name = load_data()
    preprocessor = make_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    candidate_models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=600,
            random_state=RANDOM_STATE,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=600,
            random_state=RANDOM_STATE,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    best_name = None
    best_pipeline = None
    best_cv_accuracy = -1.0

    for name, model in candidate_models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=1
        )
        mean_score = scores.mean()
        print(f"{name} CV Accuracy: {mean_score:.4f} (+/- {scores.std():.4f})")

        if mean_score > best_cv_accuracy:
            best_cv_accuracy = mean_score
            best_name = name
            best_pipeline = pipeline

    best_pipeline.fit(X_train, y_train)
    y_pred = best_pipeline.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)

    print(f"Dataset: {dataset_name}")
    print(f"\nSelected Model: {best_name}")
    print(f"Test Accuracy: {test_accuracy:.4f}\n")
    print(classification_report(y_test, y_pred))

    if test_accuracy < 0.2:
        print(
            "Warning: Accuracy is close to random for this dataset. "
            "Consider improving data quality and feature signal."
        )

    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"Saved trained pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
