import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "model/crop_model.pkl"

# Sample input (change these values as needed)
input_data = {
    "N": 30,
    "P": 42,
    "K": 43,
    "temperature": 10.0,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 20.0,
}


def normalize_input(data):
    payload = dict(data)
    aliases = {
        "Temparature": "Temperature",
        "Nitrogen": "N",
        "Phosphorous": "P",
        "Potassium": "K",
        "Humidity": "humidity",
        "Temperature": "temperature",
    }
    for source_col, dest_col in aliases.items():
        if source_col in payload and dest_col not in payload:
            payload[dest_col] = payload[source_col]
    return payload


def main():
    model = joblib.load(MODEL_PATH)
    normalized = normalize_input(input_data)
    expected_cols = list(model.feature_names_in_)
    row = {col: normalized.get(col, np.nan) for col in expected_cols}
    df = pd.DataFrame([row], columns=expected_cols)

    probs = model.predict_proba(df)[0]
    classes = model.classes_
    top3_idx = np.argsort(probs)[::-1][:3]

    print("\nTop 3 Recommended Crops:")
    for idx in top3_idx:
        print(f"{classes[idx]} -> {probs[idx] * 100:.2f}%")


if __name__ == "__main__":
    main()
