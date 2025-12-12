from flask import Flask, render_template, request, flash
import pandas as pd
import numpy as np
import os
import traceback

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
# from imblearn.over_sampling import SMOTE   # commented out -- optional, slower

# Optional: joblib for saving/loading model later
import joblib

app = Flask(__name__)
app.secret_key = "replace-with-your-secret-key"  # required for flash()

# CONFIG
CSV_FILENAME = "creditcard.csv"
MODEL_PKL = "model.pkl"
SCALER_PKL = "scaler.pkl"
FEATURES_PKL = "features.pkl"


def safe_read_csv(path):
    """Try to read CSV and give helpful error messages."""
    try:
        df = pd.read_csv(path)
        return df, None
    except FileNotFoundError:
        return None, f"CSV file not found at: {path}"
    except PermissionError:
        return None, f"Permission denied when opening: {path}"
    except Exception as e:
        return None, f"Failed to read CSV: {e}"


def train_model(csv_path=CSV_FILENAME, force_train=False):
    """
    Train a RandomForest model. If a saved model exists and force_train is False,
    load and return it to avoid expensive re-training.
    """
    # If model files exist and not forcing training, load them
    if (not force_train) and os.path.exists(MODEL_PKL) and os.path.exists(SCALER_PKL) and os.path.exists(FEATURES_PKL):
        try:
            model = joblib.load(MODEL_PKL)
            scaler = joblib.load(SCALER_PKL)
            feature_columns = joblib.load(FEATURES_PKL)
            return model, scaler, feature_columns, "loaded_from_disk"
        except Exception:
            # proceed to re-train if loading fails
            pass

    # Read CSV
    df, err = safe_read_csv(csv_path)
    if df is None:
        raise FileNotFoundError(err)

    # Quick safety: if the file is huge and you want a fast start, sample.
    # If you want to train on full data, call train_model(force_train=True) after placing file.
    if len(df) > 50000:
        # sample to make initial start faster (keeps original imbalance)
        df_sample = df.sample(n=30000, random_state=42)
    else:
        df_sample = df.copy()

    # Features and target
    if "Class" not in df_sample.columns:
        raise ValueError("Expected 'Class' column in CSV (target).")

    X = df_sample.drop("Class", axis=1)
    y = df_sample["Class"]

    # Scale Time and Amount only
    scaler = StandardScaler()
    if "Time" in X.columns and "Amount" in X.columns:
        X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])
    else:
        scaler = None

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # NOTE: SMOTE often helps but is slow. For quick start we skip it.
    # If you want to enable SMOTE, uncomment import and these lines:
    # smote = SMOTE(random_state=42)
    # X_train, y_train = smote.fit_resample(X_train, y_train)

    model = RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
        max_depth=12
    )
    model.fit(X_train, y_train)

    # Save model artifacts to disk for faster startup next time
    try:
        joblib.dump(model, MODEL_PKL)
        joblib.dump(scaler, SCALER_PKL)
        joblib.dump(X.columns.tolist(), FEATURES_PKL)
    except Exception:
        # If saving fails, don't crash the app; continue
        pass

    return model, scaler, X.columns.tolist(), "trained"


def preprocess_single(sample_dict, scaler, feature_columns):
    df_new = pd.DataFrame([sample_dict])
    # Ensure all expected columns exist
    for col in feature_columns:
        if col not in df_new.columns:
            df_new[col] = 0.0
    # Keep only expected columns in correct order
    df_new = df_new[feature_columns]
    if scaler is not None and "Time" in df_new.columns and "Amount" in df_new.columns:
        df_new[["Time", "Amount"]] = scaler.transform(df_new[["Time", "Amount"]])
    return df_new


# Try to prepare the model at application startup, but allow graceful failure
model = None
scaler = None
feature_columns = None
model_status = "not_ready"

try:
    # Attempt to train/load. If CSV missing, we'll show message on UI.
    model, scaler, feature_columns, model_status = train_model(CSV_FILENAME, force_train=False)
except Exception as e:
    model = None
    scaler = None
    feature_columns = None
    model_status = f"model_load_error: {e}"


@app.route("/", methods=["GET"])
def index():
    # Show model status to the user on the page
    return render_template("index.html", model_status=model_status)


@app.route("/predict", methods=["POST"])
def predict():
    global model, scaler, feature_columns, model_status

    # If model isn't ready, redirect to index with a flash message
    if model is None:
        flash("Model is not ready. Check server logs or ensure creditcard.csv is present. Error: " + str(model_status))
        return render_template("index.html", model_status=model_status)

    # Get Time and Amount
    try:
        time_val = float(request.form.get("Time", 0) or 0)
        amount_val = float(request.form.get("Amount", 0) or 0)
    except ValueError:
        flash("Time and Amount must be numeric.")
        return render_template("index.html", model_status=model_status)

    sample = {"Time": time_val, "Amount": amount_val}
    for i in range(1, 29):
        key = f"V{i}"
        val = request.form.get(key, "")
        try:
            sample[key] = float(val) if (val not in ("", None)) else 0.0
        except ValueError:
            sample[key] = 0.0

    try:
        X_new = preprocess_single(sample, scaler, feature_columns)
        prob = model.predict_proba(X_new)[0][1]
        pred = int(model.predict(X_new)[0])
        label = "Fraud" if pred == 1 else "Legitimate"
        icon = "🚨" if pred == 1 else "✅"
        return render_template("result.html", probability=f"{prob:.4f}", prediction_label=label, icon=icon, model_status=model_status)
    except Exception as e:
        tb = traceback.format_exc()
        flash(f"Prediction error: {e}")
        return render_template("index.html", model_status=f"prediction_error: {e}\n{tb}")


if __name__ == "__main__":
    # Helpful message when running locally
    print("Starting Flask app. If model is not ready, check creditcard.csv presence or console logs.")
    app.run(debug=True, host="0.0.0.0", port=5000)
