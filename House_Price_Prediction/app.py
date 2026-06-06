"""
app.py
------
House Price Prediction - Flask Web Application
Run: python app.py  →  open http://127.0.0.1:5000
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "house_price_model.pkl")

# ── Load Model ────────────────────────────────────────────────────────────────
def load_model():
    """Load the trained model and scaler from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model file not found. Please run  python train_model.py  first."
        )
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["scaler"], bundle["features"]

try:
    model, scaler, feature_names = load_model()
    MODEL_READY = True
    print("[app.py] Model loaded successfully.")
except FileNotFoundError as e:
    MODEL_READY = False
    print(f"[app.py] WARNING: {e}")

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    """Render the main prediction page."""
    return render_template("index.html", model_ready=MODEL_READY)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept form data, validate inputs, run prediction, return result.
    Handles both regular form POST and AJAX JSON requests.
    """
    if not MODEL_READY:
        error_msg = "Model is not loaded. Run train_model.py first."
        if request.is_json:
            return jsonify({"error": error_msg}), 503
        return render_template("index.html", error=error_msg, model_ready=False)

    try:
        # ── Parse inputs ──────────────────────────────────────────────────
        area      = float(request.form.get("area",      0))
        bedrooms  = float(request.form.get("bedrooms",  0))
        bathrooms = float(request.form.get("bathrooms", 0))
        parking   = float(request.form.get("parking",  0))
        age       = float(request.form.get("age",       0))

        # ── Basic validation ──────────────────────────────────────────────
        if area <= 0:
            raise ValueError("Area must be greater than 0.")
        if bedrooms < 1 or bedrooms > 20:
            raise ValueError("Bedrooms must be between 1 and 20.")
        if bathrooms < 1 or bathrooms > 20:
            raise ValueError("Bathrooms must be between 1 and 20.")
        if parking < 0 or parking > 10:
            raise ValueError("Parking spots must be between 0 and 10.")
        if age < 0 or age > 100:
            raise ValueError("Age must be between 0 and 100 years.")

        # ── Predict ───────────────────────────────────────────────────────
        features = np.array([[area, bedrooms, bathrooms, parking, age]])
        features_scaled = scaler.transform(features)
        predicted_price = model.predict(features_scaled)[0]

        # Ensure non-negative price
        predicted_price = max(predicted_price, 0)

        # Format price for display
        formatted_price = f"₹ {predicted_price:,.0f}"
        formatted_lakhs = f"₹ {predicted_price / 1_00_000:.2f} Lakhs"

        return render_template(
            "index.html",
            model_ready=MODEL_READY,
            prediction=formatted_price,
            prediction_lakhs=formatted_lakhs,
            input_area=area,
            input_bedrooms=int(bedrooms),
            input_bathrooms=int(bathrooms),
            input_parking=int(parking),
            input_age=int(age),
        )

    except ValueError as ve:
        return render_template(
            "index.html",
            model_ready=MODEL_READY,
            error=str(ve),
        )
    except Exception as ex:
        return render_template(
            "index.html",
            model_ready=MODEL_READY,
            error=f"An unexpected error occurred: {ex}",
        )


@app.route("/health")
def health():
    """Simple health-check endpoint."""
    return jsonify({"status": "ok", "model_loaded": MODEL_READY})


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  House Price Prediction App")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 55 + "\n")
    app.run(debug=True)
