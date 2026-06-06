"""
train_model.py
--------------
House Price Prediction - Model Training Script
Trains a Linear Regression model, evaluates it, generates visualisations,
and saves the trained model to models/house_price_model.pkl
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (no display required)
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "dataset", "house_prices.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models",  "house_price_model.pkl")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(os.path.join(BASE_DIR, "models"),  exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# ── 1. Load Dataset ───────────────────────────────────────────────────────────
print("=" * 60)
print("  House Price Prediction - Model Training")
print("=" * 60)

print("\n[1] Loading dataset ...")
df = pd.read_csv(DATA_PATH)
print(f"    Shape : {df.shape}")

# ── 2. Data Preprocessing ─────────────────────────────────────────────────────
print("\n[2] Preprocessing ...")

# Check for duplicates
n_dup = df.duplicated().sum()
print(f"    Duplicates found : {n_dup}")
df.drop_duplicates(inplace=True)

# Handle missing values
print(f"    Missing values   :\n{df.isnull().sum()}")
df.fillna(df.median(numeric_only=True), inplace=True)

# Dataset statistics
print("\n[3] Dataset statistics :")
print(df.describe().to_string())

# ── 3. Feature Selection ──────────────────────────────────────────────────────
FEATURES = ["area", "bedrooms", "bathrooms", "parking", "age"]
TARGET   = "price"

X = df[FEATURES]
y = df[TARGET]

# ── 4. Train / Test Split ─────────────────────────────────────────────────────
print("\n[4] Splitting data (80 / 20) ...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"    Train samples : {len(X_train)}")
print(f"    Test  samples : {len(X_test)}")

# ── 5. Scale Features ─────────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 6. Train Model ────────────────────────────────────────────────────────────
print("\n[5] Training Linear Regression model ...")
model = LinearRegression()
model.fit(X_train, y_train)
print("    Model trained successfully.")

# ── 7. Evaluation ─────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

r2  = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\n[6] Evaluation Metrics :")
print(f"    R² Score              : {r2:.4f}")
print(f"    Mean Squared Error    : {mse:,.2f}")
print(f"    Mean Absolute Error   : {mae:,.2f}")
print(f"    Root MSE              : {np.sqrt(mse):,.2f}")

# ── 8. Save Model + Scaler ────────────────────────────────────────────────────
print("\n[7] Saving model to", MODEL_PATH)
joblib.dump({"model": model, "scaler": scaler, "features": FEATURES}, MODEL_PATH)
print("    Saved successfully.")

# ── 9. Visualisations ─────────────────────────────────────────────────────────
print("\n[8] Generating visualisations ...")

plt.style.use("seaborn-v0_8-darkgrid")
PALETTE = "#4F6EF7"

# 9a. Area vs Price Scatter Plot
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(df["area"], df["price"] / 1_000, alpha=0.45, color=PALETTE,
           edgecolors="white", linewidths=0.4, s=40)
ax.set_xlabel("Area (sq ft)", fontsize=13)
ax.set_ylabel("Price (₹ thousands)", fontsize=13)
ax.set_title("Area vs House Price", fontsize=15, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(STATIC_DIR, "area_vs_price.png"), dpi=130)
plt.close(fig)
print("    Saved: static/area_vs_price.png")

# 9b. Actual vs Predicted Prices
fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(y_test / 1_000, y_pred / 1_000, alpha=0.55, color="#E86858",
           edgecolors="white", linewidths=0.4, s=40, label="Predictions")
min_val = min(y_test.min(), y_pred.min()) / 1_000
max_val = max(y_test.max(), y_pred.max()) / 1_000
ax.plot([min_val, max_val], [min_val, max_val], "k--", lw=1.4, label="Perfect fit")
ax.set_xlabel("Actual Price (₹ thousands)", fontsize=13)
ax.set_ylabel("Predicted Price (₹ thousands)", fontsize=13)
ax.set_title("Actual vs Predicted House Prices", fontsize=15, fontweight="bold")
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(STATIC_DIR, "actual_vs_predicted.png"), dpi=130)
plt.close(fig)
print("    Saved: static/actual_vs_predicted.png")

# 9c. Feature Correlation Heatmap
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[FEATURES + [TARGET]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, square=True)
ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(STATIC_DIR, "correlation_heatmap.png"), dpi=130)
plt.close(fig)
print("    Saved: static/correlation_heatmap.png")

print("\n" + "=" * 60)
print("  Training complete!  Run:  python app.py")
print("=" * 60 + "\n")
