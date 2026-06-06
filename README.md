# 🏠 House Price Prediction using Linear Regression

A complete end-to-end Machine Learning web application that predicts house prices based on key property features using **Linear Regression** from scikit-learn, served via a **Flask** web application.

---

## 📌 Project Overview

This project demonstrates a full ML pipeline:

- Synthetic dataset generation (1 000 + records)
- Data preprocessing (missing values, duplicates, feature selection)
- Model training & evaluation (R², MSE, MAE)
- Visualisation (scatter plots, correlation heatmap)
- Interactive Flask web UI for real-time price prediction

---

## ✨ Features

| Feature | Details |
|---|---|
| Dataset | 1 000 synthetic records with 5 features + price |
| Algorithm | Linear Regression (scikit-learn) |
| Evaluation | R² Score, MSE, MAE, RMSE |
| Visualisations | Area vs Price · Actual vs Predicted · Correlation Heatmap |
| Web Interface | Responsive Flask UI with modern card design |
| Persistence | Model saved/loaded via joblib |

---

## 📁 Project Structure

```
House_Price_Prediction/
│
├── dataset/
│   └── house_prices.csv        # Synthetic dataset (1 000 rows)
│
├── models/
│   └── house_price_model.pkl   # Saved model (created by train_model.py)
│
├── templates/
│   └── index.html              # Flask HTML template
│
├── static/
│   ├── style.css               # CSS stylesheet
│   ├── area_vs_price.png       # Plot (created by train_model.py)
│   ├── actual_vs_predicted.png # Plot (created by train_model.py)
│   └── correlation_heatmap.png # Plot (created by train_model.py)
│
├── app.py                      # Flask web application
├── train_model.py              # ML training script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── .gitignore
```

---

## ⚙️ Installation & Usage

### 1 · Create and activate Conda environment

```bash
conda create -n houseprice python=3.11
conda activate houseprice
```

### 2 · Install dependencies

```bash
pip install -r requirements.txt
```

### 3 · Train the model

```bash
python train_model.py
```

This will:
- Load `dataset/house_prices.csv`
- Preprocess and train the Linear Regression model
- Print R², MSE, MAE metrics to the terminal
- Save `models/house_price_model.pkl`
- Save three plots inside `static/`

### 4 · Start the Flask server

```bash
python app.py
```

### 5 · Open the app

```
http://127.0.0.1:5000
```

---

## 🖼️ Screenshots

> Add screenshots here after running the app.

---

## 📊 Model Performance (typical)

| Metric | Value |
|---|---|
| R² Score | ~0.97 |
| MAE | ~₹ 60 000 |
| RMSE | ~₹ 90 000 |

*(Values vary slightly due to random data generation.)*

---

## 🚀 Future Enhancements

- [ ] Add more features: location, floor, furnishing status
- [ ] Try Ridge / Lasso / Random Forest regression
- [ ] Deploy to Heroku / Render / AWS
- [ ] Add city-wise price filters
- [ ] Integrate real estate APIs for live data
- [ ] Add authentication for saved predictions

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| ML | scikit-learn |
| Data | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| Web Framework | Flask |
| Model Persistence | joblib |
| Frontend | HTML5, CSS3 |

---

## 👤 Author

Built as an internship submission project.  
Feel free to fork, star ⭐, and contribute!
