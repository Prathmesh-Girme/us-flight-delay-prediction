# ✈️ US Flight Delay Prediction System

An end-to-end machine learning project that predicts flight arrival delays using historical US airline data from the **Bureau of Transportation Statistics (BTS)**.

## 📌 Overview

The system predicts delays at two stages:

| Stage | When | Information Used |
|---|---|---|
| **Pre-Departure** | Before the flight departs | Scheduled flight information |
| **Post-Departure** | Immediately after wheels-off | Actual departure and taxi-out information |

##  Key Features

- Arrival delay classification at both stages
- Arrival delay regression (in minutes)
- Feature engineering with cyclical encoding of time-based features
- Separate preprocessing pipelines for each stage
- Evaluation on unseen 2025 data
- Interactive Streamlit app with a model performance dashboard

## 🧠 Models

| Task | Pre-Departure | Post-Departure |
|---|---|---|
| Classification | SGDClassifier | SGDClassifier |
| Regression | SGDRegressor | SGDRegressor |

## 📊 Dataset

- **Source:** US BTS Reporting Carrier On-Time Performance
- **Period:** January 2022 – December 2025
- **Training data:** 2022–2024
- **Test data:** 2025 (excluded from training)

## 📈 Results (2025 Test Data)

### Classification

| Metric | Pre-Departure | Post-Departure |
|---|---:|---:|
| Accuracy | 58.31% | 93.41% |
| Precision | 29.95% | 83.58% |
| Recall | 64.88% | 87.71% |
| F1 Score | 40.98% | 85.60% |
| ROC-AUC | 0.639 | 0.963 |

### Regression

| Metric | Pre-Departure | Post-Departure |
|---|---:|---:|
| MAE | 25.13 min | 7.55 min |
| RMSE | 60.56 min | 11.25 min |
| R² | -0.028 | 0.965 |

> **Note:** Pre-departure regression is weak and needs improvement. Post-departure regression performs substantially better.

## 🛠️ Tech Stack

- **Language:** Python
- **Data and ML:** Pandas, NumPy, SciPy, Scikit-learn, Joblib
- **Web app:** Streamlit
- **Version control:** Git, GitHub

## 🚀 Getting Started

```bash
# Clone the repository
git clone YOUR_GITHUB_REPOSITORY_URL
cd Flight-Delay-Prediction

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 📁 Project Structure

```text
Flight-Delay-Prediction/
├── app.py
├── requirements.txt
├── .gitignore
├── README.md
├── models/
│   ├── preprocessing_artifacts.joblib
│   └── final_2022_2024/
│       ├── final_pre_departure_classifier.joblib
│       ├── final_pre_departure_regressor.joblib
│       ├── final_post_departure_classifier.joblib
│       ├── final_post_departure_regressor.joblib
│       └── final_model_metadata.json
└── reports/
```

## ⚠️ Limitations

- Predictions rely on historical operational patterns.
- The app is a demonstration and does not use live airline feeds.
- Predictions are estimates, not guaranteed outcomes.

## 👤 Author

Developed as an independent end-to-end machine learning project exploring flight operations analytics, predictive modelling and interactive ML deployment.
