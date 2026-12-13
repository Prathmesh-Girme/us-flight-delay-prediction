\# US Flight Delay Prediction System



An end-to-end Machine Learning project that predicts flight arrival delays using historical US airline operational data published by the \*\*Bureau of Transportation Statistics (BTS)\*\*.



The project implements two prediction stages:

\- \*\*Pre-Departure Prediction:\*\* Estimates the likelihood of an arrival delay before the flight departs, using scheduled flight information.

\- \*\*Post-Departure Prediction:\*\* Updates the prediction immediately after wheels-off, using actual departure and taxi-out information.



\## Key Features



\- Pre-departure and post-departure delay classification.

\- Arrival delay regression in minutes.

\- Historical flight data processing and feature engineering.

\- Cyclical encoding of time-based features.

\- Separate preprocessing pipelines for both prediction stages.

\- Evaluation on unseen 2025 flight data.

\- Interactive Streamlit web application.

\- Model performance dashboard.



\## Machine Learning Models



| Prediction Stage | Task | Model |

|---|---|---|

| Pre-Departure | Classification | SGDClassifier |

| Pre-Departure | Regression | SGDRegressor |

| Post-Departure | Classification | SGDClassifier |

| Post-Departure | Regression | SGDRegressor |



\## Dataset and Evaluation Strategy



\- Data source: US BTS Reporting Carrier On-Time Performance.

\- Historical period: January 2022 – December 2025.

\- Training data: 2022–2024.

\- Independent test data: 2025.



The 2025 dataset was excluded from model training and used for final evaluation.



\## Final Test Results (2025)



\### Classification



| Metric | Pre-Departure | Post-Departure |

|---|---:|---:|

| Accuracy | 58.31% | 93.41% |

| Precision | 29.95% | 83.58% |

| Recall | 64.88% | 87.71% |

| F1 Score | 40.98% | 85.60% |

| ROC-AUC | 0.639 | 0.963 |



\### Regression



| Metric | Pre-Departure | Post-Departure |

|---|---:|---:|

| MAE | 25.13 min | 7.55 min |

| RMSE | 60.56 min | 11.25 min |

| R² | -0.028 | 0.965 |



\*\*Note:\*\* Pre-departure regression performance is weak and requires further improvement. Post-departure regression performs substantially better. These results reflect historical test data, not guaranteed real-world prediction accuracy.



\## Technology Stack



\- Python

\- Pandas and NumPy

\- Scikit-learn

\- SciPy

\- Joblib

\- Streamlit

\- Git and GitHub



\## Run Locally



Clone the repository:



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd Flight-Delay-Prediction

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Start the application:



```bash

streamlit run app.py

```



\## Project Structure



```text

Flight-Delay-Prediction/

│

├── app.py

├── requirements.txt

├── .gitignore

├── README.md

│

├── models/

│   ├── preprocessing\_artifacts.joblib

│   └── final\_2022\_2024/

│       ├── final\_pre\_departure\_classifier.joblib

│       ├── final\_pre\_departure\_regressor.joblib

│       ├── final\_post\_departure\_classifier.joblib

│       ├── final\_post\_departure\_regressor.joblib

│       └── final\_model\_metadata.json

│

└── reports/

```



\## Limitations



\- Predictions are based on historical operational patterns.

\- Pre-departure regression requires further improvement.

\- The application is a demonstration project and does not use live airline operational feeds.

\- Predictions are estimates and should not be treated as guaranteed outcomes.



\## Author



Developed as an independent end-to-end machine learning project to explore flight operations analytics, predictive modelling, and interactive ML deployment.

