# Predictive Maintenance System

An end-to-end Machine Learning project that predicts potential machine failures using operating-condition data. The project includes data analysis, model training, evaluation, and an interactive Streamlit dashboard.

## Project Overview

Unexpected machine failures can cause production delays and maintenance costs. This project uses machine learning to identify potential failures based on machine operating conditions.

The application allows users to enter machine parameters and receive a predicted failure probability and risk classification.
## Application Preview
## 📸 Application Preview

![Predictive Maintenance Dashboard](assets/dashboard.png)


## Dataset

- **Source:** UCI Machine Learning Repository
- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Records:** 10,000
- **Target:** Machine Failure

Note: The AI4I 2020 dataset is synthetic and does not represent actual industrial production records.

## Features Used

- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear
- Machine Type

## Machine Learning Workflow

1. Data loading and exploration
2. Data quality checks
3. Feature selection and preprocessing
4. Stratified train-test split
5. Model training and comparison
6. Hyperparameter tuning
7. Decision threshold selection
8. Model evaluation
9. Model serialization using Joblib
10. Interactive application development using Streamlit

## Models Evaluated

- Logistic Regression
- Decision Tree
- Random Forest

The final model is a tuned Random Forest classifier.

## Model Performance

**Test-set results at a decision threshold of 0.40:**

| Metric | Result |
|---|---:|
| Average Precision | 0.667 |
| Failure Precision | 0.38 |
| Failure Recall | 0.87 |
| Failure F1-score | 0.53 |
| Accuracy | Approximately 95% |

Confusion Matrix:

| | Predicted Healthy | Predicted Failure |
|---|---:|---:|
| Actual Healthy | 1836 | 96 |
| Actual Failure | 9 | 59 |

The selected threshold prioritises detecting machine failures, accepting more false alarms in exchange for higher recall.

## Application Features

- Machine operating-condition inputs
- Failure probability prediction
- Machine health assessment
- Interactive Plotly visualisations
- Prediction history
- KPI dashboard
- CSV export

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Joblib, Jupyter Notebook.

## Project Structure

```text
predictive-maintenance-system/
├── app/
│   └── app.py
├── data/
├── models/
├── notebooks/
│   └── 01_data_understanding.ipynb
├── src/
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app/app.py
```

## Limitations

- The dataset is synthetic.
- Predictions are based on the patterns learned from the dataset.
- The model has not been validated on real industrial machine data.
- Predictions should be treated as decision-support signals, not guaranteed failure warnings.

## Author

Developed as an end-to-end Machine Learning portfolio project.