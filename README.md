
# 🛡️ Cyber Crime Analysis & Prediction

A machine learning-powered web application for
cyber crime analysis and future case prediction.

## Features

- Interactive Cyber Crime Dashboard
- State-wise Crime Analysis
- Crime Category Heatmap
- Future Crime Prediction (2026–2030)
- Machine Learning Performance Evaluation
- CSV Dataset Upload and Download
- Professional Dark Theme

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Joblib

## Model Performance

- Algorithm: Ridge Regression
- R2 Score: 0.9827
- MAE: 207.21
- RMSE: 287.98

## Run Locally

```bash
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
python -m streamlit run app.py
```

## Dataset

1320 synthetic records covering 15 Indian
states/UTs and 8 cyber crime categories.

## Disclaimer

This project is intended for educational purposes.
The dataset is synthetic and predictions are not
official government crime forecasts.
