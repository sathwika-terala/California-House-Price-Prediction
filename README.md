# California House Price Prediction API

A Machine Learning project that predicts California house prices using a Random Forest Regressor, served through a REST API built with FastAPI.

## Project Overview

This project uses the California Housing dataset from Scikit-learn to train a Random Forest Regression model. The trained model is integrated with FastAPI to provide individual and batch house price predictions.

## Features

- Exploratory Data Analysis (EDA)
- Random Forest Regression
- Model evaluation using R² Score and Mean Absolute Error (MAE)
- Individual house price prediction
- Batch predictions through CSV file uploads
- Input validation using Pydantic
- Interactive API documentation using Swagger UI

## Tech Stack

- Python
- FastAPI
- Scikit-learn
- Pandas
- Pydantic
- Joblib
- Uvicorn

## Dataset

California Housing Dataset from Scikit-learn.

## Project Structure

- `explore.py` – Exploratory data analysis
- `train.py` – Model training and evaluation
- `main.py` – FastAPI application
- `house_features.joblib` – Saved model feature names
- `requirements.txt` – Project dependencies

**Note:** The trained model file (`house_model.joblib`) is not included in this repository because of its file size. It is generated locally by running `train.py`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sathwika-terala/California-House-Price-Prediction.git
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train.py
```

This generates:
- `house_model.joblib`
- `house_features.joblib`

### 4. Run the FastAPI application

```bash
uvicorn main:app --reload
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Model information |
| POST | `/predict` | Individual house price prediction |
| POST | `/predict-file` | Batch predictions using CSV uploads |

## API Documentation

After starting the application, access the interactive Swagger UI at:

`http://127.0.0.1:8000/docs`

## Author

Sathwika
