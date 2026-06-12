# Energy Consumption Predictor - Green AI

## Overview

A Machine Learning-based Energy Consumption Forecasting System built using the PJM Hourly Energy Consumption Dataset.

The project predicts future electricity demand using time-series forecasting techniques, cyclical feature engineering, and ensemble machine learning models.

The solution helps smart-grid operators reduce over-generation, improve demand planning, and minimize carbon emissions.

---

## Business Problem

Accurate energy demand forecasting is critical for power grid management.

- Underestimating demand can lead to blackouts.
- Overestimating demand can cause energy waste and increased operational costs.

This project addresses both challenges using machine learning and time-series forecasting.

---

## Dataset

Dataset: PJM Hourly Energy Consumption

File Used:

AEP_hourly.csv

Source:
https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption

### Dataset Statistics

- Records: 121,273+
- Period: 2004 - 2018
- Frequency: Hourly
- Target Variable: AEP_MW

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Time Series Forecasting
- Feature Engineering

---

## Project Pipeline

### Phase 1: Smart Meter Data Loading

- Load AEP hourly energy consumption data
- Parse datetime information
- Analyze demand statistics

### Phase 2: Cyclical Time Encoding

Created:

- Hour
- Day of Week
- Month
- Quarter
- Year
- Weekend Indicator

Applied cyclical transformations:

- Hour Sin/Cos
- Month Sin/Cos
- Day-of-Week Sin/Cos

### Phase 3: Weather Feature Integration

Generated synthetic weather features:

- Temperature
- Humidity

Applied clipping and normalization.

### Phase 4: Multi-Model Training

Models Evaluated:

- Ridge Regression
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Extra Trees Regressor

Validation Strategy:

- TimeSeriesSplit Cross Validation

Metrics:

- RMSE
- MAPE

### Phase 5: 24-Hour Forecasting

Implemented recursive forecasting pipeline.

Forecast Horizons:

- 1 Hour Ahead
- 6 Hours Ahead
- 12 Hours Ahead
- 24 Hours Ahead

### Phase 6: Grid Operator Dashboard

Displays:

- Current Demand
- Forecast Demand
- Peak Demand
- Error Percentage

### Phase 7: Environmental Impact Calculator

Estimated:

- CO₂ savings
- Annual environmental impact
- Equivalent tree absorption

### Phase 8: Production Deployment Plan

Includes:

- Model Monitoring
- Retraining Strategy
- Business Impact Analysis
- Deployment Architecture

---

## Model Performance

| Model | RMSE | MAPE (%) |
|---------|---------|---------|
| ExtraTrees | 195.11 | 0.93 |
| RandomForest | 208.69 | 1.00 |
| GradientBoosting | 291.11 | 1.44 |
| Ridge | 420.83 | 2.08 |
| LinearRegression | 420.83 | 2.08 |

### Best Model

Extra Trees Regressor

### Final Performance

- RMSE: 195.11 MW
- MAPE: 0.93%

Target Requirement:

- MAPE ≤ 5%

Achieved:

- MAPE = 0.93%

---

## Environmental Impact

Annual CO₂ Savings:

1604.88 tonnes

Equivalent Trees:

76,423 trees

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Energy-Consumption-Predictor-Green-AI.git
```

Move into project directory:

```bash
cd Energy-Consumption-Predictor-Green-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python energy_predictor.py
```

---

## Project Structure

```text
Energy-Consumption-Predictor-Green-AI
│
├── energy_predictor.py
├── requirements.txt
├── README.md
├── screenshots/
└── .gitignore
```

---

## Key Results

- Achieved 0.93% MAPE
- Forecasted energy demand 24 hours ahead
- Reduced energy planning uncertainty
- Estimated annual CO₂ reduction impact
- Demonstrated Green AI application in smart grids

---

## Resume Highlight

Achieved 0.93% MAPE on 24-hour energy demand forecasting using ensemble machine learning and cyclical time-series feature engineering across 121K+ smart-grid records.

---

## Author

Malathi M

Computer Science Engineer

Machine Learning | Java | Full Stack Development | AI Applications
