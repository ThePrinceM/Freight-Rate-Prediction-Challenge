# Freight Rate Prediction Challenge

Machine Learning Engineer assessment solution for freight-rate prediction.

## Overview

The objective is to predict `posted_rate` for freight loads using the supplied labeled development data and then generate predictions for every load in the supplied validation dataset.

The assessment provides:

* `data/train_test.csv` — labeled development data
* `data/validation.csv` — 12,000 loads requiring final predictions
* `data/december_chart_inputs.csv` — fixed December scenario used to generate the required prediction chart

The assessment requires the validation predictions to be saved as:

```text
validation_predictions.csv
```

with exactly:

```text
load_id,predicted_rate
```

The provided `score.py` is used to validate the submission files and generate the fixed December chart.

## Final Approach

The solution follows this workflow:

```text
Data inspection
      ↓
Data-quality analysis
      ↓
Feature engineering
      ↓
Chronological validation
      ↓
Baseline
      ↓
CatBoost vs LightGBM
      ↓
Rolling temporal validation
      ↓
Select LightGBM
      ↓
Retrain on all labeled development data
      ↓
Generate validation + December predictions
      ↓
QA checks
      ↓
Official scorer
```

## Dataset

### Development data

* Rows: 48,000
* Date range: 2025-01-01 to 2025-10-31
* Target: `posted_rate`

### Final validation data

* Rows: 12,000
* Date range: 2025-11-01 to 2025-12-31
* Identifier: `load_id`

### December scenario

The December input contains 31 daily rows for a fixed scenario:

* Pickup: Lexington
* Delivery: Fort Wayne
* Distance: 360 miles
* Equipment: Dry Van
* Weight: 32,000 lb
* Date: December 1–31, 2025

Only the date changes across the December rows.

## Data Quality

The development data contained:

* 374 missing `market_index` values
* 300 missing `weight` values
* 292 negative `weight` values

The validation data contained:

* 249 missing `market_index` values
* 165 missing `weight` values
* 145 negative `weight` values

Negative weights were treated as invalid domain values. The pipeline creates a `weight_invalid` indicator and converts negative weights to missing rather than deleting the observations.

The validation data also contains pickup and delivery locations that were not observed in the development data. The prediction pipeline does not rely on every validation category having appeared during training.

## Feature Engineering

The model uses the supplied numerical and categorical features together with engineered features.

### Original features

* `pickup`
* `delivery`
* `pickup_lat`
* `pickup_lon`
* `delivery_lat`
* `delivery_lon`
* `distance`
* `equipment`
* `weight`
* `market_index`
* `quote_signal`

### Engineered features

* `route`
* `lat_diff`
* `lon_diff`
* `geo_distance`
* `year`
* `month`
* `day`
* `day_of_week`
* `day_of_year`
* `week_of_year`
* `month_sin`
* `month_cos`
* `dow_sin`
* `dow_cos`
* `weight_invalid`

The target `posted_rate` is excluded from the model inputs.

## Validation Strategy

A random train/test split was not used as the primary evaluation strategy because the final prediction period occurs after the labeled development period.

### Main chronological holdout

Training:

```text
2025-01-01 → 2025-08-31
38,477 rows
```

Validation:

```text
2025-09-01 → 2025-10-31
9,523 rows
```

### Rolling temporal validation

Additional future-oriented validation periods were evaluated:

```text
January–July  → August
January–August → September
January–September → October
```

This was used to check whether model selection remained stable across different future months.

## Model Comparison

A median-rate baseline was established before evaluating machine-learning models.

### Main temporal holdout

| Model           |        MAE |       RMSE |         R² |
| --------------- | ---------: | ---------: | ---------: |
| Median baseline |    1148.92 |    1569.42 |    -0.0576 |
| CatBoost        |     120.95 |     638.22 |     0.8251 |
| **LightGBM**    | **111.64** | **635.28** | **0.8267** |

### Rolling temporal validation

| Model        | Average MAE | Average RMSE | Average R² |
| ------------ | ----------: | -----------: | ---------: |
| CatBoost     |      131.11 |       632.39 |     0.8243 |
| **LightGBM** |  **114.93** |   **627.59** | **0.8269** |

LightGBM was selected because it consistently outperformed CatBoost across the main chronological holdout and all three rolling temporal validation periods.

## Final Model

The selected LightGBM model was retrained using all 48,000 labeled development rows.

The trained model is saved at:

```text
outputs/final_lightgbm.txt
```

## Project Structure

```text
freight-rate-ml-assessment/
│
├── data/
├── outputs/
├── reports/
├── scorer_results/
├── src/
│
├── README.md
├── requirements.txt
├── score.py
├── validation_predictions.csv
└── Freight-Rate-Prediction-Report(Prince_Maurya).pdf
```

### Source files

| File                         | Purpose                                       |
| ---------------------------- | --------------------------------------------- |
| `src/config.py`              | Project paths and configuration               |
| `src/data_loader.py`         | Dataset loading and schema handling           |
| `src/eda.py`                 | Exploratory analysis and data-quality checks  |
| `src/features.py`            | Shared feature-engineering pipeline           |
| `src/evaluate.py`            | Regression metrics                            |
| `src/train.py`               | Baseline and model comparison                 |
| `src/temporal_validation.py` | Rolling temporal validation                   |
| `src/final_model.py`         | Final LightGBM training                       |
| `src/predict.py`             | Validation and December prediction generation |
| `src/qa_predictions.py`      | Final prediction quality checks               |
| `score.py`                   | Supplied assessment scorer                    |

## Environment Setup

Python virtual environment:

```powershell
python -m venv .venv
```

Activate:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Running the Project

### 1. Exploratory data analysis

```powershell
python -m src.eda
```

### 2. Baseline and model comparison

```powershell
python -m src.train
```

### 3. Rolling temporal validation

```powershell
python -m src.temporal_validation
```

### 4. Train the final model

```powershell
python -m src.final_model
```

### 5. Generate predictions

```powershell
python -m src.predict
```

This generates:

```text
outputs/validation_predictions.csv
outputs/december_predictions.csv
```

### 6. Run prediction QA

```powershell
python -m src.qa_predictions
```

### 7. Run the official scorer

```powershell
python score.py --predictions validation_predictions.csv --december-predictions outputs\december_predictions.csv
```

A successful run validates the 12,000 final predictions, validates the 31 December predictions, and creates:

```text
scorer_results/candidate_december.png
```

## Final Outputs

### Submission prediction file

```text
validation_predictions.csv
```

Required columns:

```text
load_id,predicted_rate
```

The final file contains 12,000 predictions and passed the supplied structural validation.

### December prediction file

```text
outputs/december_predictions.csv
```

Contains the completed 31-day December scenario.

### December chart

```text
scorer_results/candidate_december.png
```

### Assessment report

```text
Freight-Rate-Prediction-Report(Prince_Maurya).pdf
```

## Final Prediction QA

The generated validation predictions were checked for:

* exactly 12,000 rows
* matching validation ID order
* duplicate IDs
* missing predictions
* non-positive predictions

The December predictions were checked for:

* exactly 31 rows
* December 1–31, 2025 dates
* duplicate dates
* missing predictions
* non-positive predictions

All checks passed.

## Notes on Final Evaluation

The supplied scorer validates the structure and validity of the submitted prediction files and creates the fixed December chart.

The final predictive performance of the 12,000 assessment loads is calculated by Spotter after submission.

## Submission

The repository contains:

* solution source code
* dependencies
* run instructions
* `validation_predictions.csv`
* assessment report
* fixed December chart
* supporting model and validation outputs
* supplied scorer
