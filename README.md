# Bachelor Thesis – Time Series Forecasting

## Analysis and Comparison of Foundation Models and Classical Machine Learning Approaches for Time Series Forecasting

This project was developed as part of a **Bachelor Thesis** at **FH CAMPUS 02**,  
Degree Program: **Business Software Development**.

**Author:** Vanessa Bierbacher  
**Year:** 2026

The goal of this thesis is to systematically compare classical time series and machine learning models with modern **Foundation Models (Chronos)** in terms of forecast accuracy, computational efficiency, and practical applicability.

---

## Project Overview

**Research Focus**
- Time series forecasting on multiple real-world datasets
- Comparison of different model classes
- Evaluation across multiple forecast horizons

**Datasets**
- Three time series datasets (including S&P 500)
- Regularly sampled observations
- Train-test split: 70 % / 30 %

**Forecast Horizons**
- h = 1
- h = 7
- h = 30

**Models**
- ARIMA (baseline)
- Classical machine learning models
- Deep learning models
- Chronos (foundation model, unfitted and fine-tuned)

---

## Evaluation Strategy

Evaluation is performed using **rolling / walk-forward forecasting** to simulate realistic deployment conditions.

**Error Metrics**
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MASE (Mean Absolute Scaled Error)
- sMAPE (Symmetric Mean Absolute Percentage Error)
- Directional Accuracy

**Additional Measurements**
- Runtime (training and inference)
- Resource usage (CPU and memory)

**Conceptual Extension**
- Asymmetric error costs / weighted error  
  → Illustrative example of how forecast errors can be weighted based on economic relevance

---

## Notebook Workflow

The experimental pipeline is implemented using Jupyter notebooks, which were executed sequentially to ensure a consistent and reproducible analysis:

- 00_data_exploration – Exploratory data analysis and visualization

- 01_arima – Baseline forecasting using ARIMA models

- 02_ml – Classical machine learning models

- 03_deep_learning – Deep learning–based forecasting approaches

- 04_chronos – Foundation model inference without fine-tuning

- 05_chronos_fit – Fine-tuning of the Chronos foundation model

- 06_compute_metrics – Calculation of all evaluation metrics

- 07_view_results – Aggregation and visualization of results

- 08_runtime_resource_analysis – Analysis of runtime and resource usage

The notebooks were executed in this order to progressively analyze the data, generate forecasts, and evaluate model performance in a controlled and reproducible workflow.

## Repository Structure

```text
data/
notebooks/
outputs/
  metrics/
    runtime_summaries/
    weighted_error/
  predictions/
    bank/
      arima_111/
      chronos/
      chronos2_finetuned/
      lstm_lb60_hs64_l2_e20_bs64/
      ml_gbdt/
    energy/
      arima_111/
      chronos/
      chronos2_finetuned/
      lstm_lb60_hs64_l2_e20_bs64/
      ml_gbdt/
    spx/
      arima_111/
      chronos/
      chronos2_finetuned/
      lstm_lb60_hs64_l2_e20_bs64/
      ml_gbdt/
src/
  models/
    AutogluonModels/
      chronos2_fit_bank/
        logs/
        models/Chronos2/W0/fine-tuned-ckpt/
        utils/data/
      chronos2_fit_energy/
        logs/
        models/Chronos2/W0/fine-tuned-ckpt/
        utils/data/
      chronos2_fit_spx/
        logs/
        models/Chronos2/W0/fine-tuned-ckpt/
        utils/data/
  dl/
  fm/
  ml/
