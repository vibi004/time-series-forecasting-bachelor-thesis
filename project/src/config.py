from pathlib import Path

DATA_DIR = Path("data")
OUT_DIR  = Path("outputs")

TRAIN_PCT = 0.70
TEST_PCT  = 0.30
STEP_SIZE = 1
STEP_SIZE_SPX = 21
HORIZONS = [1, 7, 30]

ARIMA_ORDER = (1, 1, 1)

PLOT_STYLE = {
    "true_label": "True",
    "pred_label": "Predicted",
    "true_color": "#fc9e19",
    "pred_color": "#44567d",
    "lw_true": 2.4,
    "lw_pred": 2.0,
    "alpha_pred": 0.9,
    "grid_alpha": 0.25,
    "figsize": (12, 4),
}
