import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

HORIZONS = [1, 7, 30]
PRED_LEN = max(HORIZONS)

def series_to_tsdf(y: pd.Series, item_id: str) -> TimeSeriesDataFrame:
    df = pd.DataFrame({"timestamp": y.index, "target": y.values})
    df["item_id"] = item_id
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return TimeSeriesDataFrame.from_data_frame(
        df,
        id_column="item_id",
        timestamp_column="timestamp",
    )

def fit_chronos2_finetuned(train_tsdf, out_path: str):
    predictor = TimeSeriesPredictor(
        prediction_length=PRED_LEN,
        target="target",
        eval_metric="MASE",
        path=out_path,
    ).fit(
        train_data=train_tsdf,
        hyperparameters={
            "Chronos2": [
                {"ag_args": {"name_suffix": "ZeroShot"}},
                {"fine_tune": True, "ag_args": {"name_suffix": "FineTuned"}},
            ]
        },
        enable_ensemble=False,
    )
    return predictor
