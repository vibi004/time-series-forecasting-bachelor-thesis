import numpy as np
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from models.fm.helper import series_to_tsdf


class Chronos2FineTunedModel:
    """
    Wrapper for the Chronos2 foundation model with optional fine-tuning.

    Provides a unified interface (`fit`, `predict`, `predict_multi`) used
    in the rolling evaluation of the bachelor thesis.
    """

    def __init__(
        self,
        dataset_name: str,
        pred_len: int,
        ag_model_dir: str,
        fine_tune_lr: float = 1e-4,
        fine_tune_steps: int = 500,
        retrain_every: int | None = None,
    ):
        self.name = "chronos2_finetuned"
        self.dataset_name = dataset_name
        self.pred_len = int(pred_len)
        self.ag_model_dir = ag_model_dir

        self.fine_tune_lr = fine_tune_lr
        self.fine_tune_steps = fine_tune_steps
        self.retrain_every = retrain_every

        self.predictor: TimeSeriesPredictor | None = None
        self.last_context_tsdf: TimeSeriesDataFrame | None = None

        self._fit_calls = 0
        self._cached_pred_len: int | None = None
        self._cached_pred: np.ndarray | None = None

    def _train_predictor(self, y_train: pd.Series):
        train_tsdf = series_to_tsdf(y_train, item_id=self.dataset_name)

        return TimeSeriesPredictor(
            target="target",
            prediction_length=self.pred_len,
            path=self.ag_model_dir,
        ).fit(
            train_data=train_tsdf,
            hyperparameters={
                "Chronos2": [{
                    "fine_tune": True,
                    "fine_tune_lr": self.fine_tune_lr,
                    "fine_tune_steps": self.fine_tune_steps,
                }]
            },
            enable_ensemble=False,
        )

    def fit(self, y_train: pd.Series):
        self.last_context_tsdf = series_to_tsdf(y_train, item_id=self.dataset_name)
        self._cached_pred_len = None
        self._cached_pred = None

        # Skip fine-tuning for very short series
        min_len = max(3 * self.pred_len, 50)
        if len(y_train) < min_len:
            return

        self._fit_calls += 1

        if (
            self.predictor is None
            or (self.retrain_every is not None and self._fit_calls % self.retrain_every == 0)
        ):
            self.predictor = self._train_predictor(y_train)

    def predict_multi(self, h_max: int) -> np.ndarray:
        h_max = int(h_max)

        if self.predictor is None or self.last_context_tsdf is None:
            raise RuntimeError("Model not fitted yet.")

        if self._cached_pred is not None and self._cached_pred_len == h_max:
            return self._cached_pred

        pred_tsdf = self.predictor.predict(self.last_context_tsdf)
        dfp = (
            pred_tsdf.reset_index()
            .query("item_id == @self.dataset_name")
            .sort_values("timestamp")
        )

        if "mean" not in dfp.columns:
            raise RuntimeError("Expected 'mean' column in predictions.")

        yhat = dfp["mean"].values.astype(float)

        if len(yhat) < h_max:
            raise RuntimeError(
                f"pred_len too small (pred_len={self.pred_len}, h_max={h_max})."
            )

        out = np.asarray(yhat[:h_max], dtype=float)

        self._cached_pred_len = h_max
        self._cached_pred = out
        return out

    def predict(self, h: int) -> np.ndarray:
        return self.predict_multi(int(h))[: int(h)]
