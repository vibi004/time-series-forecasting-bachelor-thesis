import numpy as np
import pandas as pd


class ARIMAModel:
    """Minimal ARIMA wrapper with a unified fit / predict interface."""

    def __init__(self, order=(1, 1, 1)):
        self.order = order
        self.name = f"arima_{order[0]}{order[1]}{order[2]}"
        self._fitted_model = None

    def fit(self, y_train: pd.Series):
        from statsmodels.tsa.arima.model import ARIMA

        self._fitted_model = ARIMA(
            y_train,
            order=self.order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()

    def predict(self, horizon: int) -> np.ndarray:
        if self._fitted_model is None:
            raise RuntimeError("Model not fitted yet.")

        return np.asarray(self._fitted_model.forecast(steps=int(horizon)))
