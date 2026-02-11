import torch
import numpy as np
from chronos import ChronosPipeline


class ChronosModel:
    """
    Wrapper for the Chronos foundation model used for zero-shot time series forecasting.

    Provides a unified `fit` / `predict` interface compatible with the
    rolling evaluation framework used in the bachelor thesis.
    """

    def __init__(self, device: str = "cpu"):
        self.name = "chronos"

        self.pipeline = ChronosPipeline.from_pretrained(
            "amazon/chronos-t5-small",
            device_map=device,
            torch_dtype=torch.float32,
        )
        self.context = None

    def fit(self, y_train):
        """Store the training series as context for forecasting."""
        self.context = torch.tensor(
            y_train.values,
            dtype=torch.float32
        ).unsqueeze(0)

    def predict(self, h: int):
        """Generate an h-step-ahead point forecast."""
        fc = self.pipeline.predict(
            self.context,
            prediction_length=h,
            num_samples=1,
        )

        if isinstance(fc, torch.Tensor):
            fc = fc.detach().cpu().numpy()

        fc = np.asarray(fc)

        # Normalize output shape to (h,)
        if fc.ndim == 0:
            fc = np.repeat(float(fc), h)
        elif fc.ndim > 1:
            fc = fc.mean(axis=tuple(range(fc.ndim - 1)))

        fc = fc.reshape(-1)
        return fc[:h]
