"""Statistical reference: ETS with damped additive trend (no training)."""
import numpy as np

from .. import config as C


def ets_forecast(context: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    model = ExponentialSmoothing(context, trend="add", seasonal=None, damped_trend=True,
                                 initialization_method="estimated")
    forecast = model.fit(optimized=True, use_brute=False).forecast(C.PRED_LENGTH)
    if not np.isfinite(forecast).all():
        raise FloatingPointError("non-finite ETS forecast")
    return forecast
