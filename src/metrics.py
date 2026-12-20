import numpy as np

def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Logarithmic Error with non-negative prediction clipping."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.clip(np.asarray(y_pred, dtype=np.float64), a_min=0.0, a_max=None)
    return float(np.sqrt(np.mean((np.log1p(y_pred_arr) - np.log1p(y_true_arr)) ** 2)))


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Mean Pinball (Quantile) Loss for a given target quantile tau in (0, 1)."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be between 0 and 1, got {quantile}")
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.clip(np.asarray(y_pred, dtype=np.float64), a_min=0.0, a_max=None)
    error = y_true_arr - y_pred_arr
    return float(np.mean(np.maximum(quantile * error, (quantile - 1.0) * error)))


def interval_coverage(
    y_true: np.ndarray, y_lower: np.ndarray, y_upper: np.ndarray
) -> float:
    """Fraction of actual values falling inside [y_lower, y_upper]."""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    lower_arr = np.asarray(y_lower, dtype=np.float64)
    upper_arr = np.asarray(y_upper, dtype=np.float64)
    return float(np.mean((y_true_arr >= lower_arr) & (y_true_arr <= upper_arr)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (fraction; multiply by 100 for %)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.sum(np.abs(y_true))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def signed_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized signed bias: >0 means over-forecasting, <0 means under-forecasting."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.sum(np.abs(y_true))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(y_pred - y_true) / denom)


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    seasonality: int = 7,
) -> float:
    """Mean Absolute Scaled Error relative to in-sample seasonal-naive benchmark."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    if len(y_train) <= seasonality:
        return float("nan")
    naive_mae = np.mean(np.abs(y_train[seasonality:] - y_train[:-seasonality]))
    if naive_mae == 0.0:
        return float("nan")
    forecast_mae = np.mean(np.abs(y_true - y_pred))
    return float(forecast_mae / naive_mae)