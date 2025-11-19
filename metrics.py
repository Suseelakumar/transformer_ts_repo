import numpy as np

def mase(y_true, y_pred, y_train=None, seasonality=1, eps=1e-8):
    # y_true, y_pred: arrays shape (h,) or (n,h)
    # y_train: in-sample training series used to compute scale (if provided)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if y_train is None:
        # fallback scale: mean absolute difference of y_true
        if y_true.ndim == 1:
            scale = np.mean(np.abs(np.diff(y_true))) if y_true.size>1 else eps
        else:
            # flatten
            scale = np.mean(np.abs(np.diff(y_true.flatten())))
    else:
        scale = np.mean(np.abs(np.diff(y_train)))
    scale = max(scale, eps)
    return np.mean(np.abs(y_true - y_pred) / scale)

def smape(y_true, y_pred, eps=1e-8):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.maximum(denom, eps)
    return 100.0 * np.mean(np.abs(y_true - y_pred) / denom)

def rmse(y_true, y_pred):
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred))**2))
