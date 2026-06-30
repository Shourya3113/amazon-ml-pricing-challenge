# baseline/smape.py
import numpy as np

def smape(y_true, y_pred, eps=1e-9):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_pred - y_true)
    mask = denom > eps
    res = np.zeros_like(diff)
    res[mask] = diff[mask] / denom[mask]
    res[~mask] = 0.0
    return float(np.mean(res) * 100.0)

if __name__ == "__main__":
    # quick sanity
    print(smape([100,200],[110,190]))
