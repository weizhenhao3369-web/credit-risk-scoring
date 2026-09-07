"""評価指標：与信モデルの実務で使う AUC / KS / PR-AUC / PSI / 校正 / コスト最小閾値"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def ks_stat(y: np.ndarray, p: np.ndarray) -> float:
    """max(TPR - FPR)"""
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    tpr = np.cumsum(y) / y.sum()
    fpr = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(tpr - fpr))


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI: 本番監視用"""
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))


# --- calibration ---
def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> pd.DataFrame:
    y, p = np.asarray(y), np.asarray(p)
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    rows = []
    for b in sorted(set(q)):
        m = q == b
        rows.append({
            "bin": int(b) + 1,
            "pred_mean": float(p[m].mean()),
            "actual_rate": float(y[m].mean()),
            "ratio": float(p[m].mean() / max(y[m].mean(), 1e-9)),
            "n": int(m.sum()),
        })
    return pd.DataFrame(rows)


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """ECE: 分位ごとの |pred - actual| の加重平均"""
    t = calibration_table(y, p, bins)
    w = t["n"] / t["n"].sum()
    return float(np.sum(w * np.abs(t["pred_mean"] - t["actual_rate"])))


# --- threshold ---
# 否決すべき <=> p*cost_fn > (1-p)*cost_fp <=> p > cost_fp/(cost_fp+cost_fn)
# 校正されていればこれが最適。経験値とずれたら校正を疑う
def theoretical_threshold(cost_fp: float, cost_fn: float) -> float:
    return cost_fp / (cost_fp + cost_fn)


def empirical_threshold(y: np.ndarray, p: np.ndarray, cost_fp: float, cost_fn: float):
    ths = np.linspace(0.005, 0.995, 199)
    costs = [((p >= t) & (y == 0)).sum() * cost_fp + ((p < t) & (y == 1)).sum() * cost_fn
             for t in ths]
    i = int(np.argmin(costs))
    return float(ths[i]), float(costs[i])


def cost_at(y: np.ndarray, p: np.ndarray, th: float, cost_fp: float, cost_fn: float) -> float:
    return float(((p >= th) & (y == 0)).sum() * cost_fp + ((p < th) & (y == 1)).sum() * cost_fn)


def summarize(y, p, cost_fp, cost_fn) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    th_theory = theoretical_threshold(cost_fp, cost_fn)
    th_emp, cost_emp = empirical_threshold(y, p, cost_fp, cost_fn)
    return {
        "AUC": round(roc_auc_score(y, p), 4),
        "KS": round(ks_stat(y, p), 4),
        "PR_AUC": round(average_precision_score(y, p), 4),
        "ECE": round(calibration_error(y, p), 4),
        "pred_mean": round(float(p.mean()), 4),
        "actual_rate": round(float(y.mean()), 4),
        "threshold_theory": round(th_theory, 4),
        "threshold_empirical": round(th_emp, 4),
        "cost_at_theory": int(cost_at(y, p, th_theory, cost_fp, cost_fn)),
        "cost_at_empirical": int(cost_emp),
    }
