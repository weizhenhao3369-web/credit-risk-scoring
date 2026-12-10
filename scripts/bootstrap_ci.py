"""テスト結果の誤差範囲を、ブートストラップで出す

使い方（リポジトリのルートで、train.py を走らせたあと）：
    python scripts/bootstrap_ci.py

考え方：
    テスト用データ（約 6 万件）は、もっと大きな母集団から取った一つの標本にすぎない。
    別の 6 万件だったら AUC は少し違う値になる。その「ぶれ」の大きさを知りたい。
    そこで、手元の 6 万件から「同じ人が何度選ばれてもよい」という条件で 6 万件を選び直し、
    指標を計算する。これを 1000 回繰り返すと、指標が 1000 個できる。
    その小さいほうから 2.5% と 97.5% の位置の値を、95% 信頼区間とする。

注意：モデルは学習し直さない。保存してあるテスト用の予測を使うだけなので、
      「テストは一度だけ」の決まりは破らない（結果を見てモデルを変えることはしない）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
N_BOOT = 1000          # 選び直す回数
SEED = 42
COST_FP = 30_000       # 返済できる人を否決したときの機会損失（円）
COST_FN = 500_000      # デフォルトする人を承認したときの貸倒れ損失（円）
THRESHOLD = COST_FP / (COST_FP + COST_FN)


def total_cost(y, p, th):
    fp = ((p >= th) & (y == 0)).sum()     # 返済できるのに否決した人数
    fn = ((p < th) & (y == 1)).sum()      # デフォルトするのに承認した人数
    return fp * COST_FP + fn * COST_FN


def measures(y, p, p_lr):
    """一つの標本について、見たい指標をまとめて計算する"""
    cost_model = total_cost(y, p, THRESHOLD)
    cost_all = y.sum() * COST_FN          # 全員を承認した場合：デフォルトした人が全員貸倒れ
    return {
        "AUC": roc_auc_score(y, p),
        "AUC_logistic": roc_auc_score(y, p_lr),
        "AUC_diff_vs_logistic": roc_auc_score(y, p) - roc_auc_score(y, p_lr),
        "pred_mean_minus_actual": p.mean() - y.mean(),      # 0 に近いほど確率が合っている
        "cost_ratio_vs_approve_all": cost_model / cost_all,  # 1 より小さいほどモデルが有利
    }


def bootstrap(y, p, p_lr, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)       # 0〜n-1 から n 個、重複ありで選ぶ
        rows.append(measures(y[idx], p[idx], p_lr[idx]))
    return pd.DataFrame(rows)


def main():
    result = {}
    for tag in ("main", "with_spw"):
        path = OUT / f"test_pred_{tag}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        y, p, p_lr = df["y"].to_numpy(), df["pred"].to_numpy(), df["pred_lr"].to_numpy()
        point = measures(y, p, p_lr)                 # 元の 6 万件そのままの値
        boot = bootstrap(y, p, p_lr)
        lo, hi = boot.quantile(0.025), boot.quantile(0.975)
        print(f"\n=== {tag}  (n={len(y)}, {N_BOOT} resamples) ===")
        result[tag] = {}
        for k, v in point.items():
            print(f"  {k:<28} {v:8.4f}   95% CI [{lo[k]:.4f}, {hi[k]:.4f}]")
            result[tag][k] = {"value": round(float(v), 4),
                              "ci_low": round(float(lo[k]), 4), "ci_high": round(float(hi[k]), 4)}
    json.dump({"n_boot": N_BOOT, "seed": SEED, "results": result},
              open(OUT / "bootstrap_ci.json", "w"), ensure_ascii=False, indent=2)
    print("\nsaved:", OUT / "bootstrap_ci.json")


if __name__ == "__main__":
    main()
