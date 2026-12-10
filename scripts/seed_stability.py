"""fold の分け方（乱数の種）を変えても、検証スコアが安定しているかを確かめる

使い方（リポジトリのルートで）：
    python scripts/seed_stability.py

考え方：
    5分割交差検証は、データを 5 つに分けるときに乱数を使う。
    分け方がたまたま良かっただけ、ということがないかを見るために、
    種を変えて交差検証を何回かやり直し、検証スコアのばらつきを見る。

注意：テスト用データは使わない。train.py と同じ分け方でテスト用 20% を取り分けたあと、
      開発用 80% の中だけでやり直す。テスト用の分け方を変えると、
      「テストは一度だけ」の決まりを破ることになるからである。
      1 つ目の種（42）は train.py と同じなので、同じ検証スコアが再現できるかの確認にもなる。
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config                                              # noqa: E402
from features import build_features, get_feature_cols      # noqa: E402
from metrics import summarize                              # noqa: E402
from train import get_params, run_cv, split_dev_test       # noqa: E402

CV_SEEDS = [42, 1, 2, 3, 4]


def main():
    df = build_features(pd.read_csv(config.TRAIN_CSV))
    feats = get_feature_cols(df, config.TARGET, config.ID_COL)
    y_all = df[config.TARGET].values
    dev_idx, _ = split_dev_test(y_all)                     # テスト用は捨てる（使わない）
    X, y = df[feats].iloc[dev_idx], y_all[dev_idx]
    params = get_params(y, with_spw=False)

    rows = []
    for s in CV_SEEDS:
        print(f"\n--- cv_seed={s} ---")
        oof, _, _, train_auc = run_cv(X, y, params, f"seed{s}", cv_seed=s)
        r = summarize(y, oof, config.COST_FP, config.COST_FN)
        rows.append({"cv_seed": s, "AUC": r["AUC"], "KS": r["KS"], "ECE": r["ECE"],
                     "pred_mean": r["pred_mean"], "actual_rate": r["actual_rate"],
                     "cost_at_theory": r["cost_at_theory"], "train_AUC": round(train_auc, 4)})
    t = pd.DataFrame(rows)
    print("\n", t.to_string(index=False))
    summary = {c: {"mean": round(float(t[c].mean()), 4), "min": round(float(t[c].min()), 4),
                   "max": round(float(t[c].max()), 4), "sd": round(float(t[c].std(ddof=1)), 4)}
               for c in ("AUC", "KS", "ECE", "pred_mean")}
    print(json.dumps(summary, indent=2))
    t.to_csv(config.OUT_DIR / "seed_stability.csv", index=False)
    json.dump({"cv_seeds": CV_SEEDS, "n_dev": int(len(y)), "summary": summary},
              open(config.OUT_DIR / "seed_stability.json", "w"), indent=2)
    print("saved:", config.OUT_DIR / "seed_stability.csv")


if __name__ == "__main__":
    main()
