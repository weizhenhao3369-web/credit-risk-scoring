"""説明性：SHAP summary plot と個票のwaterfall（審査担当者への説明用）"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import lightgbm as lgb
import shap

import config
from features import build_features


def main(n_sample: int = 3000):
    meta = json.load(open(config.OUT_DIR / "metrics_main.json"))
    df = build_features(pd.read_csv(config.TRAIN_CSV))
    X = df[meta["features"]].sample(min(n_sample, len(df)), random_state=config.SEED)
    model = lgb.Booster(model_file=str(config.OUT_DIR / "model_main.txt"))

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]

    plt.figure()
    shap.summary_plot(sv, X, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(config.OUT_DIR / "shap_summary.png", dpi=150)
    plt.close()

    # 1件の説明（面接で「この人はなぜ否決か」を示すデモ）
    i = 0
    plt.figure()
    shap.plots._waterfall.waterfall_legacy(explainer.expected_value if not isinstance(
        explainer.expected_value, list) else explainer.expected_value[1],
        sv[i], feature_names=X.columns, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(config.OUT_DIR / "shap_waterfall_example.png", dpi=150)
    plt.close()
    print("saved shap plots to", config.OUT_DIR)


if __name__ == "__main__":
    main()
