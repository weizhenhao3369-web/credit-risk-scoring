"""CV x LightGBM -> OOF -> 校正確認 -> コスト閾値

NOTE: scale_pos_weight は使わない。順位付け(AUC)にはほぼ効かず、確率だけ歪む。
      実データで pred_mean 0.38 vs 実際 0.08 (4.7倍)。閾値をコストで決めるので
      確率がそのまま使える必要がある。--with_spw で旧設定と比較できる。
NOTE: early stopping は訓練fold内部の15%でやる。検証foldで止めると
      その fold の OOF が楽観的になる（反復回数を検証foldに合わせた後のスコア）。
NOTE: 閾値は理論値 cost_fp/(cost_fp+cost_fn) を主にする。データを見ずに決まるので
      選択バイアスが入らない。OOF上の経験値は校正の確認用。
"""
import json
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split

import config
from features import build_features, get_feature_cols
from metrics import summarize, calibration_table


def train_one_fold(X_tr, y_tr, X_va, params, seed):
    # 検証foldは触らない。early stopping用は訓練foldから切る
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=seed)
    m = lgb.train(params, lgb.Dataset(X_fit, y_fit), num_boost_round=3000,
                  valid_sets=[lgb.Dataset(X_es, y_es)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, m.predict(X_va, num_iteration=m.best_iteration), \
        m.predict(X_fit, num_iteration=m.best_iteration), y_fit


def run_cv(X, y, params, label):
    skf = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED)
    oof = np.zeros(len(y))
    imp = pd.Series(0.0, index=X.columns)
    best_iters, train_aucs = [], []
    from sklearn.metrics import roc_auc_score
    for k, (tr, va) in enumerate(skf.split(X, y), 1):
        m, p_va, p_fit, y_fit = train_one_fold(X.iloc[tr], y[tr], X.iloc[va], params, config.SEED + k)
        oof[va] = p_va
        imp += pd.Series(m.feature_importance("gain"), index=X.columns)
        best_iters.append(m.best_iteration)
        train_aucs.append(roc_auc_score(y_fit, p_fit))
        print(f"  [{label}] fold{k}: best_iter={m.best_iteration:4d}  "
              f"train_auc={train_aucs[-1]:.4f}")
    return oof, imp, best_iters, float(np.mean(train_aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with_spw", action="store_true",
                    help="旧設定（scale_pos_weight あり）で走らせて校正の歪みを確認する")
    args = ap.parse_args()

    df = pd.read_csv(config.TRAIN_CSV)
    df = build_features(df)
    feats = get_feature_cols(df, config.TARGET, config.ID_COL)
    X, y = df[feats], df[config.TARGET].values
    print(f"rows={len(df)}, features={len(feats)}, positive_rate={y.mean():.4f}")

    # 与信データはノイズが大きいので分散を抑える側に振る
    # TODO: min_child_samples 200/500 も試す (gap 0.08 はやや大きい)
    params = dict(
        objective="binary", metric="auc", learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        feature_fraction=0.7,
        bagging_fraction=0.8, bagging_freq=1,
        lambda_l2=1.0,
        seed=config.SEED, verbose=-1,
    )
    if args.with_spw:
        params["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
        print(f"  [with_spw] scale_pos_weight={params['scale_pos_weight']:.1f}")

    print("\n=== LightGBM ===")
    oof, imp, best_iters, train_auc = run_cv(X, y, params, "lgb")
    res = summarize(y, oof, config.COST_FP, config.COST_FN)
    res["train_AUC"] = round(train_auc, 4)
    res["gap_train_minus_oof"] = round(train_auc - res["AUC"], 4)
    print(json.dumps(res, indent=2, ensure_ascii=False))

    print("\n--- calibration ---")
    cal = calibration_table(y, oof, bins=5)
    print(cal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"  ECE={res['ECE']}  threshold theory={res['threshold_theory']} empirical={res['threshold_empirical']}")

    print("\n=== Logistic Regression (baseline) ===")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import cross_val_predict
    Xnum = X.select_dtypes(include="number")
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=500))   # class_weight なし (確率を保つ)
    skf = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED)
    oof_lr = cross_val_predict(lr, Xnum, y, cv=skf, method="predict_proba")[:, 1]
    res_lr = summarize(y, oof_lr, config.COST_FP, config.COST_FN)
    print(json.dumps(res_lr, indent=2, ensure_ascii=False))

    # 最終モデル: 全データ, 反復回数はCVの平均
    final = lgb.train(params, lgb.Dataset(X, y), num_boost_round=int(np.mean(best_iters)))
    final.save_model(str(config.OUT_DIR / "model.txt"))
    pd.DataFrame({config.ID_COL: df[config.ID_COL], "y": y, "oof": oof, "oof_lr": oof_lr}).to_csv(
        config.OUT_DIR / "oof.csv", index=False)
    imp.sort_values(ascending=False).to_csv(config.OUT_DIR / "importance.csv")
    cal.to_csv(config.OUT_DIR / "calibration.csv", index=False)
    json.dump({"lightgbm": res, "logistic": res_lr, "features": feats,
               "with_scale_pos_weight": args.with_spw},
              open(config.OUT_DIR / "metrics.json", "w"), ensure_ascii=False, indent=2)
    print("\nsaved to", config.OUT_DIR)


if __name__ == "__main__":
    main()
