"""ホールドアウト(20%) + 5分割CV(80%) x LightGBM -> 校正確認 -> コスト閾値 -> テストで一度だけ評価

流れ:
  1. 全データを 開発用 80% / テスト用 20% に層化分割する（config.TEST_SIZE, config.SEED）
  2. 開発用だけで 5分割CV を行い、OOF 予測（検証スコア）を出す
  3. 開発用の全データで最終モデルを学習する（反復回数は CV の平均）
  4. テスト用を最終モデルで一度だけ予測し、テストスコアを出す

NOTE: scale_pos_weight は使わない。順位付け(AUC)にはほぼ効かず、確率だけ歪む。
      --with_spw で旧設定と比較できる。
NOTE: early stopping は訓練fold内部の15%でやる。検証foldで止めると
      その fold の OOF が楽観的になる（反復回数を検証foldに合わせた後のスコア）。
NOTE: 閾値は理論値 cost_fp/(cost_fp+cost_fn) を主にする。データを見ずに決まるので
      選択バイアスが入らない。経験値は開発用の OOF だけで探し、テストにはその値をそのまま当てる。
NOTE: テストは設定ごとに一度だけ。結果ファイルが既にあると止まる（--allow_retest で再実行）。
      2026年12月にホールドアウトを追加した。設定（重み付けなし・パラメータ・閾値の決め方）は
      それ以前に全データの CV で決めていたので、テスト用 20% は完全に未見ではない。
"""
import json
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score

import config
from features import build_features, get_feature_cols
from metrics import summarize, calibration_table, cost_at


def train_one_fold(X_tr, y_tr, X_va, params, seed):
    # 検証foldは触らない。early stopping用は訓練foldから切る
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=seed)
    m = lgb.train(params, lgb.Dataset(X_fit, y_fit), num_boost_round=3000,
                  valid_sets=[lgb.Dataset(X_es, y_es)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return m, m.predict(X_va, num_iteration=m.best_iteration), \
        m.predict(X_fit, num_iteration=m.best_iteration), y_fit


def get_params(y, with_spw=False):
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
    if with_spw:
        params["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
        print(f"  [with_spw] scale_pos_weight={params['scale_pos_weight']:.1f}")
    return params


def split_dev_test(y_all):
    """テスト用を取り分ける。train.py と他のスクリプトで同じ分け方を使うための関数"""
    idx = np.arange(len(y_all))
    return train_test_split(idx, test_size=config.TEST_SIZE, stratify=y_all,
                            random_state=config.SEED)


def run_cv(X, y, params, label, cv_seed=None):
    # cv_seed を変えると fold の分け方が変わる（seed_stability.py で使う）。既定は config.SEED
    cv_seed = config.SEED if cv_seed is None else cv_seed
    skf = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=cv_seed)
    oof = np.zeros(len(y))
    imp = pd.Series(0.0, index=X.columns)
    best_iters, train_aucs = [], []
    for k, (tr, va) in enumerate(skf.split(X, y), 1):
        m, p_va, p_fit, y_fit = train_one_fold(X.iloc[tr], y[tr], X.iloc[va], params, cv_seed + k)
        oof[va] = p_va
        imp += pd.Series(m.feature_importance("gain"), index=X.columns)
        best_iters.append(m.best_iteration)
        train_aucs.append(roc_auc_score(y_fit, p_fit))
        print(f"  [{label}] fold{k}: best_iter={m.best_iteration:4d}  "
              f"train_auc={train_aucs[-1]:.4f}")
    return oof, imp, best_iters, float(np.mean(train_aucs))


def make_lr():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=500))   # class_weight なし (確率を保つ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with_spw", action="store_true",
                    help="旧設定（scale_pos_weight あり）で走らせて校正の歪みを確認する")
    ap.add_argument("--allow_retest", action="store_true",
                    help="テスト結果が既にあっても、もう一度テストを評価する")
    args = ap.parse_args()
    tag = "with_spw" if args.with_spw else "main"
    out = config.OUT_DIR
    metrics_path = out / f"metrics_{tag}.json"
    if metrics_path.exists() and not args.allow_retest:
        old = json.load(open(metrics_path))
        if "test" in old.get("lightgbm", {}):
            raise SystemExit(
                f"{metrics_path.name} にテスト結果が既にあります。テストは一度だけ評価する決まりです。\n"
                "同じ設定の再現確認なら --allow_retest を付けてください（設定を変えてからの再評価には使わない）。")

    df = pd.read_csv(config.TRAIN_CSV)
    df = build_features(df)
    feats = get_feature_cols(df, config.TARGET, config.ID_COL)
    X_all, y_all = df[feats], df[config.TARGET].values
    ids_all = df[config.ID_COL].values

    # ---- 1. ホールドアウト: テスト用を最初に取り分け、最後まで使わない ----
    dev_idx, test_idx = split_dev_test(y_all)
    X, y = X_all.iloc[dev_idx], y_all[dev_idx]
    X_test, y_test = X_all.iloc[test_idx], y_all[test_idx]
    print(f"rows={len(df)}, features={len(feats)}")
    print(f"  dev  n={len(y)}  positive_rate={y.mean():.4f}")
    print(f"  test n={len(y_test)}  positive_rate={y_test.mean():.4f}")

    params = get_params(y, args.with_spw)

    # ---- 2. 開発用だけで 5分割CV（検証スコア） ----
    print("\n=== LightGBM: 5-fold CV on dev ===")
    oof, imp, best_iters, train_auc = run_cv(X, y, params, "lgb")
    res_cv = summarize(y, oof, config.COST_FP, config.COST_FN)
    res_cv["train_AUC"] = round(train_auc, 4)
    res_cv["gap_train_minus_oof"] = round(train_auc - res_cv["AUC"], 4)
    print(json.dumps(res_cv, indent=2, ensure_ascii=False))

    print("\n=== Logistic Regression (baseline): 5-fold CV on dev ===")
    from sklearn.model_selection import cross_val_predict
    Xnum = X.select_dtypes(include="number")
    skf = StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.SEED)
    oof_lr = cross_val_predict(make_lr(), Xnum, y, cv=skf, method="predict_proba")[:, 1]
    res_lr_cv = summarize(y, oof_lr, config.COST_FP, config.COST_FN)
    print(json.dumps(res_lr_cv, indent=2, ensure_ascii=False))

    # ---- 3. 最終モデル: 開発用の全データ, 反復回数はCVの平均 ----
    n_rounds = int(np.mean(best_iters))
    final = lgb.train(params, lgb.Dataset(X, y), num_boost_round=n_rounds)
    final_lr = make_lr().fit(Xnum, y)

    # ---- 4. テスト: ここで初めて使う。一度だけ ----
    print("\n=== TEST (held-out, evaluated once) ===")
    p_test = final.predict(X_test)
    p_test_lr = final_lr.predict_proba(X_test[Xnum.columns])[:, 1]
    res_test = summarize(y_test, p_test, config.COST_FP, config.COST_FN)
    res_lr_test = summarize(y_test, p_test_lr, config.COST_FP, config.COST_FN)
    for r, r_cv in ((res_test, res_cv), (res_lr_test, res_lr_cv)):
        # テスト上で閾値を探し直すと選択バイアスが入るので、テスト上の経験値は捨てる。
        # 代わりに、開発用 OOF で探した閾値をそのままテストに当てたコストを残す。
        r.pop("threshold_empirical"); r.pop("cost_at_empirical")
    res_test["threshold_from_dev"] = res_cv["threshold_empirical"]
    res_test["cost_at_threshold_from_dev"] = int(cost_at(
        y_test, p_test, res_cv["threshold_empirical"], config.COST_FP, config.COST_FN))
    res_lr_test["threshold_from_dev"] = res_lr_cv["threshold_empirical"]
    res_lr_test["cost_at_threshold_from_dev"] = int(cost_at(
        y_test, p_test_lr, res_lr_cv["threshold_empirical"], config.COST_FP, config.COST_FN))
    res_test["cost_approve_all"] = int(cost_at(y_test, p_test, 1.01, config.COST_FP, config.COST_FN))
    print(json.dumps(res_test, indent=2, ensure_ascii=False))

    print("\n--- calibration on test ---")
    cal = calibration_table(y_test, p_test, bins=5)
    print(cal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"  ECE={res_test['ECE']}  threshold theory={res_test['threshold_theory']}")

    # ---- 保存 ----
    final.save_model(str(out / f"model_{tag}.txt"))
    pd.DataFrame({config.ID_COL: ids_all[dev_idx], "y": y, "oof": oof, "oof_lr": oof_lr}).to_csv(
        out / f"oof_{tag}.csv", index=False)
    pd.DataFrame({config.ID_COL: ids_all[test_idx], "y": y_test, "pred": p_test,
                  "pred_lr": p_test_lr}).to_csv(out / f"test_pred_{tag}.csv", index=False)
    imp.sort_values(ascending=False).to_csv(out / f"importance_{tag}.csv")
    cal.to_csv(out / f"calibration_{tag}.csv", index=False)
    json.dump({
        "split": {"test_size": config.TEST_SIZE, "seed": config.SEED, "n_folds": config.N_FOLDS,
                  "n_dev": int(len(y)), "n_test": int(len(y_test)),
                  "final_num_boost_round": n_rounds},
        "lightgbm": {"cv": res_cv, "test": res_test},
        "logistic": {"cv": res_lr_cv, "test": res_lr_test},
        "features": feats, "with_scale_pos_weight": args.with_spw},
        open(metrics_path, "w"), ensure_ascii=False, indent=2)
    print("\nsaved to", out, f"(tag={tag})")


if __name__ == "__main__":
    main()
