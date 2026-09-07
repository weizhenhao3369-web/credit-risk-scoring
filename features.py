"""特徴量エンジニアリング
ポイント：申込時点で入手可能な情報だけを使う（リーク防止）
"""
import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Home Credit 固有の派生特徴量（列が無ければスキップ） ---
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"} <= set(df.columns):
        df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(df.columns):
        df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    if {"AMT_ANNUITY", "AMT_CREDIT"} <= set(df.columns):
        df["CREDIT_TERM"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1)  # 返済期間の代理
    if "DAYS_BIRTH" in df.columns:
        df["AGE"] = -df["DAYS_BIRTH"] / 365
    if "DAYS_EMPLOYED" in df.columns:
        # 365243 は「無職／年金」を表す異常値
        df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
        if "DAYS_BIRTH" in df.columns:
            df["EMPLOYED_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    ext = [c for c in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"] if c in df.columns]
    if ext:
        df["EXT_MEAN"] = df[ext].mean(axis=1)
        df["EXT_MIN"] = df[ext].min(axis=1)
        df["EXT_NULL_CNT"] = df[ext].isna().sum(axis=1)

    # --- カテゴリ変数は LightGBM のネイティブ category 型に ---
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype("category")
    return df


def get_feature_cols(df: pd.DataFrame, target: str, id_col: str) -> list[str]:
    return [c for c in df.columns if c not in (target, id_col)]
