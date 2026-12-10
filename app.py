"""Streamlit デモ：審査担当者向けスコアリング画面
起動: streamlit run app.py
"""
import json
import pandas as pd
import lightgbm as lgb
import streamlit as st

import config
from features import build_features

st.set_page_config(page_title="与信スコアリング デモ", layout="wide")
st.title("与信スコアリング モデル デモ")

meta = json.load(open(config.OUT_DIR / "metrics_main.json"))
model = lgb.Booster(model_file=str(config.OUT_DIR / "model_main.txt"))
res = meta["lightgbm"]["test"]          # テスト（ホールドアウト）での結果
th = res["threshold_theory"]            # 理論閾値 cost_fp / (cost_fp + cost_fn)

c1, c2, c3 = st.columns(3)
c1.metric("AUC（テスト）", res["AUC"])
c2.metric("KS（テスト）", res["KS"])
c3.metric("採用閾値（理論値）", th)

st.subheader("申込データを入力して判定")
df = pd.read_csv(config.TRAIN_CSV, nrows=200)
row = df.sample(1, random_state=st.number_input("サンプル番号", 0, 10000, 0)).copy()

col = st.columns(4)
for j, c in enumerate(["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_BIRTH"]):
    if c in row.columns:
        row[c] = col[j].number_input(c, value=float(row[c].iloc[0]))

X = build_features(pd.concat([df, row]))[meta["features"]].tail(1)
p = float(model.predict(X)[0])
st.metric("デフォルト確率", f"{p:.3f}", delta="否決" if p >= th else "承認")

st.subheader("特徴量重要度（上位20）")
imp = pd.read_csv(config.OUT_DIR / "importance_main.csv", index_col=0).head(20)
st.bar_chart(imp)
