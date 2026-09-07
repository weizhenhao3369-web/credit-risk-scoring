"""Kaggleデータをまだ落としていない時に、パイプライン動作確認用の疑似データを作る"""
import numpy as np
import pandas as pd
import config

rng = np.random.default_rng(0)
n = 20000
income = rng.lognormal(12, 0.5, n)
credit = income * rng.uniform(1, 8, n)
annuity = credit / rng.uniform(6, 30, n)
days_birth = -rng.integers(21 * 365, 65 * 365, n)
days_emp = -rng.integers(0, 30 * 365, n)
days_emp[rng.random(n) < 0.15] = 365243
ext2 = rng.beta(5, 3, n)
ext3 = rng.beta(5, 3, n)
logit = -2.5 - 2.5 * ext2 - 2.0 * ext3 + 0.3 * (credit / income) + 0.4 * (days_emp == 365243)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "SK_ID_CURR": np.arange(100000, 100000 + n),
    "TARGET": y,
    "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n),
    "CODE_GENDER": rng.choice(["M", "F"], n),
    "AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, "AMT_ANNUITY": annuity,
    "DAYS_BIRTH": days_birth, "DAYS_EMPLOYED": days_emp,
    "EXT_SOURCE_2": ext2, "EXT_SOURCE_3": ext3,
    "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary", "Incomplete higher"], n),
})
config.DATA_DIR.mkdir(exist_ok=True)
df.to_csv(config.TRAIN_CSV, index=False)
print("synthetic data ->", config.TRAIN_CSV, "positive_rate", y.mean().round(4))
