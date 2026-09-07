"""設定ファイル"""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Kaggle Home Credit Default Risk の application_train.csv を data/ に置く
TRAIN_CSV = DATA_DIR / "application_train.csv"
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

N_FOLDS = 5
SEED = 42

# 閾値決定用コスト（円）：誤検知＝優良客を落とす機会損失、見逃し＝貸倒損失
COST_FP = 30_000
COST_FN = 500_000
