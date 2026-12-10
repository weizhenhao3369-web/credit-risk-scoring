import pandas as pd
COST_FP = 30_000
COST_FN = 500_000
def count_cells(ys, preds):
    table = {}
    for y, p in zip(ys, preds):
        row = table.setdefault(y, {})
        row[p] = row.get(p, 0) + 1
    return table
def main():
    df = pd.read_csv("outputs/test_pred_main.csv")
    ys = df["y"].tolist()
    probs = df["pred"].tolist()
    
    th = COST_FP / (COST_FP + COST_FN)
    preds = [1 if p >= th else 0 for p in probs]
    table = count_cells(ys, preds)
    tp = table.get(1, {}).get(1, 0)
    fn = table.get(1, {}).get(0, 0)
    fp = table.get(0, {}).get(1, 0)
    tn = table.get(0, {}).get(0, 0)
    n = len(ys)
    cost = fp * COST_FP + fn * COST_FN
    print(table)
    print(f"TP={tp} FN={fn} FP={fp} TN={tn}")
    print(f"閾値={th:.4f} 総コスト={cost:,}円")
    print(f"正解率={(tp + tn) / n:.3f} 再現率={tp / (tp + fn):.3f}")

if __name__ == "__main__":
    main()