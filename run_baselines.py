import numpy as np
import pandas as pd


def compute_rse(y_true, y_pred):
    return np.sqrt(np.sum((y_true - y_pred) ** 2)) / np.sqrt(np.sum((y_true - np.mean(y_true)) ** 2))


def compute_corr(y_true, y_pred):
    corrs = []
    for i in range(y_true.shape[1]):
        if np.std(y_true[:, i]) > 0 and np.std(y_pred[:, i]) > 0:
            c = np.corrcoef(y_true[:, i], y_pred[:, i])[0, 1]
            if not np.isnan(c):
                corrs.append(c)
    return np.mean(corrs) if len(corrs) > 0 else 0.0


def evaluate_baselines(file_path, horizons=[3, 6, 12, 24]):
    print(f"\n{'=' * 65}\n Dataset : {file_path}\n{'=' * 65}")

    try:
        data = pd.read_csv(file_path, header=None).values
    except Exception:
        data = pd.read_csv(file_path, header=None, sep=',').values

    n = len(data)
    val_end = int(n * 0.8)
    test_data = data[val_end:]

    print(f"{'Horizon':<9} | {'NAIVE':<22} || {'SEASONAL':<22}")
    print("-" * 65)

    for h in horizons:
        y_true_naive = test_data[h:]
        y_pred_naive = test_data[:-h]
        rse_naive = compute_rse(y_true_naive, y_pred_naive)
        corr_naive = compute_corr(y_true_naive, y_pred_naive)

        y_true_sea = test_data[24:]
        y_pred_sea = test_data[:-24]
        rse_sea = compute_rse(y_true_sea, y_pred_sea)
        corr_sea = compute_corr(y_true_sea, y_pred_sea)

        print(
            f"h = {h:<5} | RSE: {rse_naive:.4f} | CORR: {corr_naive: >7.4f} || RSE: {rse_sea:.4f} | CORR: {corr_sea: >7.4f}")


files = [
    "electricity.txt.gz",
    "traffic.txt.gz",
    "solar_AL.txt.gz",
    "exchange_rate.txt.gz"
]

for f in files:
    try:
        evaluate_baselines(f)
    except Exception as e:
        print(f"Erreur sur {f} : {e}")