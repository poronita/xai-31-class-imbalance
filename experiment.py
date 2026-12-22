"""Same model, different class weights and thresholds."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 113


def scores(y, pred):
    tp = np.sum((pred == 1) & (y == 1))
    return {"accuracy": np.mean(pred == y),
            "recall": tp / max(np.sum(y == 1), 1),
            "precision": tp / max(np.sum(pred == 1), 1)}


def run():
    X, y = make_classification(20000, weights=[0.97], n_informative=5, random_state=SEED)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=SEED, stratify=y)
    plain = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    weighted = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    rows = [{"setup": "always say no", **scores(yte, np.zeros_like(yte))},
            {"setup": "default", **scores(yte, plain.predict(Xte))},
            {"setup": "balanced weights", **scores(yte, weighted.predict(Xte))},
            {"setup": "threshold 0.1", **scores(yte, (plain.predict_proba(Xte)[:, 1] > 0.1).astype(int))}]
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    table.set_index("setup").plot.bar(ax=ax, rot=0)
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
