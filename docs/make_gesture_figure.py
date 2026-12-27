"""Draw docs/gesture_results.png from data/gesture_data.csv.

Left: samples per gesture class in the dataset.
Right: hold-out confusion matrix, using the same 80/20 stratified split and
Random Forest settings as scripts/evaluate_model.py (100 trees, seed 42).

Run: python docs/make_gesture_figure.py   (needs pandas, scikit-learn, matplotlib)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "gesture_data.csv"
OUT = ROOT / "docs" / "gesture_results.png"
NAMES = {0: "Sword\n(index finger)", 1: "Fist", 2: "Stop\n(open palm)"}
BLUE = "#257de0"
INK = "#222222"
MUTED = "#666666"


def main() -> None:
    df = pd.read_csv(DATA, header=None)
    x = df.iloc[:, 1:].to_numpy()
    y = df.iloc[:, 0].to_numpy().astype(int)
    classes = sorted(set(y))
    labels = [NAMES[c] for c in classes]

    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(x_tr, y_tr)
    cm = confusion_matrix(y_te, clf.predict(x_te), labels=classes)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), facecolor="white",
                                   gridspec_kw={"width_ratios": [1.1, 1]})

    counts = [int((y == c).sum()) for c in classes]
    ypos = np.arange(len(classes))[::-1]
    ax1.barh(ypos, counts, color=BLUE, height=0.55)
    for yp, n in zip(ypos, counts):
        ax1.text(n + 6, yp, str(n), va="center", color=INK)
    ax1.set_yticks(ypos, labels)
    ax1.set_xlabel(f"Samples in dataset (n = {len(y)})")
    ax1.set_xlim(0, max(counts) * 1.15)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)
    ax1.spines["left"].set_color("#bbbbbb")
    ax1.spines["bottom"].set_color("#bbbbbb")

    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE])
    ax2.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
    short = [l.split("\n")[0] for l in labels]
    ax2.set_xticks(range(len(classes)), short)
    ax2.set_yticks(range(len(classes)), short)
    ax2.set_xlabel(f"Predicted class (hold-out set, n = {len(y_te)})")
    ax2.set_ylabel("True class")
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = cm[i, j]
            ax2.text(j, i, str(v), ha="center", va="center",
                     color="white" if v > cm.max() * 0.55 else INK)
    for s in ax2.spines.values():
        s.set_color("#bbbbbb")

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
