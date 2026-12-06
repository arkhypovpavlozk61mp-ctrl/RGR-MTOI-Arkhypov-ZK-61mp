"""Додаткова статистика для звіту.

- Mann–Whitney U тест ключових ознак (рівень суб'єкта, Co vs Pt) з поправкою Холма
- Матриці помилок RF / CNN / RF+CNN на рівні суб'єкта
- Кількість параметрів 1D CNN
Результати: results/compare/feature_tests.csv, confusion_matrices.png, stats.txt
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch.nn as nn
from scipy.stats import mannwhitneyu
from sklearn.metrics import confusion_matrix

from data import RESULTS_DIR

OUT = RESULTS_DIR / "compare"
lines = []

# Mann–Whitney
feats = pd.read_csv(RESULTS_DIR / "features" / "features.csv")
KEY = {"stride_mean_L": "Тривалість циклу кроку, с",
       "stride_cv_L": "CV тривалості кроку, %",
       "swing_cv_L": "CV фази перенесення, %",
       "stance_pct_L": "Частка фази опори, %",
       "double_support_pct": "Подвійна опора, %",
       "swing_asym": "Асиметрія перенесення, %",
       "cadence": "Каденс, кроків/хв",
       "peak_force_L": "Пікова сила / вага тіла"}
subj = feats.groupby("subject").agg({**{k: "mean" for k in KEY}, "group": "first"})
rows = []
for k, name in KEY.items():
    co, pt = subj.loc[subj.group == "Co", k], subj.loc[subj.group == "Pt", k]
    u, p = mannwhitneyu(co, pt, alternative="two-sided")
    r_rb = 1 - 2 * u / (len(co) * len(pt))  # rank-biserial correlation
    rows.append({"feature": k, "name": name, "Co_mean": co.mean(), "Co_std": co.std(),
                 "Pt_mean": pt.mean(), "Pt_std": pt.std(), "p": p, "effect_rb": r_rb})
t = pd.DataFrame(rows).sort_values("p")
m = len(t)
t["p_holm"] = np.minimum(1, np.maximum.accumulate(t["p"].to_numpy() * (m - np.arange(m))))
t = t.sort_index()
t.to_csv(OUT / "feature_tests.csv", index=False)
lines.append("=== Mann–Whitney (рівень суб'єкта, n_Co=%d, n_Pt=%d) ===" %
             ((subj.group == "Co").sum(), (subj.group == "Pt").sum()))
lines.append(t[["name", "Co_mean", "Co_std", "Pt_mean", "Pt_std", "p_holm", "effect_rb"]]
             .round(4).to_string(index=False))

# Матриці помилок
df = pd.read_csv(OUT / "oof_merged.csv")
s = df.groupby("subject").agg(label=("label", "first"), p_rf=("p_rf", "mean"),
                              p_cnn=("p_cnn", "mean"), p_ens=("p_ens", "mean"))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, (name, c) in zip(axes, [("Random Forest", "p_rf"), ("1D CNN", "p_cnn"), ("RF + CNN", "p_ens")]):
    cm = confusion_matrix(s.label, s[c] >= 0.5)
    sens, spec = cm[1, 1] / cm[1].sum(), cm[0, 0] / cm[0].sum()
    lines.append(f"{name}: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}; "
                 f"чутливість={sens:.3f}, специфічність={spec:.3f}")
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Co", "PD"]); ax.set_yticks([0, 1], ["Co", "PD"])
    ax.set_xlabel("Прогноз"); ax.set_ylabel("Істинний клас")
    ax.set_title(f"{name}\nSe={sens:.2f}, Sp={spec:.2f}")
    ax.grid(False)
fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=150); plt.close(fig)

# Параметри CNN
# 04_cnn.py при імпорті запускає навчання, тому беремо лише визначення класу
src =(RESULTS_DIR.parent / "src" / "04_cnn.py").read_text(encoding="utf-8")
ns = {"nn": nn}
start = src.index("class GaitCNN")
end = src.index("def augment")
exec(src[start:end], ns)
for ch in (18, 16, 2):
    model = ns["GaitCNN"](ch)
    lines.append(f"GaitCNN({ch} каналів): {sum(p.numel() for p in model.parameters()):,} параметрів")
lines.append(str(ns["GaitCNN"](18)))

text = "\n".join(lines)
(OUT / "stats.txt").write_text(text, encoding="utf-8")
print(text)
