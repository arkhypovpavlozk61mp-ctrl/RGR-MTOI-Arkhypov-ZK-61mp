"""Baseline-моделі на ручних ознаках ходи.

Протокол: StratifiedGroupKFold (5 фолдів, групи = суб'єкти), 5 повторів з різним seed.
Додатково: той самий експеримент з поділом БЕЗ урахування суб'єктів (record-wise),
щоб показати ефект data leakage.

Результати: results/baseline/*.csv, *.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import RESULTS_DIR

OUT = RESULTS_DIR / "baseline"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = range(5)
N_FOLDS = 5

feats = pd.read_csv(RESULTS_DIR / "features" / "features.csv")
META = ["file", "subject", "study", "group", "label", "walk", "dual_task"]
ALL = [c for c in feats.columns if c not in META and not c.startswith("n_strides")]
SENSOR = [c for c in ALL if c.startswith("load_")]
GAIT = [c for c in ALL if c not in SENSOR]
FEATURE_SETS = {"gait": GAIT, "gait+sensors": ALL}

y = feats["label"].to_numpy()
groups = feats["subject"].to_numpy()


def models(seed):
    return {
        "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
        "LogReg": make_pipeline(StandardScaler(),
                                LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
        "RandomForest": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                               class_weight="balanced", random_state=seed, n_jobs=-1),
    }


def metrics(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_acc": balanced_accuracy_score(y_true, pred),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba) if len(np.unique(proba)) > 1 else 0.5,
    }


def run(split: str):
    """split: 'subject' (коректно) або 'record' (з витоком)."""
    rows, importances, oof_store = [], [], {}
    for fs_name, cols in FEATURE_SETS.items():
        X = feats[cols].to_numpy()
        for seed in SEEDS:
            if split == "subject":
                cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
                folds = list(cv.split(X, y, groups))
            else:
                cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
                folds = list(cv.split(X, y))
            for m_name in models(seed):
                oof = np.zeros(len(y))
                for tr, te in folds:
                    model = models(seed)[m_name].fit(X[tr], y[tr])
                    oof[te] = model.predict_proba(X[te])[:, 1]
                    if m_name == "RandomForest" and fs_name == "gait+sensors" and split == "subject":
                        importances.append(model.feature_importances_)
                # рівень записів
                rows.append({"split": split, "features": fs_name, "model": m_name, "seed": seed,
                             "level": "record", **metrics(y, oof)})
                # рівень суб'єктів: середня ймовірність по всіх записах суб'єкта
                s = pd.DataFrame({"g": groups, "y": y, "p": oof}).groupby("g").mean()
                rows.append({"split": split, "features": fs_name, "model": m_name, "seed": seed,
                             "level": "subject", **metrics(s["y"].to_numpy(), s["p"].to_numpy())})
                oof_store[(fs_name, m_name, seed)] = oof
    return pd.DataFrame(rows), importances, oof_store


res_subj, importances, oof_subj = run("subject")
# OOF-прогнози (subject-wise) для аналізу помилок
pd.DataFrame([{"file": f, "features": fs, "model": m, "seed": s, "proba": p}
              for (fs, m, s), probs in oof_subj.items() if m != "Dummy (majority)"
              for f, p in zip(feats["file"], probs)]).to_csv(OUT / "oof_subject.csv", index=False)
res_rec, _, _ = run("record")
res = pd.concat([res_subj, res_rec])
res.to_csv(OUT / "metrics_all_seeds.csv", index=False)

metric_cols = ["accuracy", "balanced_acc", "f1", "roc_auc"]
summary = (res.groupby(["split", "level", "features", "model"])[metric_cols]
           .agg(lambda s: f"{s.mean():.3f} ± {s.std():.3f}"))
summary.to_csv(OUT / "metrics_summary.csv")
pd.set_option("display.width", 200)
print("=== Subject-wise CV (коректний протокол) ===")
print(summary.loc["subject"].to_string())

# Ефект data leakage
cmp = (res[(res.level == "record") & (res.model != "Dummy (majority)")]
       .groupby(["features", "model", "split"])[["balanced_acc", "roc_auc"]].mean()
       .unstack("split").round(3))
cmp.to_csv(OUT / "leakage_comparison.csv")
print("\n=== Record-wise vs subject-wise split (рівень записів) ===")
print(cmp.to_string())

# Важливість ознак (RF, gait+sensors)
imp = pd.Series(np.mean(importances, axis=0), index=ALL).sort_values(ascending=False)
imp.to_csv(OUT / "rf_importance.csv", header=["importance"])
fig, ax = plt.subplots(figsize=(7, 6))
imp.head(20)[::-1].plot.barh(ax=ax, color="#4f81bd")
ax.set_title("Random Forest: 20 найважливіших ознак")
ax.set_xlabel("Mean decrease in impurity")
fig.tight_layout(); fig.savefig(OUT / "rf_importance.png", dpi=150); plt.close(fig)

# ROC-криві (seed 0, gait+sensors, рівень записів)
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(figsize=(5.5, 5))
for m in ["LogReg", "RandomForest"]:
    p = oof_subj[("gait+sensors", m, 0)]
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, label=f"{m} (AUC={roc_auc_score(y, p):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC, subject-wise CV")
ax.legend()
fig.tight_layout(); fig.savefig(OUT / "roc_baseline.png", dpi=150); plt.close(fig)
print(f"\nЗбережено в {OUT}")
