"""Зведення результатів: handcrafted+ML vs 1D CNN, leakage, ablation, аналіз помилок.

Читає results/baseline/* та results/cnn/*, пише results/compare/*.
Фолди baseline і CNN (subject-wise) збігаються для однакових seed: обидва скрипти
викликають StratifiedGroupKFold(5, shuffle=True, random_state=seed) на тих самих записах.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from data import RESULTS_DIR, load_demographics

BASE, CNN = RESULTS_DIR / "baseline", RESULTS_DIR / "cnn"
OUT = RESULTS_DIR / "compare"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
METRICS = ["accuracy", "balanced_acc", "f1", "roc_auc"]
CNN_NAMES = {"subject_all_w10": "1D CNN (18 каналів)",
             "subject_totals_w10": "1D CNN (2 канали: сумарні сили)",
             "subject_sensors_w10": "1D CNN (16 сенсорів)",
             "record_all_w10": "1D CNN, поділ за записами",
             "window_all_w10": "1D CNN, поділ за вікнами"}


def fmt(s):
    return f"{s.mean():.3f} ± {s.std():.3f}"


# 1. Зібрати метрики
b = pd.read_csv(BASE / "metrics_all_seeds.csv")
b = b[b.model != "Dummy (majority)"].copy()
b["name"] = b["model"] + " (" + b["features"] + ")"
frames = [b.rename(columns={"split": "split_"})[["name", "split_", "level", "seed", *METRICS]]]
for tag, name in CNN_NAMES.items():
    f = CNN / f"metrics_{tag}.csv"
    if f.exists():
        c = pd.read_csv(f)
        c["name"], c["split_"] = name, tag.split("_")[0]
        frames.append(c[["name", "split_", "level", "seed", *METRICS]])
    else:
        print(f"[!] немає {f.name} - пропускаю")
allm = pd.concat(frames).rename(columns={"split_": "split"})
allm.to_csv(OUT / "all_metrics.csv", index=False)

# 2. Головна таблиця (subject-wise)
main = (allm[allm.split == "subject"]
        .groupby(["level", "name"])[METRICS].agg(fmt))
main.to_csv(OUT / "table_main.csv")
pd.set_option("display.width", 220)
print("=== ГОЛОВНЕ ПОРІВНЯННЯ (subject-wise CV) ===")
print(main.loc[["subject", "record"]].to_string())

# 3. Leakage
leak = (allm[allm.level == "record"]
        .assign(model=lambda d: d["name"].str.replace(r", поділ за .*", " (18 каналів)", regex=True))
        .groupby(["model", "split"])["roc_auc"].mean().unstack("split").round(3))
leak = leak[[c for c in ["subject", "record", "window"] if c in leak.columns]]
leak.to_csv(OUT / "table_leakage.csv")
print("\n=== LEAKAGE: ROC-AUC на рівні записів залежно від поділу ===")
print(leak.dropna(subset=["record"]).to_string())

# 4. Графік порівняння
plot_df = allm[(allm.split == "subject") & (allm.level == "subject")]
order = plot_df.groupby("name")["roc_auc"].mean().sort_values().index
fig, ax = plt.subplots(figsize=(9, 0.5 * len(order) + 1.5))
sns.barplot(data=plot_df, y="name", x="roc_auc", order=order, errorbar="sd", ax=ax,
            color="#4f81bd")
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("ROC-AUC (рівень суб'єкта, subject-wise CV)")
ax.set_ylabel("")
fig.tight_layout(); fig.savefig(OUT / "auc_comparison.png", dpi=150); plt.close(fig)

if leak.shape[1] > 1:
    lk = leak.dropna(subset=["record"])
    ax = lk.plot.bar(figsize=(8, 4.5), rot=15, color=["#4f81bd", "#c0504d", "#9bbb59"][:lk.shape[1]])
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("ROC-AUC (рівень записів)"); ax.set_xlabel("")
    ax.legend(title="Поділ", labels=[{"subject": "за суб'єктами", "record": "за записами",
                                      "window": "за вікнами"}[c] for c in lk.columns])
    plt.tight_layout(); plt.savefig(OUT / "leakage.png", dpi=150); plt.close()

# 5. OOF-прогнози: RF vs CNN
oof_b = pd.read_csv(BASE / "oof_subject.csv")
rf = (oof_b[(oof_b.model == "RandomForest") & (oof_b.features == "gait+sensors")]
      .groupby("file")["proba"].mean().rename("p_rf"))
lr = (oof_b[(oof_b.model == "LogReg") & (oof_b.features == "gait")]
      .groupby("file")["proba"].mean().rename("p_lr"))
feats = pd.read_csv(RESULTS_DIR / "features" / "features.csv")
df = feats[["file", "subject", "study", "group", "label", "walk", "dual_task"]].set_index("file")
df = df.join(rf).join(lr)
cnn_oof = CNN / "oof_subject_all_w10.csv"
has_cnn = cnn_oof.exists()
if has_cnn:
    df = df.join(pd.read_csv(cnn_oof).groupby("file")["proba"].mean().rename("p_cnn"))
    df["p_ens"] = (df["p_rf"] + df["p_cnn"]) / 2      # простий ансамбль RF + CNN
df = df.reset_index()
models = {"RF": "p_rf", "LogReg": "p_lr"} | ({"CNN": "p_cnn", "RF+CNN": "p_ens"} if has_cnn else {})

# рівень суб'єкта
subj = df.groupby("subject").agg(label=("label", "first"), study=("study", "first"),
                                 **{v: (v, "mean") for v in models.values()})


# 6. Bootstrap-порівняння AUC (рівень суб'єкта)
def boot_auc_diff(y, p1, p2, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d)
    return d.mean(), np.percentile(d, [2.5, 97.5]), (d <= 0).mean()


lines = ["=== AUC на рівні суб'єкта (усереднені OOF по seed) ==="]
for m, c in models.items():
    lines.append(f"{m:8s} AUC={roc_auc_score(subj.label, subj[c]):.3f}  "
                 f"BalAcc={balanced_accuracy_score(subj.label, subj[c] >= 0.5):.3f}")
if has_cnn:
    lines.append("\n=== Bootstrap різниці AUC (2000 вибірок суб'єктів) ===")
    for a, bb in [("CNN", "RF"), ("RF+CNN", "RF"), ("RF+CNN", "CNN"), ("RF", "LogReg")]:
        mean, ci, p_le0 = boot_auc_diff(subj.label.to_numpy(), subj[models[a]].to_numpy(),
                                        subj[models[bb]].to_numpy())
        lines.append(f"AUC({a}) - AUC({bb}) = {mean:+.3f}, 95% CI [{ci[0]:+.3f}; {ci[1]:+.3f}], "
                     f"P(diff<=0)={p_le0:.3f}")

# 7. Аналіз помилок
for m, c in models.items():
    df[f"err_{m}"] = (df[c] >= 0.5).astype(int) != df["label"]
demo = load_demographics()[["subject", "HoehnYahr", "Speed_01", "Age"]]
df = df.merge(demo, on="subject", how="left")
df["hy_stage"] = pd.cut(df["HoehnYahr"], [0, 2.0, 2.5, 5], labels=["≤2", "2.5", "≥3"])
err_cols = [f"err_{m}" for m in models]

lines.append("\n=== Частка помилок (рівень записів) за групами ===")
for by in ["group", "study", "dual_task", "hy_stage"]:
    t = df.groupby(by, observed=True)[err_cols].mean().round(3)
    t.insert(0, "n", df.groupby(by, observed=True).size())
    lines.append(f"\n-- за {by} --\n{t.to_string()}")

# швидкість ходи: помилки на здорових повільних і хворих швидких
df["speed_q"] = pd.qcut(df["Speed_01"], 3, labels=["повільні", "середні", "швидкі"])
t = df.groupby(["group", "speed_q"], observed=True)[err_cols].mean().round(3)
lines.append(f"\n-- за групою x швидкістю ходи --\n{t.to_string()}")

if has_cnn:
    both = (df["err_RF"] & df["err_CNN"]).sum()
    lines.append(f"\nПомилки RF: {df['err_RF'].sum()}, CNN: {df['err_CNN'].sum()}, "
                 f"спільні: {both}; кореляція ймовірностей RF/CNN: "
                 f"{df[['p_rf', 'p_cnn']].corr().iloc[0, 1]:.3f}")
    worst = df[df["err_RF"] & df["err_CNN"]][["file", "group", "study", "HoehnYahr",
                                              "Speed_01", "p_rf", "p_cnn"]]
    worst.to_csv(OUT / "hard_cases.csv", index=False)

    # scatter RF vs CNN
    fig, ax = plt.subplots(figsize=(5.5, 5))
    sns.scatterplot(data=df, x="p_rf", y="p_cnn", hue="group", style="study", ax=ax, s=35)
    ax.axhline(0.5, c="k", lw=0.8, ls="--"); ax.axvline(0.5, c="k", lw=0.8, ls="--")
    ax.set_xlabel("P(PD), Random Forest"); ax.set_ylabel("P(PD), 1D CNN")
    fig.tight_layout(); fig.savefig(OUT / "rf_vs_cnn.png", dpi=150); plt.close(fig)

    # криві навчання CNN
    h = pd.read_csv(CNN / "history_subject_all_w10.csv")
    h = h[h.seed == 0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, g in h.groupby("fold"):
        ax[0].plot(g.epoch, g.train_loss, label=f"fold {k}")
        ax[1].plot(g.epoch, g.val_auc, label=f"fold {k}")
    ax[0].set_title("Train loss"); ax[1].set_title("Validation AUC (рівень записів)")
    for a in ax:
        a.set_xlabel("Епоха"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "cnn_learning_curves.png", dpi=150); plt.close(fig)

df.to_csv(OUT / "oof_merged.csv", index=False)
text = "\n".join(lines)
(OUT / "analysis.txt").write_text(text, encoding="utf-8")
print("\n" + text)
print(f"\nЗбережено в {OUT}")
