"""Розвідувальний аналіз (EDA) датасету Gait in Parkinson's Disease.

Результати: results/eda/*.csv, *.png, summary.txt
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from data import (FS, RESULTS_DIR, SENSORS_L, SENSORS_R, load_demographics,
                  load_record, record_index)

OUT = RESULTS_DIR / "eda"
OUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
lines = []


def log(s=""):
    print(s)
    lines.append(str(s))


# 1. Індекс записів
idx = record_index()
stats = []
for f in idx["file"]:
    sig = load_record(f)
    x = sig[SENSORS_L + SENSORS_R].to_numpy()
    stats.append({
        "file": f,
        "n_samples": len(sig),
        "duration_s": len(sig) / FS,
        "n_nan": int(np.isnan(x).sum()),
        "dead_sensors": int((x.std(axis=0) < 1e-6).sum()),
        "mean_total_L": sig["total_L"].mean(),
        "mean_total_R": sig["total_R"].mean(),
    })
idx = idx.merge(pd.DataFrame(stats), on="file")
idx.to_csv(OUT / "records.csv", index=False)

log("=== ЗАПИСИ ===")
log(f"Усього записів: {len(idx)}")
log(f"Усього суб'єктів: {idx['subject'].nunique()}")
log("\nЗаписи за групою:\n" + idx["group"].value_counts().to_string())
log("\nСуб'єкти за групою:\n" + idx.groupby("group")["subject"].nunique().to_string())
log("\nСуб'єкти за дослідженням x групою:\n"
    + idx.groupby(["study", "group"])["subject"].nunique().unstack().to_string())
log("\nЗаписів на суб'єкта (розподіл):\n"
    + idx.groupby("subject").size().value_counts().sort_index().to_string())
log(f"\nDual-task записів (Ga, walk 10): {idx['dual_task'].sum()}")
log("\nТривалість запису, с:\n" + idx.groupby("group")["duration_s"].describe().round(1).to_string())
log(f"\nNaN у сигналах: {idx['n_nan'].sum()}")
log(f"Записів із 'мертвими' (константними) сенсорами: {(idx['dead_sensors'] > 0).sum()}")

# 2. Демографія
demo = load_demographics()
demo.to_csv(OUT / "demographics_clean.csv", index=False)
missing_demo = set(idx["subject"]) - set(demo["subject"])
log(f"\nСуб'єкти без демографії: {sorted(missing_demo) or 'немає'}")
demo["group"] = np.where(demo["Group"] == 1, "Pt", "Co")
num_cols = ["Age", "Height", "Weight", "HoehnYahr", "UPDRS", "TUAG", "Speed_01"]
log("\n=== ДЕМОГРАФІЯ (середнє ± std) ===")
agg = demo.groupby("group")[num_cols].agg(["mean", "std"]).round(2).T
log(agg.to_string())
log("\nСтать за групою:\n" + pd.crosstab(demo["group"], demo["Gender"]).to_string())
log("\nПропуски в демографії, %:\n"
    + (demo[num_cols].isna().mean() * 100).round(1).to_string())

# 3. Графіки
# 3.1 Баланс класів: записи vs суб'єкти
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
colors = ["#4f81bd", "#c0504d"]  # Co - синій, Pt - червоний на обох панелях
idx["group"].value_counts().reindex(["Co", "Pt"]).plot.bar(ax=ax[0], color=colors)
ax[0].set_title("Кількість записів")
idx.groupby("group")["subject"].nunique().reindex(["Co", "Pt"]).plot.bar(ax=ax[1], color=colors)
ax[1].set_title("Кількість суб'єктів")
for a in ax:
    a.set_xlabel("")
    a.tick_params(axis="x", rotation=0)
fig.tight_layout()
fig.savefig(OUT / "class_balance.png", dpi=150)
plt.close(fig)

# 3.2 Тривалість записів
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(data=idx, x="duration_s", hue="group", bins=30, ax=ax)
ax.set_xlabel("Тривалість запису, с")
fig.tight_layout()
fig.savefig(OUT / "durations.png", dpi=150)
plt.close(fig)

# 3.3 Вік / швидкість за групою
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(data=demo, x="group", y="Age", ax=ax[0])
sns.boxplot(data=demo, x="group", y="Speed_01", ax=ax[1])
ax[1].set_ylabel("Швидкість ходи, м/с")
fig.tight_layout()
fig.savefig(OUT / "demographics.png", dpi=150)
plt.close(fig)

# 3.4 Приклад сигналів: здоровий vs PD (10 с сумарної сили)
examples = {"Co": idx[(idx.group == "Co") & (idx.walk == 1)].iloc[0]["file"],
            "Pt": idx[(idx.group == "Pt") & (idx.walk == 1)].iloc[0]["file"]}
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for a, (g, f) in zip(ax, examples.items()):
    sig = load_record(f)
    seg = sig[(sig.time >= 20) & (sig.time < 30)]
    a.plot(seg.time, seg.total_L, label="Ліва стопа")
    a.plot(seg.time, seg.total_R, label="Права стопа")
    a.set_title(f"{'Здоровий' if g == 'Co' else 'Хвороба Паркінсона'}: {f}")
    a.set_ylabel("VGRF, Н")
    a.legend(loc="upper right")
ax[-1].set_xlabel("Час, с")
fig.tight_layout()
fig.savefig(OUT / "signal_examples.png", dpi=150)
plt.close(fig)

# 3.5 Сигнали 8 сенсорів лівої стопи (один запис)
sig = load_record(examples["Co"])
seg = sig[(sig.time >= 20) & (sig.time < 24)]
fig, ax = plt.subplots(figsize=(11, 4))
for s in SENSORS_L:
    ax.plot(seg.time, seg[s], label=s, lw=1)
ax.set_xlabel("Час, с")
ax.set_ylabel("VGRF, Н")
ax.set_title("Окремі сенсори лівої стопи")
ax.legend(ncol=8, fontsize=8, loc="upper center")
fig.tight_layout()
fig.savefig(OUT / "sensors_left.png", dpi=150)
plt.close(fig)

(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nЗбережено в {OUT}")
