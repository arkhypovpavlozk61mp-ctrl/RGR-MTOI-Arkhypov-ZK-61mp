"""Сегментація кроків та ручні (handcrafted) ознаки ходи для кожного запису.

Результати: results/features/features.csv, step_detection.png, feature_boxplots.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.ndimage import uniform_filter1d

from data import FS, RESULTS_DIR, SENSORS_L, SENSORS_R, load_record, record_index

OUT = RESULTS_DIR / "features"
OUT.mkdir(parents=True, exist_ok=True)

MIN_CONTACT_S = 0.15   # коротші контакти вважаємо шумом
MIN_GAP_S = 0.05       # коротші розриви контакту зливаємо
STRIDE_RANGE = (0.6, 2.5)  # фізіологічно правдоподібна тривалість кроку, с


# Сегментація кроків
def contact_mask(force: np.ndarray) -> np.ndarray:
    """Булева маска контакту стопи з опорою (поріг 10% від робастного максимуму)."""
    f = uniform_filter1d(force, size=5)
    thr = 0.10 * np.percentile(f, 99)
    m = f > thr
    # злиття коротких розривів
    m = _fill_short_runs(m, value=False, max_len=int(MIN_GAP_S * FS))
    # видалення коротких контактів
    m = _fill_short_runs(m, value=True, max_len=int(MIN_CONTACT_S * FS))
    return m


def _runs(m: np.ndarray):
    """Початки та кінці (exclusive) суцільних ділянок True."""
    d = np.diff(np.r_[0, m.astype(int), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _fill_short_runs(m, value, max_len):
    m = m.copy()
    target = m if value else ~m
    starts, ends = _runs(target)
    for s, e in zip(starts, ends):
        if e - s < max_len and s > 0 and e < len(m):
            m[s:e] = not value
    return m


def foot_cycles(force: np.ndarray):
    """Повертає список циклів (heel_strike, toe_off, next_heel_strike) в індексах."""
    m = contact_mask(force)
    starts, ends = _runs(m)
    cycles = []
    for i in range(len(starts) - 1):
        hs, to, nhs = starts[i], ends[i], starts[i + 1]
        if STRIDE_RANGE[0] <= (nhs - hs) / FS <= STRIDE_RANGE[1]:
            cycles.append((hs, to, nhs))
    cycles = cycles[2:-2]  # відкидаємо перші/останні кроки (розгін, зупинка)
    return np.array(cycles), m


def robust_filter(x: np.ndarray) -> np.ndarray:
    """Маска значень у межах медіана ± 3·MAD (прибирає повороти, спотикання)."""
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-9
    return np.abs(x - med) <= 3 * mad


def cv(x):
    return np.std(x) / np.mean(x) * 100


# Ознаки одного запису
def record_features(sig: pd.DataFrame) -> dict:
    feats = {}
    body = np.median(sig["total_L"] + sig["total_R"])  # проксі ваги тіла, Н
    per_foot = {}
    for side, col, sensors in (("L", "total_L", SENSORS_L), ("R", "total_R", SENSORS_R)):
        force = sig[col].to_numpy()
        cyc, mask = foot_cycles(force)
        stride = (cyc[:, 2] - cyc[:, 0]) / FS
        stance = (cyc[:, 1] - cyc[:, 0]) / FS
        swing = stride - stance
        keep = robust_filter(stride)
        stride, stance, swing, cyc = stride[keep], stance[keep], swing[keep], cyc[keep]

        peaks = np.array([force[a:b].max() for a, b, _ in cyc]) / body
        per_foot[side] = dict(stride=stride, swing=swing, mask=mask)

        feats.update({
            f"n_strides_{side}": len(stride),
            f"stride_mean_{side}": stride.mean(),
            f"stride_cv_{side}": cv(stride),
            f"stance_mean_{side}": stance.mean(),
            f"stance_cv_{side}": cv(stance),
            f"swing_mean_{side}": swing.mean(),
            f"swing_cv_{side}": cv(swing),
            f"stance_pct_{side}": (stance / stride).mean() * 100,
            f"peak_force_{side}": peaks.mean(),
            f"peak_force_cv_{side}": cv(peaks),
        })
        # розподіл навантаження по сенсорах (частка від сумарної сили стопи)
        load = sig[sensors].clip(lower=0).sum()
        for s, v in (load / load.sum()).items():
            feats[f"load_{s}"] = v

    # двосторонні ознаки
    sw_L, sw_R = per_foot["L"]["swing"].mean(), per_foot["R"]["swing"].mean()
    st_L, st_R = per_foot["L"]["stride"].mean(), per_foot["R"]["stride"].mean()
    feats["swing_asym"] = abs(np.log(sw_L / sw_R)) * 100   # gait asymmetry (Plotnik)
    feats["stride_asym"] = abs(st_L - st_R) / ((st_L + st_R) / 2) * 100
    both = per_foot["L"]["mask"] & per_foot["R"]["mask"]
    feats["double_support_pct"] = both.mean() * 100
    feats["cadence"] = 120 / ((st_L + st_R) / 2)           # кроків/хв
    feats["peak_asym"] = abs(feats["peak_force_L"] - feats["peak_force_R"])

    # домінантна частота сумарної сили
    tot = (sig["total_L"] + sig["total_R"]).to_numpy()
    tot = tot - tot.mean()
    spec = np.abs(np.fft.rfft(tot))
    freqs = np.fft.rfftfreq(len(tot), 1 / FS)
    band = (freqs > 0.3) & (freqs < 5)
    feats["dom_freq"] = freqs[band][spec[band].argmax()]
    return feats


def main():
    idx = record_index()
    rows, failed = [], []
    for _, r in idx.iterrows():
        try:
            rows.append({"file": r.file, **record_features(load_record(r.file))})
        except Exception as e:
            failed.append((r.file, str(e)))
    feats = idx.merge(pd.DataFrame(rows), on="file")
    feats.to_csv(OUT / "features.csv", index=False)
    print(f"Записів з ознаками: {len(feats)} / {len(idx)}; помилки: {failed}")
    print(f"Мін. кількість кроків на стопу: {feats[['n_strides_L', 'n_strides_R']].min().min()}")

    # Візуальна перевірка сегментації
    f = idx[(idx.group == "Pt") & (idx.walk == 1)].iloc[0]["file"]
    sig = load_record(f)
    force = sig["total_L"].to_numpy()
    cyc, mask = foot_cycles(force)
    sl = slice(20 * FS, 30 * FS)
    t = sig["time"].to_numpy()
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(t[sl], force[sl], label="Сумарна сила, ліва стопа")
    ax.fill_between(t[sl], 0, force[sl].max(), where=mask[sl], alpha=0.15, label="Фаза опори")
    hs = [c[0] for c in cyc if sl.start <= c[0] < sl.stop]
    ax.plot(t[hs], force[hs], "rv", label="Heel strike")
    ax.set_xlabel("Час, с"); ax.set_ylabel("VGRF, Н")
    ax.set_title(f"Сегментація кроків: {f}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "step_detection.png", dpi=150); plt.close(fig)

    # Порівняння ключових ознак
    key = ["stride_mean_L", "stride_cv_L", "swing_cv_L", "swing_asym",
           "double_support_pct", "cadence", "peak_force_L", "stance_pct_L"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for a, k in zip(axes.ravel(), key):
        sns.boxplot(data=feats, x="group", y=k, ax=a, showfliers=False)
        a.set_xlabel("")
    fig.tight_layout(); fig.savefig(OUT / "feature_boxplots.png", dpi=150); plt.close(fig)

    # Статистика ознак за групами (середнє по суб'єкту)
    num = feats.select_dtypes("number").drop(columns=["label", "walk"])
    subj = num.groupby(feats["subject"]).mean().join(
        feats.groupby("subject")["group"].first())
    summary = subj.groupby("group").agg(["mean", "std"]).T.round(3)
    summary.to_csv(OUT / "feature_summary.csv")
    print(summary.loc[[(k, s) for k in key for s in ("mean", "std")]].to_string())


if __name__ == "__main__":
    main()
