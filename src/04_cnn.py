"""1D CNN на сирих сигналах VGRF (end-to-end підхід).

Протокол такий самий, як у baseline: StratifiedGroupKFold за суб'єктами (5 фолдів).
Усередині кожного тренувального фолду 15% суб'єктів відкладаються на validation
для early stopping - тестовий фолд у налаштуванні не бере участі.

Прогнози вікон усереднюються до рівня запису та суб'єкта.

Приклади:
    py -3.12 04_cnn.py                         # основний експеримент, 18 каналів
    py -3.12 04_cnn.py --channels totals       # ablation: лише сумарні сили (2 канали)
    py -3.12 04_cnn.py --split record          # leakage: поділ за записами
    py -3.12 04_cnn.py --split window          # leakage: поділ за вікнами
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from data import FS, RESULTS_DIR, SENSORS_L, SENSORS_R, load_record, record_index

CHANNEL_SETS = {
    "all": SENSORS_L + SENSORS_R + ["total_L", "total_R"],   # 18 каналів
    "sensors": SENSORS_L + SENSORS_R,                          # 16 сенсорів
    "totals": ["total_L", "total_R"],                          # 2 канали
    "left": SENSORS_L + ["total_L"],                           # лише ліва стопа
}

p = argparse.ArgumentParser()
p.add_argument("--channels", default="all", choices=CHANNEL_SETS)
p.add_argument("--split", default="subject", choices=["subject", "record", "window"])
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--win", type=float, default=10.0, help="довжина вікна, с")
p.add_argument("--step", type=float, default=2.5, help="крок вікон, с")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--patience", type=int, default=8)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--tag", default=None)
args = p.parse_args()

TAG = args.tag or f"{args.split}_{args.channels}_w{int(args.win)}"
OUT = RESULTS_DIR / "cnn"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WIN, STEP = int(args.win * FS), int(args.step * FS)
print(f"[{TAG}] device={DEVICE}")


# Дані
def build_windows():
    idx = record_index()
    cols = CHANNEL_SETS[args.channels]
    X, rec_id = [], []
    for i, f in enumerate(idx["file"]):
        sig = load_record(f)
        body = np.median(sig["total_L"] + sig["total_R"])  # нормування на вагу тіла
        x = (sig[cols].to_numpy() / body).astype(np.float32).T  # (C, T)
        x = x[:, 5 * FS:-5 * FS]                             # відкидаємо старт/зупинку
        for s in range(0, x.shape[1] - WIN + 1, STEP):
            X.append(x[:, s:s + WIN])
            rec_id.append(i)
    return idx, np.stack(X), np.array(rec_id)


idx, X, rec_id = build_windows()
y_rec = idx["label"].to_numpy()
subj_rec = idx["subject"].to_numpy()
y_win = y_rec[rec_id]
print(f"Вікон: {len(X)}, форма {X.shape[1:]}, записів: {len(idx)}")


# Модель
class GaitCNN(nn.Module):
    def __init__(self, in_ch, width=(32, 64, 128, 128), dropout=0.5):
        super().__init__()
        layers, c = [], in_ch
        for w in width:
            layers += [nn.Conv1d(c, w, kernel_size=7, padding=3), nn.BatchNorm1d(w),
                       nn.ReLU(), nn.Conv1d(w, w, kernel_size=5, padding=2),
                       nn.BatchNorm1d(w), nn.ReLU(), nn.MaxPool1d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def augment(xb):
    """Випадкове масштабування амплітуди та невеликий зсув у часі."""
    scale = 1 + 0.1 * torch.randn(xb.size(0), 1, 1, device=xb.device)
    shift = int(torch.randint(-50, 51, (1,)))
    return torch.roll(xb * scale, shifts=shift, dims=2)


@torch.no_grad()
def predict(model, Xs):
    model.eval()
    out = []
    for i in range(0, len(Xs), 256):
        xb = torch.from_numpy(Xs[i:i + 256]).to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def record_level(prob_win, win_rec):
    s = pd.Series(prob_win).groupby(win_rec).mean()
    return s.index.to_numpy(), s.to_numpy()


def train_fold(tr_w, va_w, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GaitCNN(X.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    pos = y_win[tr_w].mean()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, device=DEVICE))
    Xtr = torch.from_numpy(X[tr_w])
    ytr = torch.from_numpy(y_win[tr_w].astype(np.float32))

    best, best_state, bad, history = -1, None, 0, []
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            xb, yb = Xtr[b].to(DEVICE), ytr[b].to(DEVICE)
            loss = loss_fn(model(augment(xb)), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        # validation: AUC на рівні записів
        pv = predict(model, X[va_w])
        r, pr = record_level(pv, rec_id[va_w])
        yv = y_rec[r]
        auc = roc_auc_score(yv, pr) if len(np.unique(yv)) > 1 else 0.5
        history.append({"epoch": epoch, "train_loss": tot / len(perm), "val_auc": auc})
        sched.step(auc)
        if auc > best + 1e-4:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, history


def metrics(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y_true, pred),
            "balanced_acc": balanced_accuracy_score(y_true, pred),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba)}


# Крос-валідація
def make_folds(seed):
    """Повертає список (train_windows, test_windows) відповідно до типу поділу."""
    rec_all = np.arange(len(idx))
    if args.split == "subject":
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        rec_folds = cv.split(rec_all, y_rec, subj_rec)
    elif args.split == "record":
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        rec_folds = cv.split(rec_all, y_rec)
    else:  # window
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        return list(cv.split(X, y_win))
    return [(np.flatnonzero(np.isin(rec_id, tr)), np.flatnonzero(np.isin(rec_id, te)))
            for tr, te in rec_folds]


def inner_split(tr_w, seed):
    """Відкладаємо ~15% тренувальних даних на validation (тим самим способом поділу)."""
    if args.split == "window":
        cv = StratifiedKFold(7, shuffle=True, random_state=seed)
        a, b = next(cv.split(tr_w, y_win[tr_w]))
        return tr_w[a], tr_w[b]
    recs = np.unique(rec_id[tr_w])
    if args.split == "subject":
        cv = StratifiedGroupKFold(7, shuffle=True, random_state=seed)
        a, b = next(cv.split(recs, y_rec[recs], subj_rec[recs]))
    else:
        cv = StratifiedKFold(7, shuffle=True, random_state=seed)
        a, b = next(cv.split(recs, y_rec[recs]))
    return (np.flatnonzero(np.isin(rec_id, recs[a])),
            np.flatnonzero(np.isin(rec_id, recs[b])))


rows, oof_all, histories = [], [], []
t0 = time.time()
for seed in range(args.seeds):
    prob_win = np.full(len(X), np.nan)
    for k, (tr_w, te_w) in enumerate(make_folds(seed)):
        fit_w, val_w = inner_split(tr_w, seed)
        model, hist = train_fold(fit_w, val_w, seed * 10 + k)
        prob_win[te_w] = predict(model, X[te_w])
        histories += [{"seed": seed, "fold": k, **h} for h in hist]
        print(f"  seed {seed} fold {k}: epochs={len(hist)}, best val AUC="
              f"{max(h['val_auc'] for h in hist):.3f}  ({time.time() - t0:.0f} s)")

    rows.append({"seed": seed, "level": "window", **metrics(y_win, prob_win)})
    r, pr = record_level(prob_win, rec_id)
    rows.append({"seed": seed, "level": "record", **metrics(y_rec[r], pr)})
    s = pd.DataFrame({"g": subj_rec[r], "y": y_rec[r], "p": pr}).groupby("g").mean()
    rows.append({"seed": seed, "level": "subject", **metrics(s["y"].to_numpy(), s["p"].to_numpy())})
    oof_all.append(pd.DataFrame({"file": idx["file"].to_numpy()[r], "seed": seed, "proba": pr}))

res = pd.DataFrame(rows)
res.insert(0, "tag", TAG)
res.to_csv(OUT / f"metrics_{TAG}.csv", index=False)
pd.concat(oof_all).to_csv(OUT / f"oof_{TAG}.csv", index=False)
pd.DataFrame(histories).to_csv(OUT / f"history_{TAG}.csv", index=False)
(OUT / f"config_{TAG}.json").write_text(json.dumps(vars(args), indent=2))

cols = ["accuracy", "balanced_acc", "f1", "roc_auc"]
summary = res.groupby("level")[cols].agg(lambda s: f"{s.mean():.3f} ± {s.std():.3f}")
print(f"\n=== {TAG}: {args.seeds} seeds, {time.time() - t0:.0f} s ===")
print(summary.to_string())
