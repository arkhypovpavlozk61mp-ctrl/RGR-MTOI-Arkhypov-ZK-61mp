"""Завантаження датасету Gait in Parkinson's Disease (PhysioNet, gaitpdb 1.0.0)."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "gait-in-parkinsons-disease-1.0.0"
RESULTS_DIR = ROOT / "results"

FS = 100  # Гц
SENSORS_L = [f"L{i}" for i in range(1, 9)]
SENSORS_R = [f"R{i}" for i in range(1, 9)]
COLUMNS = ["time", *SENSORS_L, *SENSORS_R, "total_L", "total_R"]

_NAME_RE = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d+)_(\d+)\.txt$")


def record_index() -> pd.DataFrame:
    """Таблиця всіх записів: файл, суб'єкт, дослідження, група, номер проходу."""
    rows = []
    for f in sorted(DATA_DIR.glob("*.txt")):
        m = _NAME_RE.match(f.name)
        if not m:
            continue
        study, grp, subj, walk = m.groups()
        rows.append({
            "file": f.name,
            "subject": f"{study}{grp}{subj}",
            "study": study,
            "group": grp,
            "label": int(grp == "Pt"),  # 1 = хвороба Паркінсона
            "walk": int(walk),
            "dual_task": study == "Ga" and int(walk) == 10,
        })
    return pd.DataFrame(rows)


def load_record(file_name: str) -> pd.DataFrame:
    """Сигнали одного запису (19 колонок, 100 Гц)."""
    arr = np.loadtxt(DATA_DIR / file_name)
    return pd.DataFrame(arr, columns=COLUMNS)


def load_demographics() -> pd.DataFrame:
    # Рядки файлу мають різну кількість хвостових табуляцій - читаємо вручну
    raw = (DATA_DIR / "demographics.txt").read_text(encoding="latin-1").splitlines()
    header = raw[0].split("\t")[:20]
    rows = [ln.split("\t")[:20] for ln in raw[1:]]
    rows = [r for r in rows if r and re.match(r"^(Ga|Ju|Si)(Co|Pt)\d+$", r[0].strip())]
    df = pd.DataFrame(rows, columns=header)
    df["ID"] = df["ID"].str.strip()
    num = [c for c in header if c not in ("ID", "Study")]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    # Дослідження Ju записує зріст у см, інші - у м
    df.loc[df["Height"] > 3, "Height"] /= 100
    df["Gender"] = df["Gender"].map({1: "M", 2: "F"})
    return df.rename(columns={"ID": "subject"})
