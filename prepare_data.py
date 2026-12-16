"""Build the two CSV files the project uses.

Input: the public Intel Berkeley Research Lab sensor log (data.txt.gz, 34 MB,
http://db.csail.mit.edu/labdata/data.txt.gz). This script keeps one mote
(moteid == 1) over a three-day window, adds a synthetic AC current column, and
writes:

    data/intel_lab_mote1_clean.csv   real temperature / humidity / voltage
                                     readings plus the synthetic current
    data/stream_with_faults.csv      the last 30% of that window with synthetic
                                     faults injected and a ground-truth label

Both files are already in the repo, so you only need this script if you want to
rebuild them from the raw download.

Usage:
    python prepare_data.py --raw /path/to/data.txt.gz
"""

import argparse
import gzip
import os

import numpy as np
import pandas as pd

RAW_COLUMNS = ["date", "time", "epoch", "moteid",
               "temperature", "humidity", "light", "voltage"]

MOTE_ID = 1
WINDOW_START = "2004-03-06 00:00:00"
WINDOW_END = "2004-03-09 23:59:59"
MAX_ROWS = 4800
STREAM_FRACTION = 0.30
SEED = 7

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")


def load_mote_window(raw_path):
    """Read the raw log and return the cleaned mote window as a DataFrame."""
    opener = gzip.open if raw_path.endswith(".gz") else open
    with opener(raw_path, "rt") as fh:
        df = pd.read_csv(fh, sep=r"\s+", header=None, names=RAW_COLUMNS)

    df = df[df["moteid"] == MOTE_ID].copy()
    df["timestamp"] = pd.to_datetime(
        df["date"] + " " + df["time"], format="mixed", errors="coerce"
    )
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    window = df[(df["timestamp"] >= WINDOW_START) & (df["timestamp"] <= WINDOW_END)]
    window = window.drop_duplicates(subset="timestamp").head(MAX_ROWS)

    # Drop physically impossible readings (this mote fails hard at the end of
    # March with 122 C readings; the March 6-9 window is before that).
    window = window[
        window["temperature"].between(-10, 60)
        & window["humidity"].between(0, 100)
        & window["voltage"].between(1.5, 3.5)
    ]

    # 1st-99th percentile clipping, as in Mishra et al. (2025), to soften the
    # remaining logging dropouts.
    for col in ("temperature", "humidity", "voltage"):
        lo, hi = window[col].quantile([0.01, 0.99])
        window[col] = window[col].clip(lo, hi)

    window = window.reset_index(drop=True)
    window["elapsed_s"] = (
        window["timestamp"] - window["timestamp"].iloc[0]
    ).dt.total_seconds().astype(int)
    return window


def add_synthetic_current(df, seed=SEED):
    """Add a synthetic AC current column (A).

    This is not measured data. It is a steady appliance-style load: a slow
    daily swing between about 1.8 A and 3.2 A plus Gaussian noise, clipped to
    the 1.5-4.0 A band the guide suggests. A real current channel would come
    from a Hall-effect sensor such as the Gravity SEN0211.
    """
    rng = np.random.default_rng(seed)
    hours = (df["elapsed_s"] / 3600.0).to_numpy()
    load = 2.5 + 0.7 * np.sin(2 * np.pi * (hours - 8.0) / 24.0)
    noise = rng.normal(0.0, 0.08, size=len(df))
    df = df.copy()
    df["current"] = np.clip(load + noise, 1.5, 4.0).round(3)
    return df


def inject_faults(stream, seed=SEED):
    """Inject the four fault types described in the guide.

    Returns the stream with a `fault_label` column: 'none' on healthy rows, or
    the name of the injected fault. Every fault here is synthetic.

    Flatlines are long on purpose. This hardware repeats identical values for
    minutes at a time, so a freeze only becomes distinguishable from normal
    quantisation once it runs well past the healthy baseline. The flatline
    events are therefore put on humidity and temperature, the two channels with
    short healthy runs; a frozen voltage reading is not separable from a healthy
    one on this mote (see the README).
    """
    stream = stream.reset_index(drop=True).copy()
    stream["fault_label"] = "none"
    rng = np.random.default_rng(seed)
    n = len(stream)

    # Space the faults out so a replay shows something within the first
    # minute, then keeps showing something every hundred readings or so.
    spacing = max(18, n // 9)
    slots = list(range(12, n - 60, spacing))[:9]

    kinds = ["voltage_sag", "current_surge", "temp_spike",
             "flatline_humidity", "voltage_sag", "current_surge",
             "temp_spike", "flatline_temperature", "current_surge"]

    for slot, kind in zip(slots, kinds):
        if kind == "voltage_sag":
            length = int(rng.integers(3, 6))
            drop = rng.uniform(0.35, 0.50)
            idx = stream.index[slot:slot + length]
            stream.loc[idx, "voltage"] = (stream.loc[idx, "voltage"] - drop).round(4)

        elif kind == "current_surge":
            length = int(rng.integers(2, 5))
            peak = rng.uniform(5.5, 8.5)
            idx = stream.index[slot:slot + length]
            stream.loc[idx, "current"] = np.round(np.linspace(peak, peak * 0.85, length), 3)

        elif kind == "temp_spike":
            length = int(rng.integers(2, 5))
            jump = rng.uniform(10.0, 16.0)
            idx = stream.index[slot:slot + length]
            stream.loc[idx, "temperature"] = (stream.loc[idx, "temperature"] + jump).round(4)

        elif kind == "flatline_humidity":
            length = int(rng.integers(35, 51))
            idx = stream.index[slot:slot + length]
            stream.loc[idx, "humidity"] = stream.loc[slot - 1, "humidity"]

        elif kind == "flatline_temperature":
            length = int(rng.integers(30, 41))
            idx = stream.index[slot:slot + length]
            stream.loc[idx, "temperature"] = stream.loc[slot - 1, "temperature"]

        stream.loc[stream.index[slot:slot + length], "fault_label"] = kind

    return stream


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data.txt.gz",
                    help="path to the Intel Lab data.txt.gz download")
    args = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    window = add_synthetic_current(load_mote_window(args.raw))
    split = int(len(window) * (1 - STREAM_FRACTION))

    clean_path = os.path.join(DATA_DIR, "intel_lab_mote1_clean.csv")
    window.drop(columns=["elapsed_s"]).to_csv(clean_path, index=False)

    stream = inject_faults(window.iloc[split:].reset_index(drop=True))
    stream_path = os.path.join(DATA_DIR, "stream_with_faults.csv")
    stream.to_csv(stream_path, index=False)

    print(f"window rows: {len(window)}  ({window['timestamp'].iloc[0]} -> {window['timestamp'].iloc[-1]})")
    print(f"train rows (70%): {split}")
    print(f"stream rows (30%): {len(stream)}")
    print(f"fault rows: {(stream['fault_label'] != 'none').sum()} "
          f"({(stream['fault_label'] != 'none').mean() * 100:.1f}%)")
    print(stream["fault_label"].value_counts().to_string())
    print(f"wrote {clean_path}")
    print(f"wrote {stream_path}")


if __name__ == "__main__":
    main()
