"""Train the scaler + Isolation Forest, save the artifacts, and score the
fault-injected stream against its ground-truth labels.

Run this once before starting the dashboard:

    python train_model.py

Outputs into models/:
    scaler.joblib     fitted StandardScaler
    iforest.joblib    fitted IsolationForest(n_estimators=100, contamination=0.01)
    model_meta.json   channel baselines, feature order, thresholds

The headline numbers this prints are deliberately modest. The model is trained
on the first 70% of a clean public dataset and scored on synthetic faults that
prepare_data.py injected. That measures whether the pipeline works, not whether
it detects real failures.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from features import (CHANNELS, ROLLING_WINDOW, build_features,
                      feature_columns, flatline_thresholds, run_lengths)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MODEL_DIR = os.path.join(HERE, "models")

CLEAN_CSV = os.path.join(DATA_DIR, "intel_lab_mote1_clean.csv")
STREAM_CSV = os.path.join(DATA_DIR, "stream_with_faults.csv")

TRAIN_FRACTION = 0.70
N_ESTIMATORS = 100
CONTAMINATION = 0.01
RANDOM_STATE = 42
FLATLINE_K = 10
Z_THRESHOLD = 4.0

# Only physically impossible values. These are a safety net, not the detector.
RANGE_BOUNDS = {
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "voltage": (1.5, 3.5),
    "current": (0.0, 20.0),
}


def train(verbose=True):
    """Fit the scaler and forest on the clean training split."""
    clean = pd.read_csv(CLEAN_CSV, parse_dates=["timestamp"])
    features = build_features(clean, ROLLING_WINDOW)
    split = int(len(features) * TRAIN_FRACTION)
    train_x = features.iloc[:split]

    scaler = StandardScaler().fit(train_x)
    forest = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ).fit(scaler.transform(train_x))

    train_scores = forest.decision_function(scaler.transform(train_x))

    baseline_raw = clean.iloc[: int(len(clean) * TRAIN_FRACTION)]
    baseline_p999_run = {
        channel: float(np.percentile(run_lengths(baseline_raw[channel]), 99.9))
        for channel in CHANNELS
    }
    thresholds = flatline_thresholds(baseline_p999_run, FLATLINE_K)

    meta = {
        "feature_columns": feature_columns(ROLLING_WINDOW),
        "channels": CHANNELS,
        "rolling_window": ROLLING_WINDOW,
        "n_estimators": N_ESTIMATORS,
        "contamination": CONTAMINATION,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(train_x)),
        "train_score_percentiles": {
            str(p): float(np.percentile(train_scores, p))
            for p in (0.5, 1, 2, 5, 10, 25, 50, 75, 100)
        },
        "channel_baseline": {
            channel: {
                "mean": float(baseline_raw[channel].mean()),
                "std": float(baseline_raw[channel].std()),
            }
            for channel in CHANNELS
        },
        "range_bounds": RANGE_BOUNDS,
        "flatline_k": FLATLINE_K,
        "flatline_p999_run": baseline_p999_run,
        "flatline_thresholds": thresholds,
        "z_threshold": Z_THRESHOLD,
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.joblib"))
    joblib.dump(forest, os.path.join(MODEL_DIR, "iforest.joblib"))
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    if verbose:
        print(f"trained on {len(train_x)} rows, {len(meta['feature_columns'])} features")
        print(f"forest flags ~{CONTAMINATION:.0%} of training rows as outliers "
              f"(score threshold {np.percentile(train_scores, 1):.4f})")
        print("flatline thresholds (ticks): "
              + ", ".join(f"{c}={v}" for c, v in thresholds.items()))
        print(f"wrote {MODEL_DIR}/scaler.joblib, iforest.joblib, model_meta.json")

    return scaler, forest, meta


def load_artifacts():
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    forest = joblib.load(os.path.join(MODEL_DIR, "iforest.joblib"))
    with open(os.path.join(MODEL_DIR, "model_meta.json")) as fh:
        meta = json.load(fh)
    return scaler, forest, meta


def score_frame(raw, scaler, forest, meta, threshold=None, z_threshold=None, k=None):
    """Score any raw reading frame. Returns the scored frame.

    The first `rolling_window` rows are warm-up and come back dropped.
    """
    features = build_features(raw, meta["rolling_window"])
    raw = raw.loc[features.index].copy()

    scores = forest.decision_function(scaler.transform(features))
    if threshold is None:
        threshold = meta["train_score_percentiles"]["1"]
    raw["score"] = scores
    raw["iforest_flag"] = scores < threshold

    # Physical range check.
    raw["range_flag"] = False
    for channel, (lo, hi) in meta["range_bounds"].items():
        raw["range_flag"] |= (raw[channel] < lo) | (raw[channel] > hi)

    # Flatline check, calibrated per channel.
    thresholds = flatline_thresholds(meta["flatline_p999_run"],
                                     meta["flatline_k"] if k is None else k)
    flat = np.zeros(len(raw), dtype=bool)
    for channel in CHANNELS:
        runs = np.ones(len(raw), dtype=int)
        values = raw[channel].to_numpy()
        for i in range(1, len(values)):
            runs[i] = runs[i - 1] + 1 if values[i] == values[i - 1] else 1
        flat |= runs >= int(thresholds[channel])
    raw["flatline_flag"] = flat

    # Channel deviation guard: how far the reading sits from its training
    # baseline, in sigmas. Gives a per-channel root cause and catches step
    # changes the forest under-scores because the trees saturate at the edges.
    if z_threshold is None:
        z_threshold = meta["z_threshold"]
    z = pd.DataFrame({
        channel: (raw[channel] - meta["channel_baseline"][channel]["mean"]).abs()
        / meta["channel_baseline"][channel]["std"]
        for channel in CHANNELS
    })
    raw["top_channel"] = z.idxmax(axis=1)
    raw["top_z"] = z.max(axis=1).round(2)
    raw["zguard_flag"] = z.max(axis=1) > float(z_threshold)

    raw["flagged"] = (raw["iforest_flag"] | raw["range_flag"]
                      | raw["flatline_flag"] | raw["zguard_flag"])
    return raw


def score_stream(scaler, forest, meta, threshold=None, z_threshold=None, k=None):
    """Score the shipped fault-injected stream."""
    stream = pd.read_csv(STREAM_CSV, parse_dates=["timestamp"])
    return score_frame(stream, scaler, forest, meta, threshold, z_threshold, k)


def _prf(pred, truth):
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return tp, fp, fn, precision, recall, f1


def _events(raw):
    """Consecutive fault rows grouped into one event each."""
    labels = raw["fault_label"].to_numpy()
    flagged = raw["flagged"].to_numpy()
    events, start = [], None
    for i, label in enumerate(labels):
        if label != "none" and start is None:
            start = i
        elif label == "none" and start is not None:
            events.append((start, i))
            start = None
    if start is not None:
        events.append((start, len(labels)))
    out = []
    for start, end in events:
        hits = np.flatnonzero(flagged[start:end])
        out.append({
            "fault": labels[start],
            "ticks": end - start,
            "detected": bool(hits.size),
            "delay_ticks": int(hits[0]) if hits.size else None,
            "flagged_ticks": int(hits.size),
        })
    return out


def report(raw):
    truth = raw["fault_label"] != "none"

    print()
    print(f"scored {len(raw)} stream rows, {int(truth.sum())} of them fault rows "
          f"({truth.mean() * 100:.1f}%)")
    print()
    print(f"{'detector':<34}{'TP':>5}{'FP':>5}{'FN':>5}{'prec':>8}{'rec':>8}{'F1':>8}")
    for name, pred in (
        ("Isolation Forest only", raw["iforest_flag"]),
        ("+ flatline + range + 4-sigma", raw["flagged"]),
    ):
        tp, fp, fn, p, r, f1 = _prf(pred, truth)
        print(f"{name:<34}{tp:>5}{fp:>5}{fn:>5}{p:>8.3f}{r:>8.3f}{f1:>8.3f}")

    print()
    print("row-level detection per injected fault type (combined detector):")
    for label in sorted(raw["fault_label"].unique()):
        if label == "none":
            continue
        rows = raw[raw["fault_label"] == label]
        print(f"  {label:<22} {int(rows['flagged'].sum()):>4}/{len(rows):<4} rows")

    print()
    print("event-level detection (an alert fires once per event):")
    events = _events(raw)
    for ev in events:
        status = (f"flagged {ev['flagged_ticks']}/{ev['ticks']} ticks, "
                  f"first alert {ev['delay_ticks']} ticks in"
                  if ev["detected"] else "MISSED")
        print(f"  {ev['fault']:<22} {status}")
    caught = sum(1 for ev in events if ev["detected"])
    print(f"  {caught}/{len(events)} injected events detected")

    print()
    print("false positives on healthy rows: "
          f"{int((raw['flagged'] & ~truth).sum())} of {int((~truth).sum())} "
          f"({(raw['flagged'] & ~truth).sum() / max(1, (~truth).sum()) * 100:.2f}%)")
    print()
    print("Reminder: those faults were injected by prepare_data.py. This is a "
          "pipeline check, not evidence of real fault detection.")


def main():
    scaler, forest, meta = train()
    report(score_stream(scaler, forest, meta))


if __name__ == "__main__":
    main()
