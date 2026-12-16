"""Feature pipeline shared by train_model.py and app.py.

Four raw channels, each expanded into three columns:
    value, 3-step rolling mean, 1-step first difference

The rolling mean gives the forest a little temporal context and the first
difference gives it local velocity, which is the trick the guide borrows from
Mishra et al. (2025) to stop Isolation Forest from treating every point as
independent.
"""

import numpy as np
import pandas as pd

CHANNELS = ["temperature", "humidity", "voltage", "current"]
ROLLING_WINDOW = 3


def feature_columns(window=ROLLING_WINDOW):
    """Column order used for training and inference. Keep this stable."""
    cols = []
    for channel in CHANNELS:
        cols.append(channel)
        cols.append(f"{channel}_mean_{window}")
        cols.append(f"{channel}_diff")
    return cols


def build_features(df, window=ROLLING_WINDOW):
    """Return the feature frame for a raw reading frame.

    Rows without enough history for the rolling mean or the difference are
    dropped, so the first `window` rows of any frame are warm-up.
    """
    out = pd.DataFrame(index=df.index)
    for channel in CHANNELS:
        out[channel] = df[channel].astype(float)
        out[f"{channel}_mean_{window}"] = (
            df[channel].astype(float).rolling(window, min_periods=window).mean()
        )
        out[f"{channel}_diff"] = df[channel].astype(float).diff()

    out = out.dropna()
    return out[feature_columns(window)]


def run_lengths(values):
    """Length of every run of identical consecutive values."""
    values = list(values)
    if not values:
        return np.array([])
    runs, current = [], 1
    for i in range(1, len(values)):
        if values[i] == values[i - 1]:
            current += 1
        else:
            runs.append(current)
            current = 1
    runs.append(current)
    return np.asarray(runs)


def flatline_thresholds(baseline_p999_run, k, margin=1.5):
    """Per-channel tick count that counts as a stuck sensor.

    The Intel Lab motes quantise their readings, so healthy channels repeat
    identical values for long stretches: 99.9% of healthy voltage runs are
    under ~55 ticks. A single fixed window therefore floods the dashboard with
    false alarms. Each channel's threshold is 1.5x the 99.9th percentile of its
    healthy run length, with the dashboard's flatline slider acting as a floor.
    """
    return {
        channel: int(max(np.ceil(float(baseline_p999_run[channel]) * margin), int(k)))
        for channel in CHANNELS
    }


def flatline_channels(df, thresholds):
    """Channels that have been frozen for at least their own threshold."""
    stuck = []
    for channel in CHANNELS:
        need = int(thresholds[channel])
        tail = df[channel].tail(need).to_numpy(dtype=float)
        if len(tail) == need and float(tail.max() - tail.min()) == 0.0:
            stuck.append(channel)
    return stuck
