"""Streamlit dashboard for the IoT sensor anomaly detection demo.

Run it with:

    streamlit run app.py

Three input modes in the sidebar:
  * Simulated live stream - replays data/stream_with_faults.csv reading by
    reading, with the injected faults visible as red markers.
  * CSV upload - scores your own file with the same four columns.
  * Manual reading - type four sensor values and see the verdict immediately.

Data provenance: temperature, humidity and voltage are real readings from mote
1 of the Intel Berkeley Research Lab deployment (2004). The current column and
every fault in the replay are synthetic. See README.md.
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from features import CHANNELS, build_features, flatline_channels, flatline_thresholds
from train_model import (CLEAN_CSV, STREAM_CSV, load_artifacts, score_frame,
                         train)

HERE = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT = os.path.join(HERE, "screenshots", "dashboard.png")

UNITS = {
    "temperature": "°C",
    "humidity": "%",
    "voltage": "V",
    "current": "A",
}

LABELS = {
    "temperature": "Temperature",
    "humidity": "Humidity",
    "voltage": "Voltage",
    "current": "Current",
}


@st.cache_resource
def get_model():
    """Load the saved artifacts, training them first if they are missing."""
    if not os.path.exists(os.path.join(HERE, "models", "iforest.joblib")):
        train(verbose=False)
    return load_artifacts()


@st.cache_data
def load_stream():
    return pd.read_csv(STREAM_CSV, parse_dates=["timestamp"])


@st.cache_data
def score_cached(sensitivity, sigma, k):
    """Score the replay stream once per set of detector settings.

    The forest threshold comes from the stored percentiles of the training
    scores, interpolated to the sensitivity slider. It is a demo knob, not a
    calibrated guarantee.
    """
    scaler, forest, meta = get_model()
    grid = sorted((float(p), v) for p, v in meta["train_score_percentiles"].items())
    threshold = float(np.interp(sensitivity, [g[0] for g in grid],
                                [g[1] for g in grid]))
    return score_frame(load_stream(), scaler, forest, meta,
                       threshold=threshold, z_threshold=sigma, k=k)


def detectors_for(row):
    """Human-readable list of what fired on one reading."""
    fired = []
    if row.get("iforest_flag"):
        fired.append("isolation forest")
    if row.get("zguard_flag"):
        fired.append(f"deviation ({row['top_z']:.1f} sigma)")
    if row.get("flatline_flag"):
        fired.append("flatline")
    if row.get("range_flag"):
        fired.append("out of range")
    return ", ".join(fired) if fired else "-"


def alert_table(view):
    hits = view[view["flagged"]]
    if hits.empty:
        return hits.assign(detector=[], channel=[], sigma=[], score=[])
    table = pd.DataFrame({
        "timestamp": hits["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "detector": [detectors_for(r) for _, r in hits.iterrows()],
        "channel": hits["top_channel"],
        "sigma": hits["top_z"],
        "forest score": hits["score"].round(4),
        "injected fault": hits["fault_label"] if "fault_label" in hits else "-",
    })
    return table.reset_index(drop=True)


def plot_channels(view, height=620):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        vertical_spacing=0.045,
                        subplot_titles=[f"{LABELS[c]} ({UNITS[c]})" for c in CHANNELS])
    for i, channel in enumerate(CHANNELS, start=1):
        fig.add_trace(
            go.Scatter(x=view["timestamp"], y=view[channel], mode="lines",
                       name=LABELS[channel], line=dict(width=1.4),
                       showlegend=False),
            row=i, col=1,
        )
        # Mark each alert on the channel that triggered it, so the marker
        # points at the reading that moved, not at all four at once.
        hits = view[view["flagged"] & (view["top_channel"] == channel)]
        if not hits.empty:
            fig.add_trace(
                go.Scatter(x=hits["timestamp"], y=hits[channel], mode="markers",
                           name="alert", marker=dict(color="#d62728", size=7,
                                                     symbol="x"),
                           showlegend=(i == 1)),
                row=i, col=1,
            )
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      template="plotly_white",
                      legend=dict(orientation="h", y=1.06, x=0))
    return fig


def metric_cards(row, meta):
    cols = st.columns(4)
    for col, channel in zip(cols, CHANNELS):
        baseline = meta["channel_baseline"][channel]["mean"]
        delta = row[channel] - baseline
        col.metric(f"{LABELS[channel]} ({UNITS[channel]})",
                   f"{row[channel]:.3f}",
                   f"{delta:+.3f} vs baseline",
                   delta_color="off")


def banner(view):
    recent = view.tail(6)
    if recent["flagged"].any():
        fired = detectors_for(recent[recent["flagged"]].iloc[-1])
        st.error(f"Alert: last flagged reading on {recent[recent['flagged']].iloc[-1]['top_channel']} "
                 f"({fired}).")
    elif view["flagged"].any():
        st.warning("No alert in the last few readings. Earlier alerts are marked in red.")
    else:
        st.success("All channels nominal.")


def sidebar_controls():
    st.sidebar.title("Controls")
    mode = st.sidebar.radio(
        "Input mode",
        ["Simulated live stream", "CSV upload", "Manual reading"],
    )
    st.sidebar.divider()
    sensitivity = st.sidebar.slider(
        "Isolation Forest sensitivity (contamination %)",
        min_value=0.5, max_value=10.0, value=1.0, step=0.5,
        help="Lower means fewer alerts from the forest alone.",
    )
    sigma = st.sidebar.slider(
        "Channel deviation guard (sigma)",
        min_value=3.0, max_value=12.0, value=4.0, step=0.5,
        help="A reading this many sigmas from its training baseline raises an alert.",
    )
    k = st.sidebar.slider(
        "Flatline window floor (ticks)",
        min_value=5, max_value=60, value=10, step=1,
        help="Per-channel thresholds are calibrated on the clean baseline and "
             "never drop below this floor.",
    )
    speed = st.sidebar.slider("Replay speed (seconds per reading)",
                              0.05, 1.5, 0.30, 0.05)
    return mode, sensitivity, sigma, k, speed


def stream_mode(sensitivity, sigma, k, speed):
    scored = score_cached(sensitivity, sigma, k)
    last = len(scored) - 1

    query_start = st.query_params.get("pos")
    if "pos" not in st.session_state:
        st.session_state.pos = int(query_start) if query_start else 0
    st.session_state.pos = max(0, min(st.session_state.pos, last))

    # Deep link for demos and screenshots: ?pos=176&paused=1
    paused_default = str(st.query_params.get("paused", "0")).lower() in ("1", "true", "yes")

    left, right = st.columns([1, 3])
    with left:
        playing = st.toggle("Playing", value=not paused_default)
    with right:
        st.caption(f"Reading {st.session_state.pos + 1} of {last + 1} in the replay "
                   f"({scored['timestamp'].iloc[0]:%Y-%m-%d %H:%M} onward, "
                   f"sampled every ~31 s by the original hardware).")

    view = scored.iloc[: st.session_state.pos + 1]
    row = view.iloc[-1]

    banner(view)
    metric_cards(row, get_model()[2])

    st.plotly_chart(plot_channels(view), width="stretch")

    st.subheader("Alert log")
    table = alert_table(view)
    if table.empty:
        st.write("No alerts yet.")
    else:
        st.dataframe(table, width="stretch", height=240)
        st.download_button("Download alert log (CSV)",
                           table.to_csv(index=False).encode(),
                           file_name="alerts.csv", mime="text/csv")
        st.caption(f"{len(table)} flagged readings out of {len(view)} so far.")

    with st.expander("Detector settings and data provenance"):
        meta = get_model()[2]
        st.write("Flatline thresholds (ticks): "
                 + ", ".join(f"{c} = {v}" for c, v in
                             flatline_thresholds(meta["flatline_p999_run"], k).items()))
        st.write("Channel baseline (mean, sigma) from the clean training split:")
        st.dataframe(pd.DataFrame(meta["channel_baseline"]).T.round(4))
        st.write("Temperature, humidity and voltage are real readings from mote 1 "
                 "of the Intel Berkeley Research Lab deployment (Feb-Apr 2004). "
                 "The current column is synthetic, and every fault in this replay "
                 "was injected by prepare_data.py.")

    if playing and st.session_state.pos < last:
        import time
        time.sleep(speed)
        st.session_state.pos += 1
        st.rerun()


def upload_mode(sensitivity, sigma, k):
    st.info("Upload a CSV with columns: timestamp (optional), temperature, "
            "humidity, voltage, current.")
    uploaded = st.file_uploader("Sensor CSV", type=["csv"])
    if uploaded is None:
        return
    raw = pd.read_csv(uploaded)
    missing = [c for c in CHANNELS if c not in raw.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        return
    if "timestamp" in raw.columns:
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    else:
        raw["timestamp"] = pd.RangeIndex(len(raw))

    scaler, forest, meta = get_model()
    scored = score_frame(raw, scaler, forest, meta, z_threshold=sigma, k=k)
    if scored.empty:
        st.error("Not enough rows to build the rolling features.")
        return

    banner(scored)
    metric_cards(scored.iloc[-1], meta)
    st.plotly_chart(plot_channels(scored), width="stretch")
    table = alert_table(scored)
    st.subheader("Alert log")
    if table.empty:
        st.write("No alerts in this file.")
    else:
        st.dataframe(table, width="stretch", height=260)
        st.download_button("Download alert log (CSV)",
                           table.to_csv(index=False).encode(),
                           file_name="alerts.csv", mime="text/csv")


def manual_mode(sensitivity, sigma, k):
    scaler, forest, meta = get_model()
    st.write("Type a reading. The last two readings of the replay stream are used "
             "as history so the rolling features mean something.")

    history = load_stream().tail(meta["rolling_window"] - 1)[CHANNELS].reset_index(drop=True)
    defaults = {
        "temperature": float(round(history["temperature"].iloc[-1], 3)),
        "humidity": float(round(history["humidity"].iloc[-1], 3)),
        "voltage": float(round(history["voltage"].iloc[-1], 4)),
        "current": float(round(history["current"].iloc[-1], 3)),
    }

    cols = st.columns(4)
    values = {}
    for col, channel in zip(cols, CHANNELS):
        values[channel] = col.number_input(
            f"{LABELS[channel]} ({UNITS[channel]})",
            value=defaults[channel], step=0.1, format="%.4f",
            key=f"manual_{channel}",
        )

    frame = pd.concat([history, pd.DataFrame([values])], ignore_index=True)
    frame["timestamp"] = pd.date_range("2004-03-08 06:00", periods=len(frame), freq="31s")
    scored = score_frame(frame, scaler, forest, meta, z_threshold=sigma, k=k)
    row = scored.iloc[-1]

    banner(scored)
    metric_cards(row, meta)
    st.write(f"Forest score: **{row['score']:.4f}** "
             f"(flagged below {meta['train_score_percentiles']['1']:.4f})")
    st.write(f"Furthest channel from baseline: **{row['top_channel']}** at "
             f"**{row['top_z']:.2f} sigma**")
    st.write(f"Detectors: {detectors_for(row)}")
    with st.expander("How to read this"):
        st.write("The forest looks at 12 numbers: the four channels, their 3-step "
                 "rolling means and their step differences. The deviation guard "
                 "compares each raw channel with its training baseline. The "
                 "flatline check needs a long run of identical values, so it will "
                 "not fire on a single typed reading.")


def main():
    st.set_page_config(page_title="IoT sensor anomaly detection",
                       layout="wide")
    st.title("IoT sensor anomaly detection")
    st.caption("Isolation Forest on temperature, humidity, voltage and current, "
               "with a flatline check and a per-channel deviation guard. "
               "Replay data: Intel Berkeley Research Lab, mote 1 (2004), plus "
               "synthetic current and injected faults.")

    mode, sensitivity, sigma, k, speed = sidebar_controls()

    if mode == "Simulated live stream":
        stream_mode(sensitivity, sigma, k, speed)
    elif mode == "CSV upload":
        upload_mode(sensitivity, sigma, k)
    else:
        manual_mode(sensitivity, sigma, k)


if __name__ == "__main__":
    main()
