# IoT sensor anomaly detection dashboard

A Streamlit dashboard that scores four sensor channels (temperature, humidity,
voltage, current) with an Isolation Forest, marks the alerts on live charts, and
keeps an alert log with a root-cause channel.

This is a practice project: the point was to get scikit-learn and Streamlit
working on a streaming sensor pipeline, following the architecture in Mofidul
et al. (2022), *Sensors* 22(22):8980, with the feature ideas from Mishra et al.
(2025), *Future Internet* 17(11):520.

**Read this before you trust a single alert:** temperature, humidity and voltage
are real readings, but they come from a public 2004 lab deployment with no
recorded failures in it. The current column is synthetic, and every fault the
dashboard catches was injected by `prepare_data.py`. The detector is being
graded on homework it set itself. It shows the pipeline works end to end. It is
not evidence that it detects real failures.

![Dashboard running the replay](screenshots/dashboard.png)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run trains the model (about two seconds) and writes it to `models/`.
To see the evaluation numbers instead of the dashboard:

```bash
python train_model.py
```

Python 3.9 or newer. No compiler, GPU or hardware needed.

## What it does

Three input modes in the sidebar:

* **Simulated live stream** replays the shipped stream reading by reading, about
  one reading every 0.3 s by default, with alerts marked in red. You can change
  the replay speed, the sensitivity, the deviation guard and the flatline window
  while it runs.
* **CSV upload** scores your own file with the same four columns.
* **Manual reading** takes four typed values and returns a verdict, with the
  last two stream readings used as rolling history.

Each reading is scored by four checks:

1. **Isolation Forest** over 12 features: the four channels, their 3-step
   rolling means and their 1-step differences (`n_estimators=100`,
   `contamination=0.01`, `random_state=42`), on features scaled with a
   `StandardScaler` fitted to the clean training split.
2. **Flatline check**: a channel that has repeated the same value for longer
   than its calibrated window is treated as stuck. This exists because
   Isolation Forest scores points independently and cannot see stagnation.
3. **Deviation guard**: a reading more than 4 sigma from its training baseline
   raises an alert, and the channel with the largest deviation becomes the
   root-cause column in the alert log.
4. **Range check**: physically impossible values only.

## Results

From `python train_model.py`, trained on the first 70% of the clean window and
scored on the last 30% with injected faults (1,438 readings, 101 of them fault
rows):

| detector | TP | FP | FN | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest only | 10 | 7 | 91 | 0.588 | 0.099 | 0.169 |
| + flatline + deviation guard + range | 55 | 7 | 46 | 0.887 | 0.545 | 0.675 |

Per injected event, the combined detector caught 9 of 9. Spikes, sags and surges
are flagged on the first affected reading; the two flatline events are flagged
22 and 24 readings in, which is the earliest they can be told apart from normal
quantisation. False positives on healthy rows: 7 of 1,337 (0.52%).

The row-level recall of 0.545 is mostly a flatline artefact: once a freeze is
detected it stays flagged, but the earlier part of the freeze is indistinguishable
from a healthy reading, and those rows still count as misses.

The honest reading of that table: the forest on its own catches very little of
what I injected, and most of the detection comes from the deterministic rules
around it. That is worth knowing before anyone puts a forest on a real sensor.

## What I changed or added beyond the papers

* **The flatline rule needed per-channel calibration, and the papers do not
  mention it.** This hardware quantises its readings, so healthy voltage repeats
  the identical value for up to 81 consecutive readings (about 40 minutes).
  A fixed window like "5 identical readings = stuck" fired on healthy data
  constantly. Each channel's threshold is now 1.5x the 99.9th percentile of its
  healthy run length in the training baseline. For the same reason the injected
  flatline events sit on humidity and temperature, where healthy runs are short;
  a frozen voltage reading is not separable from a healthy one on this mote.
* **Added a deviation guard as a detector, not just a diagnostic.** The forest
  under-scores clean step changes: a 15-sigma voltage sag came out with a forest
  score near zero, because the trees saturate at the edge of the training range.
  A per-channel sigma check catches those and doubles as the root-cause column.
* **Added a synthetic current channel with a daily load profile.** Mofidul et al.
  measured real appliance current; the public dataset has no current at all, so
  this column is simulated from a slow daily swing plus noise.
* **Chronological 70/30 split, and warm-up handled explicitly.** The first two
  readings of any frame have no rolling history, so they are dropped rather than
  scored with made-up features.
* **Deep links for demos**: `?pos=176&paused=1` opens the replay at reading 176
  with playback paused. That is how the screenshot above was taken.

## Repo layout

```
app.py             Streamlit dashboard (three input modes)
features.py        feature pipeline, flatline helpers
train_model.py     training, evaluation, saved artifacts
prepare_data.py    builds data/ from the raw Intel Lab download
screenshot.py      dev helper that screenshots the running dashboard
data/              the two CSVs the app uses
models/            created by train_model.py or on first app run
screenshots/       dashboard.png
```

## Data

`data/intel_lab_mote1_clean.csv` is 4,800 readings from **mote 1** of the Intel
Berkeley Research Lab deployment (6-8 March 2004), keeping temperature, humidity
and voltage, dropping physically impossible rows, clipping to the 1st-99th
percentile as Mishra et al. do, and adding the synthetic current column.

`data/stream_with_faults.csv` is the last 30% of that window with faults
injected and a `fault_label` column holding the ground truth: 2 voltage sags
(-0.35 to -0.5 V), 3 current surges (5.5 to 8.5 A), 2 temperature spikes
(+10 to +16 C), and 2 flatlines.

Both files are in the repo, so nothing needs downloading to run it. To rebuild
them from the raw log:

```bash
curl -O https://db.csail.mit.edu/labdata/data.txt.gz
python prepare_data.py --raw data.txt.gz
```

Source: Intel Lab Data, http://db.csail.mit.edu/labdata/labdata.html, collected
by Bodik, Hong, Guestrin, Madden, Paskin and Thibaux, and published with
permission to reuse with acknowledgement.

## Limitations

* Every fault is synthetic, and the detector was tuned with those faults in
  view. Real failures look different.
* Three days of one mote, sampled about every 31 s. No spatial context, no other
  motes, so the cross-sensor methods in Zhang et al. (2013) are not used here.
* No MQTT or hardware path. The guide lists `paho-mqtt` as optional and this
  build leaves it out; `manual reading` and `CSV upload` are the stand-ins for a
  live sensor.
* The deviation guard compares against a fixed baseline, so a genuine slow drift
  in the environment will eventually trip it. On real hardware it should compare
  against a rolling baseline instead.

## Papers

* Mofidul, Alam, Rahman, Jang. "Real-Time Energy Data Acquisition, Anomaly
  Detection, and Monitoring System..." *Sensors* 22(22):8980, 2022.
  https://doi.org/10.3390/s22228980
* Mishra, Jha, Prakash, Rathore. "HEXADWSN: Explainable Ensemble Framework for
  Robust Anomaly Detection in WSNs." *Future Internet* 17(11):520, 2025.
  https://doi.org/10.3390/fi17110520
* Zhang, Ji, Mylaraswamy, Srivastava, Zahedi. "Cooperative Sensor Anomaly
  Detection Using Global Information." *Tsinghua Science and Technology*
  18(3):209-219, 2013.
