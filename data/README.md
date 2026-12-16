# Data

Two files, both produced by `prepare_data.py` and both small enough to live in
the repo so the app runs with no download.

| file | rows | what it is |
| --- | --- | --- |
| `intel_lab_mote1_clean.csv` | 4,800 | real temperature, humidity and voltage from mote 1 of the Intel Berkeley Research Lab (6-8 March 2004), cleaned, plus a **synthetic** current column |
| `stream_with_faults.csv` | 1,440 | the last 30% of that window with **synthetic** faults injected, plus a `fault_label` ground-truth column |

Columns: `date, time, epoch, moteid, temperature, humidity, light, voltage,
timestamp, current` and, in the stream file, `fault_label`.

`fault_label` is one of `none`, `voltage_sag`, `current_surge`, `temp_spike`,
`flatline_humidity`, `flatline_temperature`.

Nothing here is a real fault. The Intel Lab deployment ran for 37 days and the
published log contains no failure labels, so the faults are injected by
`inject_faults()` in `prepare_data.py`.

Source: Intel Lab Data, http://db.csail.mit.edu/labdata/labdata.html
(collected February-April 2004 by Bodik, Hong, Guestrin, Madden, Paskin and
Thibaux; permission granted to use or reproduce with acknowledgement).
