# JK Wi-Fi Sense: the project

Two Rust programs and a few small Python tools. They analyse the public **Wi-Fi Monostatic Human Sensing (Intel)** sample dataset. Every file in `../results/` comes from here.

> **Data:** Sanson J., Shah R., Frascolla V. (2026). *Human Presence Detection via Wi-Fi Range-Filtered Doppler Spectrum on Commodity Laptops.* IEEE PerCom 2026, WiSense Workshop. https://zenodo.org/records/18594750
> Dataset: https://huggingface.co/datasets/JessicaSanson/Wi-Fi_Monostatic_Human_Sensing_CSI_Intel. CC BY 4.0, Copyright (c) 2026 Intel Corporation.

This is a research proof of concept, not a product. It doesn't make images, it doesn't identify anyone, and it's not a medical device. Only sense spaces where everyone knows about it and agrees.

## What's here
| Path | What it is | Who wrote it |
|---|---|---|
| `script_main.rs.orig`, `script_normalize_csi.py.orig` | the script's code, verbatim | SCRIPT |
| `wifi-human-radar/` | **V1**: the script's crate and normalizer, plus FIX 1 and FIX 2 (below) | SCRIPT + FIX |
| `wifi-sense-v2/` | **V2**: range-Doppler with RustFFT, reading the complex CSI directly | MINE |
| `inspect_csi.py` | checks a downloaded `csi.csv`: header, timestamp format, frame rate, duplicate timestamps, always-zero subcarriers, label frame rate | MINE |
| `evaluate.py` | picks thresholds on the HP laptop and tests them unchanged on the Lenovo laptop and the breathing file | MINE |
| `snapshots.py` | small real-data snapshots for the video (one CSI frame, amplitude traces, a duplicate-timestamp example) | MINE |
| `run_all.sh` | downloads the dataset (about 934 MB), then reproduces every result in `../results/` | MINE |

## The two fixes to the script's code (V1)
Run as written, the script's analyzer can't read the file its own normalizer writes. Both errors are in `../results/03_script_first_run.txt`.
1. **FIX 1** (`scripts/normalize_csi.py`): `event_timeStamp` in the real file is a date string (`11/06/2025 13:43:22.208`), not integer milliseconds. The normalizer now writes `timestamp_ms = round(unix_timestamp * 1000)`, which is also the clock the labels use.
2. **FIX 2** (`src/main.rs`): with `#[serde(flatten)]`, the csv crate infers value types, so `0.0` arrives as a float and can't go into a `HashMap<String, String>`. The map now holds `f64` values.

Nothing else in V1 changed. Both edits are marked `FIX 1 (mine)` / `FIX 2 (mine)` in the source.

## V2: range-Doppler (`wifi-sense-v2/src/main.rs`)
- **Each frame:** `h = (csi1 + csi2) / 2` per subcarrier, then a Hann window across the 512 subcarriers, then a 4× zero-padded inverse FFT. That gives a range profile in 0.234 m bins. The true resolution at 160 MHz is about 0.94 m; padding makes the bins smoother, not sharper.
- **Each window** (128 frames, step 25): for each range bin, subtract the window mean (this removes static echoes), apply a Hann window over time, and run an FFT. Speed is `v = −f·λ/2`, positive meaning moving away.
- **Peak:** in each range bin, the strongest Doppler cell with |v| ≥ 0.05 m/s, divided by that bin's median. The window's peak is the strongest of those at ≥ 0.3 m.
- **Status:** `NO MOVING REFLECTOR` below the presence level (14 dB by default), `WALKING AWAY/TOWARD` at |v| ≥ 0.2 m/s, otherwise `SMALL MOTION`.
- **Timestamps:** frames whose timestamp equals the previous one are kept (about 6% of frames, none of them repeated rows). Only a timestamp that goes backwards is rejected.
- **Options:** `--labels` (for evaluation only), `--json`, `--map` (the range-time map as CSV) and `--breathing` (a 0.1–0.6 Hz search between 1 and 5 m).

## Results (from `../results/20_evaluation.txt`)
Thresholds were chosen on **walking_HP** only, by best balanced accuracy. They were then applied unchanged to **walking_LENOVO** and **Breathing_HP**.

| | V1 (the script's score) | V2 (range-Doppler) |
|---|---|---|
| Movement, HP (tuned here): caught / sitting left alone | 99% / 53% | 82% / 100% |
| Movement, Lenovo (held out) | 100% / 0% | 94% / 100% |
| Breathing person flagged as movement | 452/475 | 72/474 |
| Presence (within 8 m vs beyond), Lenovo | 100% / 0% | 97% / 70% |

- **V1 with the script's own thresholds:** 0 of 326 windows reached MOVEMENT on the walking recording. Median scores were nearly identical for sitting, walking and "out", and about 2.8× higher on the Lenovo laptop.
- **V2 range:** the mean error against the labelled 1 m zone was 0.80 m (HP) and 0.85 m (Lenovo). The walking-away direction was right in 77/81 and 59/61 windows.
- **V2 is wrong here:** it puts a seated person near 1.9 m (sometimes near 8 m). The dataset authors' own figure tracks the seated person much closer to the truth.
- **Breathing experiment:** inconclusive. The walking file, used as a control, looked just as "breathing-like".

**Caveats:**
- The data is 2 walking sessions and 1 breathing session, with 2 subjects and 2 laptops.
- "Out" is only 11 + 20 windows, and there is no empty-room recording.
- Windows overlap, so they aren't independent samples.
- I chose V2's design (window, minimum range and speed) while looking at all the files. Only the thresholds were calibrated on one laptop.

## Run it
```bash
./run_all.sh          # needs Rust, Python 3, curl and about 1 GB free; offline after the download
```
Versions used (Dec 4, 2026): Rust 1.96.0, Python 3.14.0 (standard library only), csv 1.4.0, serde 1.0.229, clap 4.6.10, anyhow 1.0.105, rustfft 6.4.1, serde_json 1.0.154. `cargo audit` found no vulnerabilities in either crate (`../results/30_cargo_audit.txt`).

With the data already downloaded, the last full run took 58 s (`../results/31_run_all.txt`).

To save disk space, the three raw `csi.csv` files (about 932 MB) and the `target/` folders were deleted after the runs. `run_all.sh` downloads and rebuilds them. The normalized V1 inputs stay in `wifi-human-radar/data/`.

**Not tested:** live CSI capture. The ESP32 path in the video is a labelled design only, because no CSI-capable board was used.
