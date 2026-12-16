"""Small real-data snapshots for the explainer visuals (MINE): writes ../results/09_csi_snapshot.json.
  - frame 0 of walking_HP: csi1 magnitude and phase for all 512 subcarriers, and one subcarrier's real/imag
  - the first duplicate timestamp in walking.csv, with its neighbours
  - one subcarrier's amplitude over time (from the normalized data/*.csv) for walking_HP and Breathing_HP,
    with the labels converted to seconds since the first frame
Standard library only."""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "dataset_raw"
DATA = HERE / "wifi-human-radar" / "data"
SC = 100          # subcarrier for the complex-number example
TRACE = "amp_20"  # normalized column for the time traces (subcarrier 20, non-zero)


def frame0(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        row = next(r)
    mag, ph = [], []
    for i in range(512):
        re_, im = float(row[f"csi1-{i}-real"]), float(row[f"csi1-{i}-imag"])
        mag.append(round(math.hypot(re_, im), 2))
        ph.append(round(math.atan2(im, re_), 4))
    return {"unix_timestamp": row["unix_timestamp"], "event_timeStamp": row["event_timeStamp"],
            "magnitude": mag, "phase": ph,
            "example": {"subcarrier": SC, "real": float(row[f"csi1-{SC}-real"]),
                        "imag": float(row[f"csi1-{SC}-imag"])}}


def trace(path, labels=None, every=2):
    t, v = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for k, row in enumerate(csv.DictReader(f)):
            if k % every == 0:
                t.append(int(row["timestamp_ms"]))
                v.append(round(float(row[TRACE]), 2))
    t0 = t[0]
    out = {"column": TRACE, "t_s": [round((x - t0) / 1000, 3) for x in t], "amp": v}
    if labels:
        out["labels"] = [{"label": r["Label"], "start_s": round((int(r["Start Time"]) - t0) / 1000, 3),
                          "end_s": round((int(r["End Time"]) - t0) / 1000, 3)}
                         for r in csv.DictReader(open(labels, newline=""))]
    return out


def dup_example(path, col="amp_6"):
    """the first frame that shares its timestamp with the previous one, with two frames either side"""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [(int(r["timestamp_ms"]), float(r[col])) for _, r in zip(range(2000), csv.DictReader(f))]
    i = next(k for k in range(1, len(rows)) if rows[k][0] == rows[k - 1][0])
    return {"column": col, "frames": [{"row": k, "timestamp_ms": rows[k][0], "value": round(rows[k][1], 3)}
                                      for k in range(i - 2, i + 2)]}


if __name__ == "__main__":
    snap = {"frame0_walking_HP": frame0(RAW / "walking_HP" / "csi.csv"),
            "trace_walking_HP": trace(DATA / "walking.csv", RAW / "walking_HP" / "labels.csv"),
            "trace_breathing_HP": trace(DATA / "breathing.csv"),
            "dup_walking_HP": dup_example(DATA / "walking.csv")}
    out = HERE.parent / "results" / "09_csi_snapshot.json"
    out.write_text(json.dumps(snap))
    print(f"wrote {out.name}: {out.stat().st_size} bytes")
