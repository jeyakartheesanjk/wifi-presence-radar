"""Inspect a downloaded csi.csv before normalizing it (the script says: always inspect the actual header).
    python3 inspect_csi.py <csi.csv> [<labels.csv>]
Reports the header, the timestamp format, the real frame rate, which subcarriers are always zero, and how the
label file's frame indices relate to the CSI rows. Standard library only."""
import csv
import math
import sys
from datetime import datetime, timezone


def main(path, labels=None):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        head = next(r)
        print(f"columns: {len(head)}  first 8: {head[:8]}  last: {head[-1]}")
        ix = {name: i for i, name in enumerate(head)}
        n = 0
        t_first = t_last = None
        ev_first = None
        gaps = []
        prev = None
        nz = [0] * 512          # frames in which subcarrier i is non-zero (csi1)
        mag_sum = [0.0] * 512
        meta = {}
        dup = dup_same = 0
        prev_row = None
        for row in r:
            if n == 0:
                ev_first = row[ix["event_timeStamp"]]
                meta = {k: row[ix[k]] for k in ("channel", "bandwidth_MHz", "measurement_time_repetition_ms",
                                                 "frequency_carrier_MHz", "subcarrier_number")}
            t = float(row[ix["unix_timestamp"]])
            if prev is not None:
                gaps.append(t - prev)
                if t == prev:
                    dup += 1
                    dup_same += row[7:] == prev_row
            prev_row = row[7:]
            prev = t
            t_first = t if t_first is None else t_first
            t_last = t
            for i in range(512):
                re_ = float(row[ix[f"csi1-{i}-real"]])
                im = float(row[ix[f"csi1-{i}-imag"]])
                m = math.hypot(re_, im)
                if m > 0:
                    nz[i] += 1
                mag_sum[i] += m
            n += 1
    dur = t_last - t_first
    gaps.sort()
    print(f"event_timeStamp, first row: {ev_first!r}  (not an integer)" if not ev_first.isdigit()
          else f"event_timeStamp, first row: {ev_first}")
    print(f"metadata, first row: {meta}")
    print(f"frames: {n}  duration: {dur:.2f} s  mean rate: {(n - 1) / dur:.1f} frames/s  "
          f"median gap: {gaps[len(gaps) // 2] * 1000:.1f} ms  max gap: {gaps[-1] * 1000:.1f} ms")
    print(f"frames sharing the previous frame's timestamp: {dup} ({dup / n * 100:.1f}%), of which identical rows: "
          f"{dup_same}  -> distinct measurements, bursty host timestamps")
    print(f"gaps over 15 ms: {sum(1 for g in gaps if g > 0.015)}")
    print(f"unix time of first frame: {datetime.fromtimestamp(t_first, timezone.utc).isoformat()}")
    zero = [i for i in range(512) if nz[i] == 0]
    runs, start = [], None
    for i in range(513):
        z = i < 512 and nz[i] == 0
        if z and start is None:
            start = i
        if not z and start is not None:
            runs.append((start, i - 1))
            start = None
    print(f"always-zero subcarriers (csi1): {len(zero)} of 512, ranges: {runs}")
    first64 = sum(1 for i in range(64) if nz[i] == 0)
    print(f"the script's default selection (subcarriers 0-63): {first64} of 64 always zero")
    live = [i for i in range(512) if nz[i] > 0]
    if live:
        means = [mag_sum[i] / n for i in live]
        print(f"mean magnitude of the non-zero subcarriers: min {min(means):.4f}  median "
              f"{sorted(means)[len(means) // 2]:.4f}  max {max(means):.4f}")
    if labels:
        with open(labels, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        last = rows[-1]
        span = (int(last["End Time"]) - int(rows[0]["Start Time"])) / 1000
        print(f"labels: {len(rows)} segments, {span:.1f} s, frame indices 0-{last['End Frame']} "
              f"-> {int(last['End Frame']) / span:.1f} label frames/s vs {(n - 1) / dur:.1f} CSI frames/s")
        print(f"label start time {rows[0]['Start Time']} ms vs first CSI unix time {t_first * 1000:.0f} ms "
              f"({int(rows[0]['Start Time']) - t_first * 1000:+.0f} ms)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
