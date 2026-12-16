"""Calibrate on one laptop, test on the other: the script's motion score (V1) vs my range-Doppler V2.
    python3 evaluate.py            (reads ../results/04,08,05 and 10,11,12, writes ../results/20_evaluation.*)

Ground truth comes from the dataset's labels.csv, looked up BY TIME (the label frame numbers are not CSI rows).
Two tasks, both decided per window:
  MOVEMENT  positive = walking-zone windows (labels 1-8)        negative = "sit" windows (+ the whole breathing file)
  PRESENCE  positive = any labelled person in range (sit, stand_up, stand_down, zones)   negative = "out" (> 8 m)
Every threshold is chosen on walking_HP ONLY (best balanced accuracy, ties -> middle of the best range), then applied
unchanged to walking_LENOVO (another laptop, another session) and to Breathing_HP. Standard library only."""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
RAW = HERE.parent / "dataset_raw"
V1_WINDOW_MS = 100 * 10          # the script's 100-frame window at ~100 frames/s; V1 prints the LAST frame's time
ZONES = {str(z) for z in range(1, 9)}
PERSON = ZONES | {"sit", "stand_up", "stand_down"}


def labels(rec):
    p = RAW / rec / "labels.csv"
    return [(int(r["Start Time"]), int(r["End Time"]), r["Label"]) for r in csv.DictReader(open(p))] if p.exists() else None


def lookup(ls, t):
    if ls is None:
        return "breathing"
    return next((l for a, b, l in ls if a <= t < b), "(none)")


def v1_windows(fname, rec):
    ls = labels(rec)
    out = []
    for m in re.finditer(r"^t=\s*(\d+) ms \| (.+?)\s*\| score=([\d.]+)", (RES / fname).read_text(), re.M):
        t = int(m.group(1)) - V1_WINDOW_MS / 2
        out.append({"label": lookup(ls, t), "score": float(m.group(3)), "status": m.group(2).strip()})
    return out


def v2_windows(fname, rec):
    ls = labels(rec)
    return [{"label": lookup(ls, w["t_ms"]) if ls else "breathing", "db": w["peak_db"], "speed": abs(w["velocity_mps"])}
            for w in json.loads((RES / fname).read_text())["windows"]]


def rates(pos, neg, thr):
    tp = sum(1 for x in pos if x >= thr)
    tn = sum(1 for x in neg if x < thr)
    sens = tp / len(pos) if pos else float("nan")
    spec = tn / len(neg) if neg else float("nan")
    return {"tp": tp, "pos": len(pos), "tn": tn, "neg": len(neg), "sensitivity": sens, "specificity": spec,
            "balanced": (sens + spec) / 2}


def calibrate(pos, neg):
    cands = sorted(set(pos + neg))
    cands = [(a + b) / 2 for a, b in zip(cands, cands[1:])]
    best = max(rates(pos, neg, c)["balanced"] for c in cands)
    good = [c for c in cands if abs(rates(pos, neg, c)["balanced"] - best) < 1e-12]
    return good[len(good) // 2]


def split(ws, key, posset, negset):
    return ([w[key] for w in ws if w["label"] in posset], [w[key] for w in ws if w["label"] in negset])


def fmt(r):
    return (f"sensitivity {r['tp']}/{r['pos']} ({r['sensitivity'] * 100:.0f}%), specificity {r['tn']}/{r['neg']} "
            f"({r['specificity'] * 100:.0f}%), balanced {r['balanced'] * 100:.0f}%")


def main():
    lines, out = [], {}
    say = lines.append
    v1 = {"HP": v1_windows("04_demo1_walking.txt", "walking_HP"),
          "LENOVO": v1_windows("08_lenovo_same_thresholds.txt", "walking_LENOVO"),
          "BREATH": v1_windows("05_demo2_breathing.txt", "Breathing_HP")}
    v2 = {"HP": v2_windows("10_v2_walking_hp.json", "walking_HP"),
          "LENOVO": v2_windows("11_v2_walking_lenovo.json", "walking_LENOVO"),
          "BREATH": v2_windows("12_v2_breathing.json", "Breathing_HP")}
    say("# 20 · evaluation: calibrate on walking_HP, test unchanged on walking_LENOVO and Breathing_HP")
    say("# ground truth = the dataset's labels.csv, looked up by time; thresholds = best balanced accuracy on HP only")

    # ---------------- V1: the script's motion score
    say("\n## V1 · the script's motion score (mean |diff| / mean amplitude, 64 subcarriers, window 100)")
    for k in ("HP", "LENOVO", "BREATH"):
        groups = {}
        for w in v1[k]:
            g = "zones 1-8" if w["label"] in ZONES else w["label"]
            groups.setdefault(g, []).append(w["score"])
        say(f"  {k:6s} " + " | ".join(f"{g} n={len(v)} median {sorted(v)[len(v) // 2]:.4f}" for g, v in groups.items()))
    pos, neg = split(v1["HP"], "score", ZONES, {"sit"})
    r = rates(pos, neg, 0.08)
    say(f"  the script's own MOVEMENT threshold 0.08 on HP: {fmt(r)}")
    thr = calibrate(pos, neg)
    out["v1_movement_thr"] = thr
    say(f"  MOVEMENT calibrated on HP: score >= {thr:.5f}")
    for k in ("HP", "LENOVO"):
        p, n = split(v1[k], "score", ZONES, {"sit"})
        rr = rates(p, n, thr)
        out[f"v1_movement_{k}"] = rr
        say(f"    {k:6s} {fmt(rr)}{'   <- same data it was tuned on' if k == 'HP' else '   <- held-out laptop'}")
    fa = sum(1 for w in v1["BREATH"] if w["score"] >= thr)
    out["v1_movement_breath_fa"] = [fa, len(v1["BREATH"])]
    say(f"    BREATH still person flagged as movement: {fa}/{len(v1['BREATH'])} ({fa / len(v1['BREATH']) * 100:.0f}%)")
    pos, neg = split(v1["HP"], "score", PERSON, {"out"})
    thr = calibrate(pos, neg)
    out["v1_presence_thr"] = thr
    say(f"  PRESENCE calibrated on HP: score >= {thr:.5f}")
    for k in ("HP", "LENOVO"):
        p, n = split(v1[k], "score", PERSON, {"out"})
        rr = rates(p, n, thr)
        out[f"v1_presence_{k}"] = rr
        say(f"    {k:6s} {fmt(rr)}")

    # ---------------- V2: range-Doppler
    say("\n## V2 · range-Doppler peak (dB over the range bin's Doppler median) and its speed")
    pos, neg = split(v2["HP"], "db", PERSON, {"out"})
    pthr = calibrate(pos, neg)
    out["v2_presence_thr"] = pthr
    say(f"  PRESENCE calibrated on HP: peak >= {pthr:.2f} dB")
    for k in ("HP", "LENOVO"):
        p, n = split(v2[k], "db", PERSON, {"out"})
        rr = rates(p, n, pthr)
        out[f"v2_presence_{k}"] = rr
        say(f"    {k:6s} {fmt(rr)}")
    br = sum(1 for w in v2["BREATH"] if w["db"] >= pthr)
    out["v2_presence_breath"] = [br, len(v2["BREATH"])]
    say(f"    BREATH still person detected as present: {br}/{len(v2['BREATH'])} ({br / len(v2['BREATH']) * 100:.0f}%)")
    for ws in v2.values():
        for w in ws:
            w["move"] = w["speed"] if w["db"] >= pthr else 0.0
    pos, neg = split(v2["HP"], "move", ZONES, {"sit"})
    thr = calibrate(pos, neg)
    out["v2_movement_thr"] = thr
    say(f"  MOVEMENT calibrated on HP: present AND |v| >= {thr:.3f} m/s")
    for k in ("HP", "LENOVO"):
        p, n = split(v2[k], "move", ZONES, {"sit"})
        rr = rates(p, n, thr)
        out[f"v2_movement_{k}"] = rr
        say(f"    {k:6s} {fmt(rr)}{'   <- same data it was tuned on' if k == 'HP' else '   <- held-out laptop'}")
    fa = sum(1 for w in v2["BREATH"] if w["move"] >= thr)
    out["v2_movement_breath_fa"] = [fa, len(v2["BREATH"])]
    say(f"    BREATH still person flagged as movement: {fa}/{len(v2['BREATH'])} ({fa / len(v2['BREATH']) * 100:.0f}%)")
    for k, f in (("HP", "10_v2_walking_hp.json"), ("LENOVO", "11_v2_walking_lenovo.json")):
        s = json.loads((RES / f).read_text())["summary"]
        out[f"v2_range_{k}"] = s
        say(f"  RANGE {k:6s} mean error {s['range_mae_m']:.2f} m, within 1 m {s['within_1m']}/{s['zone_windows']}; "
            f"direction away {s['away_ok']}/{s['away']}, back {s['back_ok']}/{s['back']}")
    say("\n# caveats: 2 walking sessions, 2 subjects, 2 laptops, 1 breathing session. 'out' has only "
        f"{sum(1 for w in v2['HP'] if w['label'] == 'out')} + {sum(1 for w in v2['LENOVO'] if w['label'] == 'out')} "
        "windows, and nobody recorded an empty room. Windows overlap (step 25 of 128), so they are not independent.")
    (RES / "20_evaluation.txt").write_text("\n".join(lines) + "\n")
    (RES / "20_evaluation.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
