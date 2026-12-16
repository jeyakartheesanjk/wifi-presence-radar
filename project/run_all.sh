#!/usr/bin/env bash
# JK Wi-Fi Sense: reproduce every file in ../results on your own machine.
# Needs: Rust (rustup), Python 3, curl, about 1 GB free for the dataset. Offline after the download.
# Dataset: Sanson, Shah, Frascolla (2026), Wi-Fi Monostatic Human Sensing (Intel), CC BY 4.0.
set -euo pipefail
cd "$(dirname "$0")"
RAW=../dataset_raw
B="https://huggingface.co/datasets/JessicaSanson/Wi-Fi_Monostatic_Human_Sensing_CSI_Intel/resolve/main"

echo "== 1. download the sample dataset (about 934 MB) if it is not there yet"
for f in README.md walking_HP/csi.csv walking_HP/labels.csv walking_LENOVO/csi.csv walking_LENOVO/labels.csv \
         Breathing_HP/csi.csv; do
  [ -s "$RAW/$f" ] || { mkdir -p "$RAW/$(dirname "$f")"; curl -fL -o "$RAW/$f" "$B/$f"; }
done

echo "== 2. inspect the real files (header, timestamps, zero subcarriers, label frame rate)"
{ for d in walking_HP walking_LENOVO Breathing_HP; do L=""; [ -f "$RAW/$d/labels.csv" ] && L="$RAW/$d/labels.csv"; echo "\$ python3 inspect_csi.py $d/csi.csv${L:+ $d/labels.csv}"; python3 inspect_csi.py "$RAW/$d/csi.csv" $L; done; } > ../results/02_inspect_csi.txt

RES=../results
rec() {  # rec <file> <shown command> <real command...>: record "$ shown", the output and the exit code
  local out=$1 shown=$2; shift 2
  { echo "\$ $shown"; "$@" 2>&1; echo "[exit $?]"; } | sed "s#$HOME#~#g" > "$RES/$out"
}

echo "== 3. V1: the script's normalizer + analyzer (with FIX 1 and FIX 2, see README)"
(cd wifi-human-radar
 python3 scripts/normalize_csi.py --input "../$RAW/walking_HP/csi.csv" --output data/walking.csv --subcarriers 64
 python3 scripts/normalize_csi.py --input "../$RAW/Breathing_HP/csi.csv" --output data/breathing.csv --subcarriers 64
 python3 scripts/normalize_csi.py --input "../$RAW/walking_LENOVO/csi.csv" --output data/walking_lenovo.csv --subcarriers 64
 cargo build --release --locked
 B1=target/release/wifi-human-radar
 RES=../$RES
 rec 04_demo1_walking.txt "cargo run --release -- --input data/walking.csv --window 100 --step 25" \
     $B1 --input data/walking.csv --window 100 --step 25
 rec 05_demo2_breathing.txt "cargo run --release -- --input data/breathing.csv --window 100 --step 25" \
     $B1 --input data/breathing.csv --window 100 --step 25
 rec 06_demo3_thresholds.txt "cargo run --release -- --input data/walking.csv --window 100 --step 25 --motion-threshold 0.06 --low-change-threshold 0.015" \
     $B1 --input data/walking.csv --window 100 --step 25 --motion-threshold 0.06 --low-change-threshold 0.015
 rec 07_demo4_window.txt "cargo run --release -- --input data/walking.csv --window 200 --step 50" \
     $B1 --input data/walking.csv --window 200 --step 50
 rec 08_lenovo_same_thresholds.txt "cargo run --release -- --input data/walking_lenovo.csv --window 100 --step 25" \
     $B1 --input data/walking_lenovo.csv --window 100 --step 25)

echo "== 4. V2: range-Doppler with RustFFT, reading the complex CSI directly"
(cd wifi-sense-v2
 cargo build --release --locked
 B2=target/release/wifi-sense-v2
 R="../$RAW"
 RES=../$RES
 rec 10_v2_walking_hp.txt "wifi-sense-v2 --input walking_HP/csi.csv --labels walking_HP/labels.csv" \
     $B2 --input $R/walking_HP/csi.csv --labels $R/walking_HP/labels.csv \
     --json $RES/10_v2_walking_hp.json --map $RES/10_v2_walking_hp_map.csv
 rec 11_v2_walking_lenovo.txt "wifi-sense-v2 --input walking_LENOVO/csi.csv --labels walking_LENOVO/labels.csv" \
     $B2 --input $R/walking_LENOVO/csi.csv --labels $R/walking_LENOVO/labels.csv \
     --json $RES/11_v2_walking_lenovo.json --map $RES/11_v2_walking_lenovo_map.csv
 rec 12_v2_breathing.txt "wifi-sense-v2 --input Breathing_HP/csi.csv" \
     $B2 --input $R/Breathing_HP/csi.csv --json $RES/12_v2_breathing.json --map $RES/12_v2_breathing_map.csv
 { rec 13a.txt "wifi-sense-v2 --input Breathing_HP/csi.csv --breathing" $B2 --input $R/Breathing_HP/csi.csv --breathing
   rec 13b.txt "wifi-sense-v2 --input walking_HP/csi.csv --breathing      # control: sitting, standing, walking" \
       $B2 --input $R/walking_HP/csi.csv --breathing
   cat $RES/13a.txt $RES/13b.txt > $RES/13_v2_breathing_experiment.txt; rm -f $RES/13a.txt $RES/13b.txt; })

echo "== 5. calibrate on the HP laptop, test on the Lenovo laptop"
python3 evaluate.py
python3 snapshots.py
echo "done: see ../results/"
