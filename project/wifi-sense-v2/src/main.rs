//! JK Wi-Fi Sense V2 (MINE, not in the script): range-Doppler processing with RustFFT, the "next step" the script
//! names. It reads the dataset's calibrated complex CSI directly (no normalizer), so phase is kept.
//!
//! Per frame:   h[k] = (csi1[k] + csi2[k]) / 2, k = 0..511 (complex)
//!              range profile = IFFT(Hann(k) * h, zero-padded 4x)  -> bins of c / (2 * 160 MHz) / 4 = 0.234 m
//! Per window:  for each range bin: subtract the window mean (removes everything that does not move),
//!              Hann over time, FFT -> Doppler.  v = -f * lambda / 2 (a growing path turns the phase negative,
//!              so moving AWAY is a negative frequency: positive v = away).
//!              CFAR-style normalization: each range bin divided by its median over the Doppler bins.
//!              Peak = strongest cell with range >= --min-range and |v| >= --min-speed.
//! Status:      peak < --presence-db            -> NO MOVING REFLECTOR
//!              |v| >= --walk-speed               -> WALKING (away / toward)
//!              otherwise                         -> SMALL MOTION
//! With --labels the ground truth is looked up BY TIME (the labels' frame numbers count ~7 per second, not CSI rows).
use anyhow::{bail, Context, Result};
use clap::Parser;
use rustfft::{num_complex::Complex32, FftPlanner};
use serde::Serialize;
use std::path::PathBuf;

const C: f64 = 299_792_458.0;

#[derive(Parser, Debug)]
struct Args {
    /// the dataset's csi.csv (complex CSI)
    #[arg(long)]
    input: PathBuf,
    /// optional ground-truth labels.csv (used only for evaluation)
    #[arg(long)]
    labels: Option<PathBuf>,
    #[arg(long, default_value_t = 128)]
    window: usize,
    #[arg(long, default_value_t = 25)]
    step: usize,
    #[arg(long, default_value_t = 4)]
    pad: usize,
    #[arg(long, default_value_t = 9.0)]
    max_range: f64,
    #[arg(long, default_value_t = 0.3)]
    min_range: f64,
    #[arg(long, default_value_t = 0.05)]
    min_speed: f64,
    #[arg(long, default_value_t = 14.0)]
    presence_db: f64,
    #[arg(long, default_value_t = 0.2)]
    walk_speed: f64,
    /// write every window + the summary as JSON
    #[arg(long)]
    json: Option<PathBuf>,
    /// write the range-time map (per window: the strongest normalized Doppler cell of each range bin, dB) as CSV
    #[arg(long)]
    map: Option<PathBuf>,
    /// breathing experiment instead: 30 s windows, strongest 0.1-0.6 Hz energy between 1 and 5 m
    #[arg(long)]
    breathing: bool,
    /// print every Nth window (the summary always covers all of them)
    #[arg(long, default_value_t = 1)]
    print_every: usize,
}

#[derive(Serialize, Clone)]
struct Window {
    t_ms: f64,
    label: String,
    label_id: i64,
    status: String,
    range_m: f64,
    velocity_mps: f64,
    peak_db: f64,
}

struct Label {
    start: f64,
    end: f64,
    name: String,
    id: i64,
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos()) as f32).collect()
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn load_labels(path: &PathBuf) -> Result<Vec<Label>> {
    let mut r = csv::Reader::from_path(path).with_context(|| format!("cannot open {path:?}"))?;
    let h = r.headers()?.clone();
    let col = |n: &str| h.iter().position(|x| x == n).with_context(|| format!("labels: missing column {n}"));
    let (ci, cl, cs, ce) = (col("Label ID")?, col("Label")?, col("Start Time")?, col("End Time")?);
    let mut out = vec![];
    for rec in r.records() {
        let rec = rec?;
        out.push(Label { id: rec[ci].parse()?, name: rec[cl].to_string(), start: rec[cs].parse()?, end: rec[ce].parse()? });
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a = Args::parse();
    if a.window < 16 || a.step == 0 || a.pad == 0 {
        bail!("window must be >= 16, step and pad >= 1");
    }
    let t0 = std::time::Instant::now();
    let mut rdr = csv::Reader::from_path(&a.input).with_context(|| format!("cannot open {:?}", a.input))?;
    let head = rdr.headers()?.clone();
    let find = |n: &str| head.iter().position(|x| x == n);
    let it = find("unix_timestamp").context("missing unix_timestamp column")?;
    let nsc = (0..).take_while(|i| find(&format!("csi1-{i}-real")).is_some()).count();
    if nsc == 0 {
        bail!("no csi1-<i>-real columns: is this the dataset's csi.csv?");
    }
    let mut idx = Vec::with_capacity(nsc);
    for i in 0..nsc {
        let g = |n: String| find(&n).with_context(|| format!("missing column {n}"));
        idx.push([g(format!("csi1-{i}-real"))?, g(format!("csi1-{i}-imag"))?,
                  g(format!("csi2-{i}-real"))?, g(format!("csi2-{i}-imag"))?]);
    }
    let nfft = nsc * a.pad;
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(nfft);
    let win_k = hann(nsc);
    let mut ts: Vec<f64> = vec![];
    let mut prof: Vec<Vec<Complex32>> = vec![];
    let (mut bad, mut bw_mhz, mut fc) = (0usize, 0.0f64, 0.0f64);
    let mut keep = 0usize;
    let mut buf = vec![Complex32::new(0.0, 0.0); nfft];
    for rec in rdr.records() {
        let rec = rec?;
        if ts.is_empty() {
            bw_mhz = rec[find("bandwidth_MHz").context("missing bandwidth_MHz")?].parse()?;
            fc = rec[find("frequency_carrier_MHz").context("missing frequency_carrier_MHz")?].parse()?;
            let dr = C / (2.0 * bw_mhz * 1e6) / a.pad as f64;
            keep = (a.max_range / dr) as usize + 1;
        }
        let t: f64 = rec[it].parse::<f64>()? * 1000.0;
        buf.iter_mut().for_each(|x| *x = Complex32::new(0.0, 0.0));
        let mut ok = t.is_finite();
        for (k, c) in idx.iter().enumerate() {
            let v: Vec<f32> = c.iter().map(|&j| rec[j].parse::<f32>().unwrap_or(f32::NAN)).collect();
            if v.iter().any(|x| !x.is_finite()) {
                ok = false;
                break;
            }
            buf[k] = Complex32::new((v[0] + v[2]) / 2.0, (v[1] + v[3]) / 2.0) * win_k[k];
        }
        // equal timestamps are kept: ~6% of frames share a millisecond with the previous one, yet they are distinct
        // measurements (host-side timestamps arrive in bursts). Only a timestamp that goes backwards is rejected.
        if !ok || ts.last().is_some_and(|&p| t < p) {
            bad += 1;
            continue;
        }
        ifft.process(&mut buf);
        prof.push(buf[..keep].to_vec());
        ts.push(t);
    }
    let n = ts.len();
    if n < a.window {
        bail!("only {n} valid frames, window is {}", a.window);
    }
    let fr = (n - 1) as f64 / ((ts[n - 1] - ts[0]) / 1000.0);
    let lam = C / (fc * 1e6);
    let dr = C / (2.0 * bw_mhz * 1e6) / a.pad as f64;
    let labels = match &a.labels { Some(p) => Some(load_labels(p)?), None => None };
    println!("JK WI-FI SENSE V2: RANGE-DOPPLER (RustFFT)");
    println!("input {:?}: {n} frames, {nsc} subcarriers, {bad} rejected, {:.1} frames/s, fc {fc} MHz, {bw_mhz} MHz",
             a.input.file_name().unwrap_or_default(), fr);
    println!("range bin {:.3} m (0-{} m), window {} frames ({:.2} s), velocity bin {:.3} m/s, presence >= {} dB",
             dr, a.max_range, a.window, a.window as f64 / fr, fr / a.window as f64 * lam / 2.0, a.presence_db);
    println!("----------------------------------------------------------------------------------------------");

    if a.breathing {
        return breathing(&prof, &ts, fr, dr, &mut planner);
    }
    let fft = planner.plan_fft_forward(a.window);
    let win_t = hann(a.window);
    let vel: Vec<f64> = (0..a.window).map(|k| {
        let f = if k < a.window / 2 { k as f64 } else { k as f64 - a.window as f64 } * fr / a.window as f64;
        -f * lam / 2.0
    }).collect();
    let dop_ok: Vec<usize> = (0..a.window).filter(|&k| vel[k].abs() >= a.min_speed).collect();
    let r0 = (a.min_range / dr).ceil() as usize;
    let mut out: Vec<Window> = vec![];
    let mut col = vec![Complex32::new(0.0, 0.0); a.window];
    let mut map_rows: Vec<String> = vec![];
    let mut s = 0;
    while s + a.window <= n {
        let (mut best, mut br, mut bv) = (0.0f32, 0.0, 0.0);
        let mut map_row: Vec<f32> = vec![];
        for r in r0..prof[0].len() {
            let mean = (0..a.window).map(|t| prof[s + t][r]).sum::<Complex32>() / a.window as f32;
            for t in 0..a.window {
                col[t] = (prof[s + t][r] - mean) * win_t[t];
            }
            fft.process(&mut col);
            let mut p: Vec<f32> = dop_ok.iter().map(|&k| col[k].norm_sqr()).collect();
            let peak_i = (0..p.len()).max_by(|&x, &y| p[x].partial_cmp(&p[y]).unwrap()).unwrap();
            let peak = p[peak_i];
            let med = median(&mut p).max(1e-30);
            map_row.push(10.0 * (peak / med).log10());
            if peak / med > best {
                best = peak / med;
                br = r as f64 * dr;
                bv = vel[dop_ok[peak_i]];
            }
        }
        let tc = ts[s + a.window / 2];
        map_rows.push(format!("{:.3},{}", (tc - ts[0]) / 1000.0,
                              map_row.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(",")));
        let db = 10.0 * (best as f64).log10();
        let status = if db < a.presence_db {
            "NO MOVING REFLECTOR".to_string()
        } else if bv.abs() >= a.walk_speed {
            format!("WALKING {}", if bv > 0.0 { "AWAY" } else { "TOWARD" })
        } else {
            "SMALL MOTION".to_string()
        };
        let (label, label_id) = match &labels {
            Some(ls) => ls.iter().find(|l| l.start <= tc && tc < l.end).map(|l| (l.name.clone(), l.id))
                .unwrap_or(("(none)".into(), -1)),
            None => (String::new(), -1),
        };
        if out.len() % a.print_every == 0 {
            println!("t={:>6.2} s | {:<20} | range {:>4.2} m | v {:>+5.2} m/s | peak {:>5.1} dB{}",
                     (tc - ts[0]) / 1000.0, status, br, bv, db,
                     if label.is_empty() { String::new() } else { format!(" | truth: {label}") });
        }
        out.push(Window { t_ms: tc, label, label_id, status, range_m: br, velocity_mps: bv, peak_db: db });
        s += a.step;
    }
    println!("----------------------------------------------------------------------------------------------");
    let mut counts: Vec<(String, usize)> = vec![];
    for w in &out {
        match counts.iter_mut().find(|c| c.0 == w.status) {
            Some(c) => c.1 += 1,
            None => counts.push((w.status.clone(), 1)),
        }
    }
    println!("windows: {}  ({})", out.len(),
             counts.iter().map(|(s, c)| format!("{s}: {c}")).collect::<Vec<_>>().join(", "));
    let mut summary = serde_json::json!({});
    if let Some(ls) = &labels {
        // walking direction: zones before the "out" segment are walking away, zones after it are walking back
        let out_id = ls.iter().find(|l| l.name == "out").map(|l| l.id).unwrap_or(i64::MAX);
        let zone = |w: &Window| w.label.parse::<f64>().ok();
        let zw: Vec<&Window> = out.iter().filter(|w| zone(w).is_some()).collect();
        let err: Vec<f64> = zw.iter().map(|w| (w.range_m - (zone(w).unwrap() - 0.5)).abs()).collect();
        let mae = err.iter().sum::<f64>() / err.len().max(1) as f64;
        let within = err.iter().filter(|e| **e <= 1.0).count();
        let away: Vec<&&Window> = zw.iter().filter(|w| w.label_id < out_id).collect();
        let back: Vec<&&Window> = zw.iter().filter(|w| w.label_id > out_id).collect();
        let away_ok = away.iter().filter(|w| w.velocity_mps > 0.0).count();
        let back_ok = back.iter().filter(|w| w.velocity_mps < 0.0).count();
        println!("walking zones: {} windows | range error {:.2} m mean | within 1 m of the zone centre: {}/{} ({:.0}%)",
                 zw.len(), mae, within, zw.len(), 100.0 * within as f64 / zw.len().max(1) as f64);
        println!("direction: walking away {}/{} with v > 0 | walking back {}/{} with v < 0",
                 away_ok, away.len(), back_ok, back.len());
        let mut groups: Vec<(String, Vec<f64>)> = vec![];
        for w in &out {
            let g = if zone(w).is_some() { "zones 1-8".to_string() } else { w.label.clone() };
            match groups.iter_mut().find(|x| x.0 == g) {
                Some(x) => x.1.push(w.peak_db),
                None => groups.push((g, vec![w.peak_db])),
            }
        }
        let mut gj = serde_json::Map::new();
        for (g, mut v) in groups {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
            let det = v.iter().filter(|x| **x >= a.presence_db).count();
            println!("  {:<11} n={:>3} | peak dB median {:>5.1} (p10 {:>5.1}, p90 {:>5.1}) | >= {} dB: {}/{}",
                     g, v.len(), q(0.5), q(0.1), q(0.9), a.presence_db, det, v.len());
            gj.insert(g, serde_json::json!({"n": v.len(), "median": q(0.5), "p10": q(0.1), "p90": q(0.9),
                                              "detected": det, "all_db": v}));
        }
        summary = serde_json::json!({"zone_windows": zw.len(), "range_mae_m": mae, "within_1m": within,
            "away": away.len(), "away_ok": away_ok, "back": back.len(), "back_ok": back_ok, "groups": gj});
    }
    println!("analysed in {:.2} s", t0.elapsed().as_secs_f64());
    if let Some(p) = &a.map {
        let head: Vec<String> = (r0..prof[0].len()).map(|r| format!("r{:.3}", r as f64 * dr)).collect();
        std::fs::write(p, format!("t_s,{}\n{}\n", head.join(","), map_rows.join("\n")))?;
    }
    if let Some(p) = &a.json {
        let j = serde_json::json!({"input": a.input.file_name().map(|x| x.to_string_lossy().to_string()),
            "frames": n, "rejected": bad, "frame_rate": fr, "range_bin_m": dr, "window": a.window, "step": a.step,
            "presence_db": a.presence_db, "summary": summary, "windows": out});
        std::fs::write(p, serde_json::to_string(&j)?)?;
    }
    Ok(())
}

/// The breathing experiment: is there a clear 0.1-0.6 Hz (6-36 breaths/min) line in some range bin between 1 and 5 m?
/// Reports, per 30 s window (15 s step): the bin with the most 0.1-0.6 Hz energy, the peak frequency, and how far
/// that peak stands above the median of the 0.6-3 Hz band in the same bin. There is no breathing-rate ground truth.
fn breathing(prof: &[Vec<Complex32>], ts: &[f64], fr: f64, dr: f64, planner: &mut FftPlanner<f32>) -> Result<()> {
    let w = (30.0 * fr) as usize;
    let fft = planner.plan_fft_forward(w);
    let win = hann(w);
    let bins: Vec<usize> = (0..prof[0].len()).filter(|&r| (1.0..=5.0).contains(&(r as f64 * dr))).collect();
    println!("BREATHING EXPERIMENT: 30 s windows, 15 s step, range 1-5 m, band 0.1-0.6 Hz vs 0.6-3 Hz");
    println!("frequency resolution {:.3} Hz = {:.1} breaths/min", fr / w as f64, fr / w as f64 * 60.0);
    let mut s = 0;
    while s + w <= prof.len() {
        let (mut best_e, mut best) = (0.0f32, (0.0, 0.0, 0.0));
        for &r in &bins {
            let mean = (0..w).map(|t| prof[s + t][r]).sum::<Complex32>() / w as f32;
            let mut x: Vec<Complex32> = (0..w).map(|t| (prof[s + t][r] - mean) * win[t]).collect();
            fft.process(&mut x);
            // fold + and - frequencies: breathing moves the chest both ways
            let pw: Vec<(f64, f32)> = (1..w / 2).map(|k| (k as f64 * fr / w as f64,
                                                         x[k].norm_sqr() + x[w - k].norm_sqr())).collect();
            let band: Vec<&(f64, f32)> = pw.iter().filter(|(f, _)| (0.1..=0.6).contains(f)).collect();
            let e: f32 = band.iter().map(|(_, p)| p).sum();
            if e > best_e {
                best_e = e;
                let pk = band.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap();
                let mut other: Vec<f32> = pw.iter().filter(|(f, _)| *f > 0.6 && *f <= 3.0).map(|(_, p)| *p).collect();
                best = (r as f64 * dr, pk.0, (pk.1 / median(&mut other).max(1e-30)) as f64);
            }
        }
        println!("t={:>5.1}-{:>5.1} s | strongest at {:.2} m | peak {:.3} Hz = {:>4.1}/min | peak / median(0.6-3 Hz) {:>5.0}x",
                 (ts[s] - ts[0]) / 1000.0, (ts[s + w - 1] - ts[0]) / 1000.0, best.0, best.1, best.1 * 60.0, best.2);
        s += w / 2;
    }
    Ok(())
}
