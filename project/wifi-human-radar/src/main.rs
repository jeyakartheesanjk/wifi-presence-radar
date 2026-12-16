use anyhow::{bail, Context, Result};
use clap::Parser;
use serde::Deserialize;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long, default_value_t = 100)]
    window: usize,
    #[arg(long, default_value_t = 25)]
    step: usize,
    #[arg(long, default_value_t = 0.08)]
    motion_threshold: f64,
    #[arg(long, default_value_t = 0.02)]
    low_change_threshold: f64,
}

#[derive(Debug, Deserialize)]
struct CsvFrame {
    timestamp_ms: u64,
    #[serde(flatten)]
    values: HashMap<String, f64>, // FIX 2 (mine): with flatten, the csv crate hands numbers over as numbers
}

#[derive(Debug)]
struct Frame {
    timestamp_ms: u64,
    amplitudes: Vec<f64>,
}

fn parse_frame(row: CsvFrame) -> Result<Frame> {
    let mut values: Vec<(usize, f64)> = row.values.iter()
        .filter_map(|(key, value)| {
            let index = key.strip_prefix("amp_")?.parse::<usize>().ok()?;
            let number = *value; // FIX 2 (mine)
            Some((index, number))
        })
        .collect();

    values.sort_by_key(|item| item.0);

    if values.is_empty() {
        bail!("No amp_N columns found; run the normalizer first");
    }

    if values.iter().any(|(_, value)| !value.is_finite()) {
        bail!("Non-finite amplitude found in CSV");
    }

    Ok(Frame {
        timestamp_ms: row.timestamp_ms,
        amplitudes: values.into_iter().map(|(_, value)| value).collect(),
    })
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() { return 0.0; }
    values.iter().sum::<f64>() / values.len() as f64
}

fn stddev(values: &[f64]) -> f64 {
    if values.len() < 2 { return 0.0; }
    let avg = mean(values);
    let variance = values.iter()
        .map(|value| (value - avg).powi(2))
        .sum::<f64>() / values.len() as f64;
    variance.sqrt()
}

struct Features {
    mean_amplitude: f64,
    mean_stddev: f64,
    mean_abs_difference: f64,
    motion_score: f64,
}

fn extract_features(frames: &VecDeque<Frame>) -> Result<Features> {
    if frames.len() < 2 {
        bail!("At least two frames are required");
    }

    let count = frames.front().unwrap().amplitudes.len();
    if frames.iter().any(|f| f.amplitudes.len() != count) {
        bail!("Inconsistent subcarrier count");
    }

    let mut means = Vec::new();
    let mut deviations = Vec::new();
    let mut differences = Vec::new();

    for subcarrier in 0..count {
        let series: Vec<f64> = frames.iter()
            .map(|f| f.amplitudes[subcarrier])
            .collect();

        means.push(mean(&series));
        deviations.push(stddev(&series));

        let adjacent: Vec<f64> = series.windows(2)
            .map(|pair| (pair[1] - pair[0]).abs())
            .collect();

        differences.push(mean(&adjacent));
    }

    let mean_amplitude = mean(&means);
    let mean_stddev = mean(&deviations);
    let mean_abs_difference = mean(&differences);

    let motion_score = if mean_amplitude > 1e-9 {
        mean_abs_difference / mean_amplitude
    } else {
        0.0
    };

    Ok(Features {
        mean_amplitude,
        mean_stddev,
        mean_abs_difference,
        motion_score,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.window < 2 || args.step == 0 {
        bail!("window must be >= 2 and step must be >= 1");
    }

    let mut reader = csv::Reader::from_path(&args.input)
        .with_context(|| format!("Cannot open {:?}", args.input))?;

    let mut buffer: VecDeque<Frame> = VecDeque::new();
    let mut frame_count = 0usize;
    let mut windows = 0usize;

    println!("JK WI-FI SENSE — OFFLINE CSI ANALYZER");
    println!("Input: {:?}", args.input);
    println!("Window: {} | Step: {}", args.window, args.step);
    println!("------------------------------------------------------");

    for row in reader.deserialize::<CsvFrame>() {
        let frame = parse_frame(row.context("Invalid CSV row")?)?;
        buffer.push_back(frame);
        frame_count += 1;

        if buffer.len() > args.window {
            buffer.pop_front();
        }

        if buffer.len() == args.window
            && (frame_count - args.window) % args.step == 0
        {
            let f = extract_features(&buffer)?;
            let timestamp = buffer.back().unwrap().timestamp_ms;

            let status = if f.motion_score >= args.motion_threshold {
                "MOVEMENT"
            } else if f.motion_score >= args.low_change_threshold {
                "LOW-LEVEL CHANGE"
            } else {
                "EMPTY-LIKE / STABLE"
            };

            println!(
                "t={:>10} ms | {:<20} | score={:.5} | std={:.5} | diff={:.5} | mean={:.5}",
                timestamp, status, f.motion_score,
                f.mean_stddev, f.mean_abs_difference, f.mean_amplitude
            );
            windows += 1;
        }
    }

    println!("------------------------------------------------------");
    println!("Frames read: {}", frame_count);
    println!("Windows analyzed: {}", windows);
    println!("Thresholds are starting values; calibrate per recording.");

    Ok(())
}
