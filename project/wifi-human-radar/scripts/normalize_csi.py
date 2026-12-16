import argparse
import csv
import math
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/sample.csv")
    parser.add_argument("--subcarriers", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    if args.subcarriers < 1 or args.stride < 1:
        raise ValueError("subcarriers and stride must be positive")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(args.input, "r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []

        if "unix_timestamp" not in fields:  # FIX 1 (mine): event_timeStamp is a date string in the real file
            raise ValueError("Missing unix_timestamp column")

        indices = list(range(0, 512, args.stride))[:args.subcarriers]
        columns = ["timestamp_ms"] + [f"amp_{i}" for i in range(len(indices))]

        with open(output, "w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=columns)
            writer.writeheader()
            written = 0

            for row in reader:
                result = {"timestamp_ms": round(float(row["unix_timestamp"]) * 1000)}  # FIX 1 (mine)
                valid = True

                for out_index, source_index in enumerate(indices):
                    magnitudes = []
                    for stream in ("csi1", "csi2"):
                        real_key = f"{stream}-{source_index}-real"
                        imag_key = f"{stream}-{source_index}-imag"

                        if real_key not in fields or imag_key not in fields:
                            raise ValueError(
                                f"Missing CSI columns for subcarrier {source_index}"
                            )

                        real = float(row[real_key])
                        imag = float(row[imag_key])
                        magnitudes.append(math.hypot(real, imag))

                    value = sum(magnitudes) / len(magnitudes)
                    if not math.isfinite(value):
                        valid = False
                        break

                    result[f"amp_{out_index}"] = f"{value:.8f}"

                if valid:
                    writer.writerow(result)
                    written += 1

    print(f"Wrote {written} frames to {output}")

if __name__ == "__main__":
    main()
