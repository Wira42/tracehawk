#!/usr/bin/env python3
"""Detection accuracy of pcb_cli on the DeepPCB test split (500 pairs).

Example:
  python3 bench/eval_accuracy.py --data DeepPCB/PCBData
Writes results/accuracy.csv (one row per image) and prints precision, recall and F1.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accuracy import KNOWN, Counts, evaluate, percent, read_annotations  # noqa: E402


def pairs(data, split):
    for row in (data / split).read_text().splitlines():
        if row.strip():
            image, annotation = row.split()
            stem = data / image
            yield (stem.with_name(stem.stem + "_test.jpg"), stem.with_name(stem.stem + "_temp.jpg"),
                   data / annotation)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("DeepPCB/PCBData"))
    parser.add_argument("--split", default="test.txt")
    parser.add_argument("--cli", type=Path, default=Path("build/pcb_cli"))
    parser.add_argument("--weights", type=Path, default=Path("weights.bin"))
    parser.add_argument("--backend", default="openmp-shared", help="detections are identical for every backend")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, help="evaluate only the first N pairs")
    parser.add_argument("--out", type=Path, default=Path("results/accuracy.csv"))
    args = parser.parse_args()

    total = Counts()
    rows = []
    items = list(pairs(args.data, args.split))[: args.limit]
    for n, (test, ref, annotation) in enumerate(items, 1):
        command = [str(args.cli), "detect", "--weights", str(args.weights), "--test", str(test),
                   "--ref", str(ref), "--stride", str(args.stride), "--threshold", str(args.threshold),
                   "--backend", args.backend]
        if "openmp" in args.backend:
            command += ["--threads", str(args.threads)]
        out = json.loads(subprocess.check_output(command))
        detections = [(d["x"], d["y"], d["w"], d["h"], d["class_id"], d["score"]) for d in out["detections"]]
        boxes = read_annotations(annotation)
        counts, _, _ = evaluate(detections, boxes)
        total.add(counts)
        rows.append({"pair": test.stem.removesuffix("_test"), "defects_open_short": sum(b[4] in KNOWN for b in boxes),
                     "defects_other": sum(b[4] not in KNOWN for b in boxes), "detections": len(detections),
                     "tp": counts.tp, "fp": counts.fp, "fn": counts.fn, "ignored": counts.ignored})
        if n % 50 == 0 or n == len(items):
            p, r, f = total.rates()
            print(f"{n:4d}/{len(items)}  precision {percent(p)}  recall {percent(r)}  F1 {percent(f)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nPairs: {len(items)}   open/short defects: {total.tp + total.fn}   "
          f"TP {total.tp}  FP {total.fp}  FN {total.fn}  (detections on other defect types, not counted: {total.ignored})")
    for name, class_id in (("all", None), *((v, k) for k, v in KNOWN.items())):
        p, r, f = total.rates(class_id)
        print(f"{name:6s} precision {percent(p):>7s}  recall {percent(r):>7s}  F1 {percent(f):>7s}")
    summary = {"pairs": len(items), "split": args.split, "stride": args.stride, "threshold": args.threshold,
               "weights": str(args.weights), "tp": total.tp, "fp": total.fp, "fn": total.fn, "ignored": total.ignored}
    for name, class_id in (("all", None), *((v, k) for k, v in KNOWN.items())):
        summary[name] = dict(zip(("precision", "recall", "f1"), total.rates(class_id)))
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
