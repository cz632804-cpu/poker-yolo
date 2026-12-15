"""Evaluate on independent production photos with manually verified ground-truth labels.

CSV schema: filename,cards
Example: photo001.jpg,AS KH QD JC 10S
Each row must contain the *visible* cards separated by spaces. The script compares
full-card sets (requires no duplicates) and five-card poker hand names. This is a
small transparent production metric, not a substitute for box-level mAP/IoU.
"""
import argparse
import csv
from pathlib import Path
from src.detect import infer
from src.poker_rules import evaluate_five, normalize_card

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--csv", type=Path, default=ROOT / "data/production/ground_truth.csv")
    p.add_argument("--images", type=Path, default=ROOT / "data/production/images")
    p.add_argument("--conf", type=float, default=0.4)
    args = p.parse_args()
    if not args.csv.is_file():
        p.error(f"Missing independent ground truth: {args.csv}")
    with args.csv.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        p.error("Ground-truth CSV has no rows")
    out = []
    for row in rows:
        filename = row["filename"]
        truth = [normalize_card(c) for c in row["cards"].split()]
        if len(set(truth)) != len(truth):
            p.error(f"Duplicate ground-truth cards in {filename}")
        report, _ = infer(args.model, args.images / filename, args.conf)
        raw_preds = [p["card"] for p in report["predictions"]]
        try:
            pred = [normalize_card(c) for c in raw_preds]
        except ValueError:
            pred = []
        exact = len(pred) == len(set(pred)) == len(truth) and set(pred) == set(truth)
        gt_hand = evaluate_five(truth) if len(truth) == 5 else ""
        hand_ok = bool(gt_hand and report["hand"] == gt_hand)
        out.append({"filename": filename, "ground_truth": " ".join(truth),
                    "predicted": " ".join(pred), "exact_card_set": int(exact),
                    "true_hand": gt_hand, "predicted_hand": report["hand"] or "", "hand_correct": int(hand_ok)})
    target = ROOT / "results" / "production_evaluation.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)
    total = len(out)
    hand_rows = [r for r in out if r["true_hand"]]
    print(f"Exact card-set accuracy: {sum(r['exact_card_set'] for r in out)}/{total} ({sum(r['exact_card_set'] for r in out)/total:.1%})")
    if hand_rows:
        print(f"Five-card poker-hand accuracy: {sum(r['hand_correct'] for r in hand_rows)}/{len(hand_rows)} ({sum(r['hand_correct'] for r in hand_rows)/len(hand_rows):.1%})")
    print("Detailed report:", target)


if __name__ == "__main__":
    main()
