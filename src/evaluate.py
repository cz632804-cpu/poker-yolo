"""Batch evaluation of complete visible-card lists, without box-level matching."""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from src.detect import ROOT, infer, load_model, new_run, save_image, save_json
from src.poker_rules import evaluate_five, normalize_card

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_labels(path):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames not in (["filename", "cards"], ["filename", "cards", "complete"]):
            raise ValueError("Expected filename,cards or filename,cards,complete")
        for row in reader:
            name = row["filename"].strip()
            if not name:
                raise ValueError(f"Missing filename at line {reader.line_num}")
            key = name.casefold()
            raw = row["cards"] or ""
            complete = (row.get("complete", "true") or "").strip().lower()
            try:
                if key in labels:
                    raise ValueError("duplicate filename")
                if None in row or not raw.strip() or complete not in ("true", "false"):
                    raise ValueError("invalid or empty annotation")
                cards = [normalize_card(c) for c in raw.split()]
                if len(set(cards)) != len(cards):
                    raise ValueError("duplicate ground-truth card")
                labels[key] = (cards if complete == "true" else None, raw, "")
            except ValueError as exc:
                labels[key] = (None, raw, str(exc))
    return labels


def compare(report, label=None):
    truth, raw, issue = label or (None, "", "")
    pred, flags = [], []
    for box in report["predictions"]:
        try:
            pred.append(normalize_card(box["card"]))
        except ValueError:
            pred.append(box["card"])
            if "unknown_class" not in flags:
                flags.append("unknown_class")
    if len(pred) != len(set(pred)):
        flags.append("suspected_duplicate")
    if not pred:
        flags.append("empty_prediction")
    row = dict(filename=report["image"], ground_truth=raw, predicted=" ".join(pred),
               exact_card_set=None, true_hand="", predicted_hand=report["hand"] or "",
               hand_correct=None, status="unverified", detected_count=len(pred),
               expected_count=None, missing=None, extra=None, detail=issue)
    if issue:
        flags.append("invalid_annotation")
        row["status"] = "invalid_annotation"
    elif truth is not None:
        # Keep repeated predictions in the surplus count, even when sets agree.
        missing = Counter(truth) - Counter(pred)
        extra = Counter(pred) - Counter(truth)
        exact = not missing and not extra
        row.update(expected_count=len(truth), exact_card_set=int(exact),
                   missing=" ".join(missing.elements()), extra=" ".join(extra.elements()),
                   status="correct" if exact else "incorrect")
        if len(pred) != len(truth):
            flags.append("count_mismatch")
        if set(pred) != set(truth):
            flags.append("class_set_mismatch")
        if len(truth) == 5:
            hand = evaluate_five(truth)
            row.update(true_hand=hand, hand_correct=int(hand == report["hand"]))
            if not report["hand"]:
                flags.append("hand_unavailable")
            elif hand != report["hand"]:
                flags.append("hand_mismatch")
    row["flags"] = "|".join(flags)
    return row


def metrics(rows):
    verified = [r for r in rows if r["exact_card_set"] is not None]
    hands = [r for r in verified if r["hand_correct"] is not None]
    def score(items, field):
        hits = sum(r[field] for r in items)
        return dict(correct=hits, total=len(items), accuracy=hits / len(items) if items else None)

    return dict(images=len(rows), statuses=dict(Counter(r["status"] for r in rows)),
                exact_card_set=score(verified, "exact_card_set"),
                five_card_hand=score(hands, "hand_correct"),
                missing_card_labels=sum(len(r["missing"].split()) for r in verified) if verified else None,
                extra_card_labels=sum(len(r["extra"].split()) for r in verified) if verified else None,
                box_metrics=None)


def run(model_path, images, csv_path, conf, output):
    paths = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError(f"No images in {images}")
    labels = read_labels(csv_path) if csv_path else {}
    unused = sorted(labels.keys() - {p.name.casefold() for p in paths})
    model = load_model(model_path)
    folder = new_run(output)
    for sub in ("images", "raw_images", "predictions", "errors"):
        (folder / sub).mkdir()
    rows, raw_rows = [], []
    for path in paths:
        label = labels.get(path.name.casefold())
        try:
            report, result = infer(model_path, path, conf, model=model)
        except Exception as exc:
            # A failed inference is not an empty detection.
            row = compare(dict(image=path.name, predictions=[], hand=None), label)
            row.update(status="inference_error", flags="inference_error", detected_count=None,
                       exact_card_set=None, hand_correct=None, missing=None, extra=None,
                       detail=f"{row['detail']} {exc}".strip())
            raw_rows.append(row)
            shutil.copyfile(path, folder / "errors" / path.name)
        else:
            save_json(folder / "predictions" / (path.name + ".json"), report)
            target = folder / "images" / (path.name + ".jpg")
            save_image(folder / "raw_images" / target.name, result)
            raw_rows.append(compare(report, label))
            processed = report["postprocessed"]
            save_image(target, result, processed)
            row = compare(dict(image=path.name, **processed), label)
            if row["flags"]:
                shutil.copyfile(target, folder / "errors" / target.name)
        rows.append(row)
    for name, records in (("summary.csv", rows), ("errors.csv", rows), ("raw_summary.csv", raw_rows)):
        with (folder / name).open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(r for r in records if name != "errors.csv" or r["flags"])
    stats = metrics(rows)
    stats["raw"] = metrics(raw_rows)
    stats["summary_stage"] = "postprocessed"
    stats.update(model=str(model_path.resolve()), conf=conf, images_dir=str(images.resolve()),
                 csv=str(csv_path.resolve()) if csv_path else None, unused_annotations=unused)
    save_json(folder / "metrics.json", stats)
    print("Report:", folder)
    print(stats)
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "runs/cards/weights/best.pt")
    parser.add_argument("--split", choices=["public", "production"], default="production")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--conf", type=float, default=0.4)
    args = parser.parse_args()
    base = ROOT / "data" / args.split
    images = args.images or base / "images"
    default_csv = images.parent / "ground_truth.csv"
    labels = args.csv or (default_csv if default_csv.is_file() else None)
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    try:
        run(args.model, images, labels, args.conf, ROOT / "results" / args.split)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
