
"""Detect playing cards and save a separate report for every inference run."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
from ultralytics import YOLO

from src.poker_rules import evaluate_five


ROOT = Path(__file__).resolve().parents[1]


def infer(model_path: Path, image_path: Path, conf: float = 0.4) -> tuple:
    """Detect card labels and optionally evaluate a five-card poker hand."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained card model missing: {model_path}")

    if not image_path.is_file():
        raise FileNotFoundError(f"Image missing: {image_path}")

    if not 0 <= conf <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")

    model = YOLO(str(model_path))
    result = model.predict(
        source=str(image_path),
        conf=conf,
        verbose=False,
    )[0]

    predictions = []

    for box in result.boxes:
        cls_id = int(box.cls.item())

        predictions.append(
            {
                "card": result.names[cls_id],
                "confidence": round(float(box.conf.item()), 4),
                "bbox_xyxy": [
                    round(x, 2) for x in box.xyxy[0].tolist()
                ],
            }
        )

    # Do not guess a poker hand if the number of detected cards is not five.
    # Note: duplicate corner detections still require future post-processing.
    cards = [p["card"] for p in predictions]
    hand = None

    if len(cards) == 5:
        try:
            hand = evaluate_five(cards)
        except ValueError:
            pass

    report = {
        "image": image_path.name,
        "model": str(model_path),
        "confidence_threshold": conf,
        "predictions": predictions,
        "hand": hand,
    }

    return report, result


def save_results(report: dict, result, image_path: Path, conf: float) -> Path:
    """Create a unique folder to preserve every experiment."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conf_label = f"conf{int(round(conf * 100)):03d}"

    # UUID prevents overwriting even when two runs start in the same second.
    run_id = f"{timestamp}_{conf_label}_{uuid4().hex[:8]}"

    output_dir = ROOT / "results" / image_path.stem / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    annotated_path = output_dir / "detected.jpg"
    report_path = output_dir / "predictions.json"

    # Preserve the annotated detection image.
    if not cv2.imwrite(str(annotated_path), result.plot()):
        raise RuntimeError(f"Could not save annotated image: {annotated_path}")

    # Preserve the structured output for later quantitative analysis.
    report["run_id"] = run_id
    report["timestamp"] = datetime.now().isoformat(timespec="seconds")
    report["annotated_image"] = str(annotated_path)

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return output_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.4)

    args = parser.parse_args()

    report, result = infer(args.model, args.image, args.conf)

    output_dir = save_results(
        report=report,
        result=result,
        image_path=args.image,
        conf=args.conf,
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
