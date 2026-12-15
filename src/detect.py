"""Detect playing cards in a photo and optionally evaluate a five-card hand."""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from src.poker_rules import evaluate_five

ROOT = Path(__file__).resolve().parents[1]


def infer(model_path: Path, image_path: Path, conf: float = 0.4) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained card model missing: {model_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Image missing: {image_path}")
    model = YOLO(str(model_path))
    result = model.predict(source=str(image_path), conf=conf, verbose=False)[0]
    predictions = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        predictions.append({"card": result.names[cls_id], "confidence": round(float(box.conf.item()), 4),
                            "bbox_xyxy": [round(x, 2) for x in box.xyxy[0].tolist()]})
    # Detection may include duplicate predictions or partial cards; never silently guess poker hands.
    cards = [p["card"] for p in predictions]
    hand = None
    if len(cards) == 5:
        try:
            hand = evaluate_five(cards)
        except ValueError:
            pass
    return {"image": image_path.name, "predictions": predictions, "hand": hand}, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.4)
    args = p.parse_args()
    report, result = infer(args.model, args.image, args.conf)
    target = ROOT / "results" / (args.image.stem + "_detected.jpg")
    target.parent.mkdir(parents=True, exist_ok=True)
    import cv2
    cv2.imwrite(str(target), result.plot())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Annotated image:", target)


if __name__ == "__main__":
    main()
