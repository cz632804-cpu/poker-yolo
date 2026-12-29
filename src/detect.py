"""Detect playing cards in a photo and optionally evaluate a five-card hand."""
import argparse
import json
from pathlib import Path
from datetime import datetime
from tempfile import mkdtemp
from src.postprocess import hand_for, postprocess

ROOT = Path(__file__).resolve().parents[1]


def new_run(parent: Path):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=parent))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_image(path, result, processed=None):
    import cv2
    if processed is None:
        image = result.plot()
    else:
        image = result.orig_img.copy()
        for box in processed["predictions"]:
            x, y, right, bottom = map(round, box["bbox_xyxy"])
            cv2.rectangle(image, (x, y), (right, bottom), (30, 180, 30), 2)
            label = f"{box['card']} {box['confidence']:.2f}"
            origin = (x, max(14, y - 5))
            for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
                cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            color, thickness, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    path.write_bytes(encoded.tobytes())


def load_model(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained card model missing: {model_path}")
    from ultralytics import YOLO
    return YOLO(str(model_path))


def infer(model_path: Path, image_path: Path, conf: float = 0.4, *, model=None):
    if not image_path.is_file():
        raise FileNotFoundError(f"Image missing: {image_path}")
    if model is None:
        model = load_model(model_path)
    return predict_frame(model, str(image_path), model_path, conf, name=image_path.name)


def predict_frame(model, source, model_path, conf, *, name="frame", review_bottom=False, **options):
    params = dict(conf=conf, verbose=False, **options)
    result = model.predict(source=source, **params)[0]
    predictions = extract_boxes(result)

    def predict_crop(crop, x, y):
        review = model.predict(source=crop, **params)[0]
        return extract_boxes(review, x, y)

    processed = postprocess(result.orig_img, predictions, predict_crop, review_bottom=review_bottom)
    return {"image": name, "model": str(model_path.resolve()),
            "parameters": params,
            "predictions": predictions, "hand": hand_for(predictions),
            "postprocessed": processed}, result


def extract_boxes(result, x=0, y=0):
    predictions = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        predictions.append({"card": result.names[cls_id], "class_id": cls_id,
                            "confidence": float(box.conf.item()),
                            "bbox_xyxy": [v + offset for v, offset in zip(box.xyxy[0].tolist(), (x, y, x, y))]})
    return predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.4)
    args = p.parse_args()
    report, result = infer(args.model, args.image, args.conf)
    run = new_run(ROOT / "results" / "detect")
    target = run / (args.image.stem + "_detected.jpg")
    save_json(run / "predictions.json", report)
    save_image(target, result)
    save_image(run / "postprocessed.jpg", result, report["postprocessed"])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Annotated image:", target)


if __name__ == "__main__":
    main()
