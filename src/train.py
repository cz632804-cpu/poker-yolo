"""Train a YOLO11n detector on a downloaded, labeled card dataset."""
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data/training/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    if not args.data.is_file():
        p.error(f"Dataset config missing: {args.data}. Download and inspect the Roboflow export first.")
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}")
    model = YOLO(str(ROOT / "yolo11n.pt") if (ROOT / "yolo11n.pt").exists() else "yolo11n.pt")
    model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=device, project=str(ROOT / "runs"), name="cards", exist_ok=False,
                seed=42, plots=True)
    print("Find the best.pt model and metrics in the printed runs/... directory.")


if __name__ == "__main__":
    main()
