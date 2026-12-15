"""Inspect Roboflow Ultralytics YOLO export before training."""
import argparse
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=ROOT / "data/training/data.yaml")
    args = p.parse_args()
    if not args.data.is_file():
        p.error("Missing data.yaml; download the YOLO export and extract it under data/training")
    with args.data.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    print("Classes:", len(names), names)
    if len(names) != 52:
        print("WARNING: Expected 52 playing-card classes; check your dataset")
    root = Path(cfg.get("path") or args.data.parent)
    if not root.is_absolute():
        root = (args.data.parent / root).resolve()
    for split in ("train", "val", "test"):
        raw = cfg.get(split)
        if raw is None:
            continue
        paths = raw if isinstance(raw, list) else [raw]
        for item in paths:
            directory = Path(item)
            if not directory.is_absolute():
                directory = root / directory
            print(f"{split}: {directory} ({'exists' if directory.exists() else 'MISSING'})")
    print("Check for overlap between training/validation/production by photo session, not only filenames.")


if __name__ == "__main__":
    main()
