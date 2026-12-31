"""Capture a new holdout session without running inference or showing predictions."""
import argparse
import csv

import cv2

from src.detect import ROOT, new_run


def capture(camera):
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open camera {camera}")
        folder = new_run(ROOT / "data/holdout")
        images = folder / "images"
        images.mkdir()
        print("Session:", folder)
        window = "Holdout - S save / Q quit"
        with (folder / "ground_truth.csv").open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["filename", "cards"])
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise OSError("Camera read failed")
                cv2.imshow(window, frame)
                key = chr(cv2.waitKey(20) & 255).lower()
                if key == "q" or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == "s":
                    ok, data = cv2.imencode(".png", frame)
                    if not ok:
                        raise OSError("Encoding failed")
                    name = f"photo_{count+1:03}.png"
                    with (images / name).open("xb") as target:
                        target.write(data.tobytes())
                    writer.writerow([name, ""])
                    file.flush()
                    count += 1
                    print("Saved", name)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    try:
        capture(args.camera)
    except (OSError, cv2.error) as error:
        parser.exit(1, str(error) + "\n")
