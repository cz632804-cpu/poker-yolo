"""Run the webcam or replay a video with the same per-frame pipeline."""
import argparse
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2

from src.detect import ROOT, load_model, new_run, predict_frame, save_json
from src.diagnostics import Trace, quality
from src.tracking import Tracker

DEFAULT_MODEL = ROOT / "runs/detect/runs/cards_30epochs/weights/best.pt"
WINDOW = "Poker YOLO"


def snapshot(frame, annotated, report, root):
    folder = new_run(root)
    for name, image in (("frame.png", frame), ("annotated.png", annotated)):
        ok, data = cv2.imencode(".png", image)
        if not ok:
            raise OSError(f"Cannot encode {name}")
        (folder / name).write_bytes(data.tobytes())
    save_json(folder / "predictions.json", report)
    return folder


def labels(boxes):
    return " ".join(f"{b['card']}:{b['confidence']:.2f}" for b in boxes) or "-"


def display_report(report, paused, locked):
    mode = "PAUSED" if paused else "LOCKED" if locked else report["stable"]["state"]
    return dict(report, display_mode=mode, paused=paused, locked_snapshot=locked)


def stable_cards(state):
    ordered = sorted(state["entities"], key=lambda b: b["track_id"])
    return " ".join(b["card"] for b in ordered if b["stable"])


def render(frame, report):
    image = frame.copy()
    state = report["stable"]
    for b in state["entities"]:
        x, y, right, bottom = map(round, b["display_bbox"])
        color = (90, 225, 85) if b["stable"] else (20, 190, 255)
        cv2.rectangle(image, (x, y), (right, bottom), color, 2)
        text = b["card"] if b["stable"] else "?"
        label = f"#{b['track_id']} {text} {b['confidence']:.2f}"
        pos = (max(0, min(x, image.shape[1]-120)), max(16, y-5))
        for ink, width in [((0, 0, 0), 3), (color, 1)]:
            cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .5, ink, width, cv2.LINE_AA)
    cards = stable_cards(state)
    mode = report["display_mode"]
    locked = report["locked_snapshot"]
    if locked:
        saved = locked["stable"]
        names = stable_cards(saved)
        lines = [f"LOCKED - HISTORICAL SNAPSHOT #{locked['frame_number']}   {saved['hand'] or 'Unconfirmed'}   {names}",
                 f"{'PAUSED' if report['paused'] else 'Camera'} - current boxes only"]
    else:
        lines = [f"{mode}   {state['hand'] or 'Detecting...'}   {cards}"]
        if state["history"]:
            h = state["history"]
            lines.append(f"Last confirmed (history, {h['age_ms']} ms ago): {h['hand']}  " + " ".join(h["cards"]))
    if state.get("blurred"):
        lines.append("BLUR - votes paused")
    if report.get("debug"):
        lines.append(f"Sharpness {report['quality']['score']:.1f} / threshold {report['quality']['threshold']}")
        lines.extend(["Raw: " + labels(report["predictions"]),
                      "Post: " + labels(report["postprocessed"]["predictions"]),
                      "Stable: " + (cards or "-") + " / " + state["state"]])
    lines.extend([f"{report['fps']:.1f} FPS   {report['processing_ms']:.1f} ms    Frame {report['frame_number']}",
                  "Space pause/resume   L lock   S save   R reset   Q quit"])
    image = cv2.copyMakeBorder(image, 0, 27*len(lines)+8, 0, 0, cv2.BORDER_CONSTANT, value=(32,26,22))
    for i, line in enumerate(lines):
        scale = min(.6, (image.shape[1]-16)/max(1, cv2.getTextSize(line, 0, 1, 1)[0][0]))
        color = (30,190,255) if i == 0 and mode != "LIVE" else (245,245,245)
        cv2.putText(image, line, (8, frame.shape[0]+23+27*i), 0, scale, color, 1, cv2.LINE_AA)
    return image


def run(args):
    model = load_model(args.model)
    settings = {k: getattr(args, k) for k in ("window", "quorum", "timeout", "max_misses", "gate", "hold", "switch_margin")
                if hasattr(args, k)}
    tracker = Tracker(**settings)
    locked = None
    paused_time = 0
    first_hand = None
    quit_requested = False
    source = str(args.video.resolve()) if args.video else args.camera
    cap = cv2.VideoCapture(source)
    trace = None
    count = hands = 0
    elapsed = 0
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {source}. Check camera access, index or video path.")
        if getattr(args, "trace", False):
            folder = new_run(ROOT / "results/webcam")
            print("Trace:", folder)
            trace = Trace(folder, args.event_frames if args.events else 0,
                          args.event_cooldown, args.event_limit, args.trace_mb)
        rate = cap.get(cv2.CAP_PROP_FPS) if args.video else 0
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        start = previous = perf_counter()
        fps = 0
        while not args.max_frames or count < args.max_frames:
            ok, frame = cap.read()
            if not ok or frame is None or not frame.size:
                if args.video and count and cap.get(cv2.CAP_PROP_FRAME_COUNT) <= count:
                    break
                raise OSError(f"Read failed at frame {count+1} from {source}")
            tick = perf_counter()
            stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            report, _ = predict_frame(model, frame, args.model, args.conf, imgsz=args.imgsz,
                                      device=args.device, review_bottom=True, name=f"frame_{count+1}")
            processed = report["postprocessed"]
            conflict = any(d["action"] == "keep" and ("top" in d["raw_indices"] or "review_error" in d)
                           for d in processed["decisions"])
            now = count/rate if rate > 0 else tick
            focus = quality(frame, processed["predictions"], getattr(args, "blur_threshold", 0))
            report["quality"] = focus
            state = tracker.update(processed["predictions"], now, conflict, focus["blurred"])
            end = perf_counter()
            elapsed += end-tick
            instant = 1/max(end-previous, 1e-6)
            fps = .85*fps + .15*instant if count else instant
            previous = end
            count += 1
            hands += int(bool(state["hand"]))
            report.update(timestamp=stamp, source=source, frame_number=count, status="unverified",
                          stable=state, fps=fps, processing_ms=(end-tick)*1000)
            report.update(debug=getattr(args, "debug", False), tracking=settings)
            if state["hand"] and first_hand is None:
                first_hand = count
            if trace:
                trace.add(frame, report, now)
            if report["debug"] and args.headless:
                print(count, "Raw", labels(report["predictions"]), "Post", labels(processed["predictions"]),
                      "Stable", labels([b for b in state["entities"] if b["stable"]]), state["state"])
            paused = False
            auto_save = args.save_every and count % args.save_every == 0
            while True:
                view = display_report(report, paused, locked)
                annotated = render(frame, view)
                key = ""
                if not args.headless:
                    cv2.imshow(WINDOW, annotated)
                    key = chr(cv2.waitKey(30 if paused else 1) & 255).lower()
                    if key == "q" or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        quit_requested = True
                        break
                if key == "s" or auto_save:
                    print("Saved", snapshot(frame, annotated, view, ROOT / "results/webcam"))
                auto_save = False
                if key == "r":
                    tracker.reset()
                    if trace:
                        trace.reset()
                    locked = None
                    report["stable"] = tracker.update([], now)
                elif key == "l":
                    locked = None if locked else deepcopy(report)
                elif key == " ":
                    paused = not paused
                    if paused:
                        pause_start = perf_counter()
                    else:
                        previous = perf_counter()
                        paused_time += previous-pause_start
                        if not args.video:
                            tracker.reset()
                            if trace:
                                trace.reset()
                if not paused:
                    break
            if quit_requested:
                break
        duration = perf_counter()-start-paused_time
        stats = dict(source=source, frames=count, frames_with_hand=hands, first_hand_frame=first_hand, seconds=duration,
                     fps=count/duration, mean_processing_ms=1000*elapsed/count, status="unverified")
        print(stats)
        return stats
    finally:
        cap.release()
        if trace:
            trace.close()
        if not args.headless:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--camera", type=int, default=0)
    inputs.add_argument("--video", type=Path)
    parser.add_argument("--conf", type=float, default=.4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="0 for CUDA, cpu or automatic if omitted")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--trace", action="store_true", help="Write per-frame inference JSONL without images")
    parser.add_argument("--blur-threshold", type=float, default=25., help="Directional sharpness cutoff; 0 disables")
    parser.add_argument("--switch-margin", type=float, default=.15)
    parser.add_argument("--events", action="store_true", help="Enable trace and bounded JPEG event clips")
    parser.add_argument("--event-frames", type=int, default=3)
    parser.add_argument("--event-limit", type=int, default=12)
    parser.add_argument("--event-cooldown", type=float, default=2.)
    parser.add_argument("--trace-mb", type=int, default=64)
    parser.add_argument("--debug", action="store_true", help="Show raw, processed and stable detections")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--quorum", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=.6, help="Track expiry in seconds")
    parser.add_argument("--max-misses", type=int, default=4)
    parser.add_argument("--gate", type=float, default=.9, help="Match radius in corner diagonals")
    parser.add_argument("--hold", type=float, default=.35, help="Maximum age of explicitly historical hand")
    args = parser.parse_args()
    args.trace |= args.events
    if not 0 <= args.blur_threshold < float("inf") or not 1 <= args.event_frames <= 12:
        parser.error("Invalid blur threshold or event radius")
    if not 0 <= args.conf <= 1 or args.imgsz <= 0 or min(args.max_frames, args.save_every, args.camera) < 0:
        parser.error("Invalid confidence, image size, camera index or frame interval")
    if args.video and not args.video.is_file():
        parser.error(f"Missing video: {args.video}")
    try:
        run(args)
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Webcam: {exc}\n")


if __name__ == "__main__":
    main()
